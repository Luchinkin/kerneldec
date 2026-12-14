#include "families.hh"
#include "memory.hh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array<std::string_view, 10> operation_names{
		    "and", "or", "xor", "exch", "cas", "add", "inc", "dec", "min", "max" };
		// In atomic_semantics and atomic_scope order after `unspecified`; red accepts only
		// .relaxed and .release.
		constexpr std::array<std::string_view, 4> semantics_names{
		    "relaxed", "acquire", "release", "acq_rel" };
		constexpr std::array<std::string_view, 4> scope_names{
		    "cta", "cluster", "gpu", "sys" };

		// `_` discards the atomic result.
		bool atomic_destination( context& input, atomic& value )
		{
			if ( value.count > 1 && input.current().text != "_" )
			{
				return input.vector( value.destinations, value.count, true );
			}
			register_or_sink destination;
			if ( !input.destination( destination, true ) )
			{
				return false;
			}
			if ( destination.id )
			{
				value.destination
				    = register_operand{ *destination.id, destination.span };
			}
			else
			{
				value.form = atomic_form::discarding;
			}
			return true;
		}

		bool atomic_operands( context& input, atomic& value )
		{
			if ( value.form != atomic_form::reduction
			    && ( !atomic_destination( input, value ) || !input.comma() ) )
			{
				return false;
			}
			if ( !input.address( value.address, value.space ) || !input.comma() )
			{
				return false;
			}
			if ( value.count > 1 ? !input.vector( value.values, value.count, false )
			                     : !input.source( value.value ) )
			{
				return false;
			}
			if ( value.operation == atomic_operation::compare_exchange
			    && ( !input.comma() || !input.source( value.replacement.emplace() ) ) )
			{
				return false;
			}
			if ( value.cache_hint
			    && ( !input.comma() || !input.source( value.cache_policy.emplace() ) ) )
			{
				return false;
			}
			return true;
		}

		bool extremum( atomic_operation operation )
		{
			return operation == atomic_operation::minimum
			    || operation == atomic_operation::maximum;
		}
	}

	bool decode_atomic( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		atomic value{};
		value.form
		    = modifiers.base() == "red" ? atomic_form::reduction : atomic_form::returning;
		bool spaced = false;
		bool operation = false;
		bool typed = false;
		source_span no_flush_span;
		source_span vector_span;
		source_span hint_span;
		while ( !modifiers.empty() )
		{
			const auto current = modifiers.modifier();
			const auto text = current.text;
			const auto found = std::ranges::find( operation_names, text );
			const auto semantics = std::ranges::find( semantics_names, text );
			const auto scope = std::ranges::find( scope_names, text );
			const auto space = parse_space( text );
			if ( !spaced && space
			    && ( space->space == memory_space::global
			        || space->space == memory_space::shared ) )
			{
				spaced = true;
				value.space = space->space;
				value.cta_qualifier = space->cta_qualifier;
			}
			else if ( value.semantics == atomic_semantics::unspecified
			    && semantics != semantics_names.end()
			    && ( value.form != atomic_form::reduction || *semantics == "relaxed"
			        || *semantics == "release" ) )
			{
				value.semantics = static_cast<atomic_semantics>(
				    std::ranges::distance( semantics_names.begin(), semantics )
				    + 1 );
				value.semantics_span = current.span;
			}
			else if ( value.scope == atomic_scope::unspecified
			    && scope != scope_names.end() )
			{
				value.scope = static_cast<atomic_scope>(
				    std::ranges::distance( scope_names.begin(), scope ) + 1 );
				value.scope_span = current.span;
			}
			else if ( !operation && found != operation_names.end() )
			{
				value.operation = static_cast<atomic_operation>(
				    std::ranges::distance( operation_names.begin(), found ) );
				operation = true;
			}
			else if ( !value.no_flush && text == "noftz" )
			{
				value.no_flush = true;
				no_flush_span = current.span;
			}
			else if ( !value.cache_hint && text == "L2::cache_hint" )
			{
				value.cache_hint = true;
				hint_span = current.span;
			}
			else if ( value.count == 1
			    && ( text == "v2" || text == "v4" || text == "v8" ) )
			{
				value.count = static_cast<std::uint8_t>( text[ 1 ] - '0' );
				vector_span = current.span;
			}
			else if ( !typed )
			{
				if ( !modifiers.type( value.type ) )
				{
					return false;
				}
				typed = true;
				continue;
			}
			else
			{
				return modifiers.unsupported();
			}
			modifiers.consume( text );
		}
		if ( !operation )
		{
			return modifiers.missing( "atomic operation" );
		}
		if ( !typed )
		{
			return modifiers.missing( "type" );
		}
		// PTX ISA 9.7.15.5/9.7.15.6: `.noftz` applies to add and to vector min/max, which
		// require it; vectors and cache hints only address .global memory (directly or
		// generically), and cas takes no cache hint.
		const bool vector = value.count > 1;
		if ( value.no_flush
		    && ( ( value.operation != atomic_operation::add
		             && !extremum( value.operation ) )
		        || ( extremum( value.operation ) && !vector ) ) )
		{
			return input.fail( no_flush_span, "unsupported modifier '.noftz'" );
		}
		if ( vector
		    && ( value.space == memory_space::shared
		        || ( value.operation != atomic_operation::add
		            && !extremum( value.operation ) ) ) )
		{
			return input.fail( vector_span,
			    "unsupported modifier '.v" + std::to_string( value.count ) + "'" );
		}
		if ( vector && extremum( value.operation ) && !value.no_flush )
		{
			return modifiers.missing( "'.noftz'" );
		}
		if ( value.cache_hint
		    && ( value.space == memory_space::shared
		        || value.operation == atomic_operation::compare_exchange ) )
		{
			return input.fail( hint_span, "unsupported modifier '.L2::cache_hint'" );
		}
		if ( !atomic_operands( input, value ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
