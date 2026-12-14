#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array<std::string_view, 18> relation_names{ "eq", "ne", "lt", "le",
		    "gt", "ge", "lo", "ls", "hi", "hs", "equ", "neu", "ltu", "leu", "gtu", "geu",
		    "num", "nan" };
		constexpr std::array<std::string_view, 3> boolean_names{ "and", "or", "xor" };

		bool relation( mnemonic& modifiers, comparison& result )
		{
			for ( std::size_t index = 0; index < relation_names.size(); ++index )
			{
				if ( modifiers.consume( relation_names[ index ] ) )
				{
					result = static_cast<comparison>( index );
					return true;
				}
			}
			return modifiers.required( "comparison" );
		}

		void combination_operation(
		    mnemonic& modifiers, std::optional<predicate_combination>& result )
		{
			for ( std::size_t index = 0; index < boolean_names.size(); ++index )
			{
				if ( modifiers.consume( boolean_names[ index ] ) )
				{
					result.emplace().operation
					    = static_cast<boolean_operation>( index );
					return;
				}
			}
		}

		bool combination_operand(
		    context& input, std::optional<predicate_combination>& result )
		{
			if ( !result )
			{
				return true;
			}
			if ( !input.comma() )
			{
				return false;
			}
			if ( input.current().kind == token_kind::bang )
			{
				result->negated = true;
				if ( !input.advance() )
				{
					return false;
				}
			}
			return input.source( result->predicate );
		}

		constexpr scalar_type unsigned32{ type_class::unsigned_integer, 32 };
		constexpr scalar_type signed32{ type_class::signed_integer, 32 };
		constexpr scalar_type single{ type_class::floating_point, 32 };
		// PTX ISA 9.7.7.1 and 9.7.8.1; lift checks each destination against the source type.
		constexpr std::array set_result_types{ unsigned32, signed32, single,
		    scalar_type{ type_class::unsigned_integer, 16 },
		    scalar_type{ type_class::signed_integer, 16 },
		    scalar_type{ type_class::floating_point, 16 },
		    scalar_type{ type_class::brain_float, 16 },
		    scalar_type{ type_class::half_pair, 32 },
		    scalar_type{ type_class::brain_float_pair, 32 } };
		constexpr std::array condition_types{ signed32, single };

		bool restricted_type( mnemonic& modifiers, context& input, std::string_view what,
		    std::span<const scalar_type> allowed, scalar_type& result )
		{
			if ( modifiers.empty() )
			{
				return modifiers.missing( what );
			}
			const auto spelling = modifiers.modifier();
			if ( !modifiers.type( result, what ) )
			{
				return false;
			}
			if ( std::ranges::find( allowed, result ) != allowed.end() )
			{
				return true;
			}
			return input.fail( spelling.span,
			    "unsupported modifier '." + std::string( spelling.text ) + "'" );
		}

		bool decode_setp(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			compare value{};
			if ( !relation( modifiers, value.relation ) )
			{
				return false;
			}
			combination_operation( modifiers, value.combination );
			value.flush_subnormals = modifiers.consume( "ftz" );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.destination( value.destination, true ) )
			{
				return false;
			}
			if ( value.destination.sink() && input.current().kind != token_kind::pipe )
			{
				return input.fail(
				    value.destination.span, "sink symbol '_' is not allowed here" );
			}
			if ( !input.second_destination(
			         value.complement, !value.destination.sink() )
			    || !input.comma() || !input.source( value.left ) || !input.comma()
			    || !input.source( value.right )
			    || !combination_operand( input, value.combination ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_set(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			compare_set value{};
			if ( !relation( modifiers, value.relation ) )
			{
				return false;
			}
			combination_operation( modifiers, value.combination );
			value.flush_subnormals = modifiers.consume( "ftz" );
			if ( !restricted_type( modifiers, input, "destination type",
			         set_result_types, value.result_type )
			    || !modifiers.type( value.type, "source type" ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.left ) || !input.comma()
			    || !input.source( value.right )
			    || !combination_operand( input, value.combination ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_selp(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			select value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.when_true ) || !input.comma()
			    || !input.source( value.when_false ) || !input.comma()
			    || !input.reg( value.condition ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_slct(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			sign_select value{};
			std::optional<source_span> flush;
			if ( !modifiers.empty() && modifiers.modifier().text == "ftz" )
			{
				flush = modifiers.modifier().span;
				modifiers.consume( "ftz" );
			}
			if ( !modifiers.type( value.type ) )
			{
				return false;
			}
			scalar_type condition_type;
			if ( !restricted_type( modifiers, input, "condition type", condition_types,
			         condition_type )
			    || !modifiers.finish() )
			{
				return false;
			}
			value.floating_condition = condition_type == single;
			if ( flush && !value.floating_condition )
			{
				return input.fail( *flush, "unsupported modifier '.ftz'" );
			}
			value.flush_subnormals = flush.has_value();
			if ( !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.when_non_negative ) || !input.comma()
			    || !input.source( value.when_negative ) || !input.comma()
			    || !input.source( value.selector ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_compare( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "setp" )
		{
			return decode_setp( modifiers, input, result );
		}
		if ( base == "set" )
		{
			if ( is_packed_integer( modifiers ) )
			{
				return decode_packed_integer( modifiers, input, result );
			}
			return decode_set( modifiers, input, result );
		}
		if ( base == "slct" )
		{
			return decode_slct( modifiers, input, result );
		}
		return decode_selp( modifiers, input, result );
	}
}
