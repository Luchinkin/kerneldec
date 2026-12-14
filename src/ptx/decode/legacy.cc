#include "families.hh"

#include <array>
#include <optional>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		std::optional<legacy_shuffle_mode> shuffle_mode( mnemonic& modifiers )
		{
			constexpr std::array modes{
			    std::pair{ std::string_view( "up" ), legacy_shuffle_mode::up },
			    std::pair{ std::string_view( "down" ), legacy_shuffle_mode::down },
			    std::pair{ std::string_view( "bfly" ), legacy_shuffle_mode::butterfly },
			    std::pair{ std::string_view( "idx" ), legacy_shuffle_mode::index } };
			for ( const auto& [ name, mode ] : modes )
			{
				if ( modifiers.consume( name ) )
				{
					return mode;
				}
			}
			return std::nullopt;
		}

		std::optional<legacy_vote_mode> vote_mode( mnemonic& modifiers )
		{
			constexpr std::array modes{
			    std::pair{ std::string_view( "all" ), legacy_vote_mode::all },
			    std::pair{ std::string_view( "any" ), legacy_vote_mode::any },
			    std::pair{ std::string_view( "uni" ), legacy_vote_mode::uniform },
			    std::pair{ std::string_view( "ballot" ), legacy_vote_mode::ballot } };
			for ( const auto& [ name, mode ] : modes )
			{
				if ( modifiers.consume( name ) )
				{
					return mode;
				}
			}
			return std::nullopt;
		}

		source_span type_span( const mnemonic& modifiers )
		{
			return modifiers.empty() ? source_span{} : modifiers.modifier().span;
		}

		bool decode_multiply_add(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			legacy_multiply_add value{};
			value.flush_subnormals = modifiers.consume( "ftz" );
			value.saturate = modifiers.consume( "sat" );
			value.type_span = type_span( modifiers );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.left ) || !input.comma()
			    || !input.source( value.right ) || !input.comma()
			    || !input.source( value.addend ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_shuffle(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			legacy_shuffle value{};
			const auto mode = shuffle_mode( modifiers );
			if ( !mode )
			{
				return modifiers.required( "shuffle mode" );
			}
			value.mode = *mode;
			value.type_span = type_span( modifiers );
			std::optional<register_or_sink> in_range;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination )
			    || !input.second_destination( in_range, false ) || !input.comma()
			    || !input.source( value.value ) || !input.comma()
			    || !input.source( value.lane ) || !input.comma()
			    || !input.source( value.clamp ) )
			{
				return false;
			}
			if ( in_range )
			{
				value.in_range = register_operand{ *in_range->id, in_range->span };
			}
			result = value;
			return true;
		}

		bool decode_vote(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			legacy_vote value{};
			const auto mode = vote_mode( modifiers );
			if ( !mode )
			{
				return modifiers.required( "vote mode" );
			}
			value.mode = *mode;
			value.type_span = type_span( modifiers );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma() )
			{
				return false;
			}
			if ( input.current().kind == token_kind::bang )
			{
				value.negated = true;
				if ( !input.advance() )
				{
					return false;
				}
			}
			if ( !input.reg( value.predicate ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	// Only unrounded sm_1x mad.f32 and shfl/vote without .sync are legacy forms.
	bool is_legacy_instruction( std::string_view opcode )
	{
		if ( opcode == "mad.f32" || opcode == "mad.ftz.f32" || opcode == "mad.sat.f32"
		    || opcode == "mad.ftz.sat.f32" )
		{
			return true;
		}
		for ( const std::string_view base : { "shfl.", "vote." } )
		{
			if ( opcode.starts_with( base ) )
			{
				const auto rest = opcode.substr( base.size() );
				return rest != "sync" && !rest.starts_with( "sync." );
			}
		}
		return false;
	}

	bool decode_legacy( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "mad" )
		{
			return decode_multiply_add( modifiers, input, result );
		}
		if ( base == "shfl" )
		{
			return decode_shuffle( modifiers, input, result );
		}
		return decode_vote( modifiers, input, result );
	}
}
