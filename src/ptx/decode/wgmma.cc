// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90a).
#include "families.hh"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array type_names{
		    std::pair{ std::string_view( "f16" ), matrix_type::f16 },
		    std::pair{ std::string_view( "bf16" ), matrix_type::bf16 },
		    std::pair{ std::string_view( "tf32" ), matrix_type::tf32 },
		    std::pair{ std::string_view( "f32" ), matrix_type::f32 },
		    std::pair{ std::string_view( "e4m3" ), matrix_type::e4m3 },
		    std::pair{ std::string_view( "e5m2" ), matrix_type::e5m2 },
		    std::pair{ std::string_view( "s8" ), matrix_type::s8 },
		    std::pair{ std::string_view( "u8" ), matrix_type::u8 },
		    std::pair{ std::string_view( "b1" ), matrix_type::b1 },
		    std::pair{ std::string_view( "s32" ), matrix_type::s32 } };

		std::optional<matrix_type> find_type( std::string_view text )
		{
			for ( const auto& [ name, value ] : type_names )
			{
				if ( text == name )
				{
					return value;
				}
			}
			return std::nullopt;
		}

		std::optional<std::uint16_t> dimension( std::string_view& text, char letter )
		{
			if ( !text.starts_with( letter ) )
			{
				return std::nullopt;
			}
			text.remove_prefix( 1 );
			unsigned value = 0;
			std::size_t length = 0;
			while ( length < text.size() && length < 4 && text[ length ] >= '0'
			    && text[ length ] <= '9' )
			{
				value = value * 10 + static_cast<unsigned>( text[ length ] - '0' );
				++length;
			}
			if ( length == 0 || value == 0 )
			{
				return std::nullopt;
			}
			text.remove_prefix( length );
			return static_cast<std::uint16_t>( value );
		}

		bool parse_shape( std::string_view text, warpgroup_qualifiers& result )
		{
			const auto m = dimension( text, 'm' );
			const auto n = m ? dimension( text, 'n' ) : std::nullopt;
			const auto k = n ? dimension( text, 'k' ) : std::nullopt;
			if ( !k || !text.empty() )
			{
				return false;
			}
			result.m = *m;
			result.n = *n;
			result.k = *k;
			return true;
		}

		bool decode_mma_qualifiers( mnemonic& modifiers, warpgroup_qualifiers& result )
		{
			if ( modifiers.empty() )
			{
				return modifiers.missing( "shape" );
			}
			if ( !parse_shape( modifiers.modifier().text, result ) )
			{
				return modifiers.unsupported();
			}
			modifiers.consume( modifiers.modifier().text );
			if ( modifiers.consume( "satfinite" ) )
			{
				result.saturation = warpgroup_saturation::after_shape;
			}
			constexpr std::array roles{ "'.dtype'", "'.atype'", "'.btype'" };
			for ( const auto* role : roles )
			{
				if ( modifiers.empty() )
				{
					return modifiers.missing( role );
				}
				const auto type = find_type( modifiers.modifier().text );
				if ( !type )
				{
					return modifiers.unsupported();
				}
				result.types[ result.type_count++ ] = *type;
				modifiers.consume( modifiers.modifier().text );
			}
			if ( result.saturation == warpgroup_saturation::none
			    && modifiers.consume( "satfinite" ) )
			{
				result.saturation = warpgroup_saturation::after_types;
			}
			if ( modifiers.consume( "and" ) )
			{
				if ( !modifiers.consume( "popc" ) )
				{
					return modifiers.required( "'.popc'" );
				}
				result.and_popc = true;
			}
			return true;
		}

		bool fragment(
		    context& input, std::vector<register_operand>& registers, source_span& span )
		{
			const auto start = input.current().span;
			if ( input.current().kind != token_kind::left_brace )
			{
				return input.fail( start, "expected '{'" );
			}
			if ( !input.advance() )
			{
				return false;
			}
			for ( ;; )
			{
				if ( !input.reg( registers.emplace_back() ) )
				{
					return false;
				}
				if ( input.current().kind != token_kind::comma )
				{
					break;
				}
				if ( !input.advance() )
				{
					return false;
				}
			}
			const auto& close = input.current();
			if ( close.kind != token_kind::right_brace )
			{
				return input.fail( close.span, "expected '}'" );
			}
			span = {
			    start.offset, close.span.offset + close.span.length - start.offset };
			return input.advance();
		}

		bool decode_mma_operands( context& input, warpgroup_instruction& value )
		{
			if ( !fragment( input, value.accumulators, value.accumulator_span )
			    || !input.comma() )
			{
				return false;
			}
			if ( input.current().kind == token_kind::left_brace )
			{
				if ( !fragment( input, value.a_registers, value.a_span ) )
				{
					return false;
				}
			}
			else if ( !input.source( value.scalars.emplace_back() ) )
			{
				return false;
			}
			while ( input.current().kind == token_kind::comma )
			{
				if ( !input.comma()
				    || !input.source( value.scalars.emplace_back() ) )
				{
					return false;
				}
			}
			return true;
		}
	}

	bool decode_wgmma( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		warpgroup_instruction value{};
		auto& qualifiers = value.qualifiers;
		if ( !modifiers.empty() )
		{
			const auto first = modifiers.modifier().span;
			auto end = first.offset + first.length;
			for ( auto rest = modifiers; !rest.empty();
			    rest.consume( rest.modifier().text ) )
			{
				end = rest.modifier().span.offset + rest.modifier().span.length;
			}
			value.modifier_span = { first.offset, end - first.offset };
		}
		if ( modifiers.consume( "fence" ) )
		{
			qualifiers.operation = warpgroup_operation::fence;
		}
		else if ( modifiers.consume( "commit_group" ) )
		{
			qualifiers.operation = warpgroup_operation::commit_group;
		}
		else if ( modifiers.consume( "wait_group" ) )
		{
			qualifiers.operation = warpgroup_operation::wait_group;
		}
		else if ( modifiers.consume( "mma_async" ) )
		{
			qualifiers.operation = warpgroup_operation::mma_async;
			qualifiers.sparse = modifiers.consume( "sp" );
		}
		else
		{
			return modifiers.required( "wgmma operation" );
		}
		if ( !modifiers.consume( "sync" ) )
		{
			return modifiers.required( "'.sync'" );
		}
		if ( !modifiers.consume( "aligned" ) )
		{
			return modifiers.required( "'.aligned'" );
		}
		if ( qualifiers.operation == warpgroup_operation::mma_async
		    && !decode_mma_qualifiers( modifiers, qualifiers ) )
		{
			return false;
		}
		if ( !modifiers.finish() )
		{
			return false;
		}
		switch ( qualifiers.operation )
		{
		case warpgroup_operation::fence:
		case warpgroup_operation::commit_group:
			break;
		case warpgroup_operation::wait_group:
			if ( !input.source( value.scalars.emplace_back() ) )
			{
				return false;
			}
			break;
		case warpgroup_operation::mma_async:
			if ( !decode_mma_operands( input, value ) )
			{
				return false;
			}
			break;
		}
		result = std::move( value );
		return true;
	}
}
