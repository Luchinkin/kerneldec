// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107a).
#include "families.hh"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		template <typename Value, std::size_t Count>
		std::optional<Value> select( mnemonic& modifiers,
		    const std::array<std::pair<std::string_view, Value>, Count>& names )
		{
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			return std::nullopt;
		}

		constexpr std::array element_sizes{ std::pair{ std::string_view( "b8" ), 8 },
		    std::pair{ std::string_view( "b16" ), 16 } };
		constexpr std::array index_sizes{ std::pair{ std::string_view( "b2" ), 2 },
		    std::pair{ std::string_view( "b4" ), 4 } };
		constexpr std::array repeats{ std::pair{ std::string_view( "x1" ), 1 },
		    std::pair{ std::string_view( "x2" ), 2 },
		    std::pair{ std::string_view( "x4" ), 4 },
		    std::pair{ std::string_view( "x8" ), 8 },
		    std::pair{ std::string_view( "x16" ), 16 },
		    std::pair{ std::string_view( "x32" ), 32 },
		    std::pair{ std::string_view( "x64" ), 64 } };
		constexpr std::array factors{
		    std::pair{ std::string_view( "sp::1:2" ), std::array<std::uint8_t, 2>{ 1, 2 } },
		    std::pair{ std::string_view( "sp::1:4" ), std::array<std::uint8_t, 2>{ 1, 4 } },
		    std::pair{ std::string_view( "sp::1:8" ), std::array<std::uint8_t, 2>{ 1, 8 } },
		    std::pair{
		        std::string_view( "sp::1:16" ), std::array<std::uint8_t, 2>{ 1, 16 } },
		    std::pair{ std::string_view( "sp::2:4" ), std::array<std::uint8_t, 2>{ 2, 4 } },
		    std::pair{ std::string_view( "sp::2:8" ), std::array<std::uint8_t, 2>{ 2, 8 } },
		    std::pair{
		        std::string_view( "sp::2:16" ), std::array<std::uint8_t, 2>{ 2, 16 } },
		    std::pair{ std::string_view( "sp::4:8" ), std::array<std::uint8_t, 2>{ 4, 8 } },
		    std::pair{
		        std::string_view( "sp::4:16" ), std::array<std::uint8_t, 2>{ 4, 16 } } };

		bool registers( context& input, std::size_t count, register_list& result )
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
				if ( !input.reg( result.registers.emplace_back() ) )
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
			result.span = {
			    start.offset, close.span.offset + close.span.length - start.offset };
			if ( result.registers.size() != count )
			{
				return input.fail( result.span,
				    "expected " + std::to_string( count )
				        + " registers in the vector" );
			}
			return input.advance();
		}

		bool decode_compress(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			sparse_compress value{};
			const auto element = select( modifiers, element_sizes );
			if ( !element )
			{
				return modifiers.required( "element size" );
			}
			const auto index = select( modifiers, index_sizes );
			if ( !index )
			{
				return modifiers.required( "index size" );
			}
			if ( !modifiers.consume( "sp::2:4" ) )
			{
				return modifiers.required( "'.sp::2:4' sparsity" );
			}
			const auto repeat = select( modifiers, repeats );
			if ( !repeat )
			{
				return modifiers.required( "repeat count" );
			}
			value.element_bits = static_cast<std::uint8_t>( *element );
			value.index_bits = static_cast<std::uint8_t>( *index );
			value.repeat = static_cast<std::uint8_t>( *repeat );
			// PTX ISA Table 37: data 2 * num, cdata num, mdata ceil(num * idxsize / elemsize).
			const unsigned count = *repeat;
			if ( !modifiers.finish()
			    || !registers( input,
			        ceil_div( count * value.index_bits, value.element_bits ),
			        value.metadata )
			    || !input.comma() || !registers( input, count, value.compressed )
			    || !input.comma() || !registers( input, 2 * count, value.data )
			    || !input.comma() || !input.reg( value.descriptor ) )
			{
				return false;
			}
			result = std::move( value );
			return true;
		}

		bool decode_decompress(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			sparse_decompress value{};
			const auto element = select( modifiers, element_sizes );
			if ( !element )
			{
				return modifiers.required( "element size" );
			}
			const auto index = select( modifiers, index_sizes );
			if ( !index )
			{
				return modifiers.required( "index size" );
			}
			const auto factor = select( modifiers, factors );
			if ( !factor )
			{
				return modifiers.required( "decompression factor" );
			}
			const auto repeat_token
			    = modifiers.empty() ? token{} : modifiers.modifier();
			const auto repeat = select( modifiers, repeats );
			if ( !repeat )
			{
				return modifiers.required( "repeat count" );
			}
			value.element_bits = static_cast<std::uint8_t>( *element );
			value.index_bits = static_cast<std::uint8_t>( *index );
			value.source_count = ( *factor )[ 0 ];
			value.target_count = ( *factor )[ 1 ];
			value.repeat = static_cast<std::uint8_t>( *repeat );
			if ( !modifiers.finish() )
			{
				return false;
			}
			if ( !valid_decompression( value.element_bits, value.index_bits,
			         value.source_count, value.target_count, value.repeat ) )
			{
				return input.fail( repeat_token.span,
				    "unsupported modifier '." + std::string( repeat_token.text )
				        + "'" );
			}
			const unsigned count = value.repeat;
			if ( !registers( input,
			         ceil_div( value.target_count * value.element_bits * count, 32 ),
			         value.data )
			    || !input.comma()
			    || !registers( input,
			        ceil_div( value.source_count * value.index_bits * count, 32 ),
			        value.metadata )
			    || !input.comma()
			    || !registers( input,
			        ceil_div( value.source_count * value.element_bits * count, 32 ),
			        value.compressed ) )
			{
				return false;
			}
			result = std::move( value );
			return true;
		}
	}

	bool decode_sparse( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.base() == "spcompress" )
		{
			return decode_compress( modifiers, input, result );
		}
		return decode_decompress( modifiers, input, result );
	}
}
