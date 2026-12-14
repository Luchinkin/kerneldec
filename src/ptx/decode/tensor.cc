#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array type_names{
		    std::pair{ std::string_view( "f16" ), matrix_type::f16 },
		    std::pair{ std::string_view( "bf16" ), matrix_type::bf16 },
		    std::pair{ std::string_view( "tf32" ), matrix_type::tf32 },
		    std::pair{ std::string_view( "f32" ), matrix_type::f32 },
		    std::pair{ std::string_view( "f64" ), matrix_type::f64 },
		    std::pair{ std::string_view( "e4m3" ), matrix_type::e4m3 },
		    std::pair{ std::string_view( "e5m2" ), matrix_type::e5m2 },
		    std::pair{ std::string_view( "e3m2" ), matrix_type::e3m2 },
		    std::pair{ std::string_view( "e2m3" ), matrix_type::e2m3 },
		    std::pair{ std::string_view( "e2m1" ), matrix_type::e2m1 },
		    std::pair{ std::string_view( "s8" ), matrix_type::s8 },
		    std::pair{ std::string_view( "u8" ), matrix_type::u8 },
		    std::pair{ std::string_view( "s4" ), matrix_type::s4 },
		    std::pair{ std::string_view( "u4" ), matrix_type::u4 },
		    std::pair{ std::string_view( "b1" ), matrix_type::b1 },
		    std::pair{ std::string_view( "s32" ), matrix_type::s32 },
		    std::pair{ std::string_view( "b16" ), matrix_type::b16 },
		    std::pair{ std::string_view( "b8" ), matrix_type::b8 },
		    std::pair{ std::string_view( "b8x16" ), matrix_type::b8x16 },
		    std::pair{ std::string_view( "b6x16_p32" ), matrix_type::b6x16_p32 },
		    std::pair{ std::string_view( "b4x16_p64" ), matrix_type::b4x16_p64 },
		    std::pair{ std::string_view( "ue8m0" ), matrix_type::ue8m0 },
		    std::pair{ std::string_view( "ue4m3" ), matrix_type::ue4m3 } };

		constexpr std::array rounding_names{
		    std::pair{ std::string_view( "rn" ), matrix_rounding::nearest_even },
		    std::pair{ std::string_view( "rz" ), matrix_rounding::toward_zero },
		    std::pair{ std::string_view( "rm" ), matrix_rounding::toward_negative },
		    std::pair{ std::string_view( "rp" ), matrix_rounding::toward_positive } };

		constexpr std::array kind_names{
		    std::pair{ std::string_view( "kind::f8f6f4" ), matrix_kind::f8f6f4 },
		    std::pair{ std::string_view( "kind::mxf4" ), matrix_kind::mxf4 },
		    std::pair{ std::string_view( "kind::mxf4nvf4" ), matrix_kind::mxf4nvf4 },
		    std::pair{ std::string_view( "kind::mxf8f6f4" ), matrix_kind::mxf8f6f4 } };

		constexpr std::array scale_names{
		    std::pair{ std::string_view( "scale_vec::1X" ), std::uint8_t{ 1 } },
		    std::pair{ std::string_view( "scale_vec::2X" ), std::uint8_t{ 2 } },
		    std::pair{ std::string_view( "scale_vec::4X" ), std::uint8_t{ 4 } } };

		constexpr std::array count_names{
		    std::pair{ std::string_view( "x1" ), std::uint8_t{ 1 } },
		    std::pair{ std::string_view( "x2" ), std::uint8_t{ 2 } },
		    std::pair{ std::string_view( "x4" ), std::uint8_t{ 4 } } };

		template <typename Value, std::size_t Count>
		std::optional<Value> find_name( std::string_view text,
		    const std::array<std::pair<std::string_view, Value>, Count>& names )
		{
			for ( const auto& [ name, value ] : names )
			{
				if ( text == name )
				{
					return value;
				}
			}
			return std::nullopt;
		}

		bool digits( std::string_view& text, std::uint16_t& result )
		{
			std::size_t length = 0;
			unsigned value = 0;
			while ( length < text.size() && length < 4 && text[ length ] >= '0'
			    && text[ length ] <= '9' )
			{
				value = value * 10 + static_cast<unsigned>( text[ length ] - '0' );
				++length;
			}
			if ( length == 0 || value == 0 )
			{
				return false;
			}
			result = static_cast<std::uint16_t>( value );
			text.remove_prefix( length );
			return true;
		}

		// `m<M>n<N>` with an optional `k<K>`.
		bool parse_shape( std::string_view text, matrix_qualifiers& result )
		{
			if ( !text.starts_with( 'm' ) )
			{
				return false;
			}
			text.remove_prefix( 1 );
			std::uint16_t m = 0;
			std::uint16_t n = 0;
			std::uint16_t k = 0;
			if ( !digits( text, m ) || !text.starts_with( 'n' ) )
			{
				return false;
			}
			text.remove_prefix( 1 );
			if ( !digits( text, n ) )
			{
				return false;
			}
			if ( text.starts_with( 'k' ) )
			{
				text.remove_prefix( 1 );
				if ( !digits( text, k ) )
				{
					return false;
				}
			}
			if ( !text.empty() )
			{
				return false;
			}
			result.m = m;
			result.n = n;
			result.k = k;
			return true;
		}

		// Layouts and types follow operand order; other categories appear at most once.
		bool decode_qualifiers( mnemonic& modifiers, matrix_qualifiers& result )
		{
			bool sync = false;
			bool aligned = false;
			bool popc = false;
			while ( !modifiers.empty() )
			{
				const auto text = modifiers.modifier().text;
				bool accepted = true;
				if ( text == "sync" && !sync )
				{
					sync = true;
				}
				else if ( text == "aligned" && !aligned )
				{
					aligned = true;
				}
				else if ( ( text == "sp" || text == "sp::ordered_metadata" )
				    && result.operation == matrix_operation::mma
				    && result.sparsity == matrix_sparsity::dense )
				{
					result.sparsity = text == "sp"
					    ? matrix_sparsity::sparse
					    : matrix_sparsity::ordered_metadata;
				}
				else if ( text == "row" || text == "col" )
				{
					const auto layout = text == "row" ? matrix_layout::row
					                                  : matrix_layout::column;
					if ( result.a_layout == matrix_layout::none )
					{
						result.a_layout = layout;
					}
					else if ( result.b_layout == matrix_layout::none )
					{
						result.b_layout = layout;
					}
					else
					{
						accepted = false;
					}
				}
				else if ( const auto count = find_name( text, count_names ) )
				{
					accepted = result.matrices == 0;
					result.matrices = *count;
				}
				else if ( text == "trans" && !result.transpose )
				{
					result.transpose = true;
				}
				else if ( text == "global" || text == "shared"
				    || text == "shared::cta" )
				{
					accepted = result.space == memory_space::generic;
					result.space = text == "global" ? memory_space::global
					                                : memory_space::shared;
					result.cta_qualifier = text == "shared::cta";
				}
				else if ( text == "satfinite" && !result.satfinite )
				{
					result.satfinite = true;
				}
				else if ( const auto rounding = find_name( text, rounding_names ) )
				{
					accepted = result.rounding == matrix_rounding::none;
					result.rounding = *rounding;
				}
				else if ( ( text == "xor" || text == "and" )
				    && result.bit_operation == matrix_bit_operation::none )
				{
					result.bit_operation = text == "xor"
					    ? matrix_bit_operation::exclusive_or
					    : matrix_bit_operation::conjunction;
				}
				else if ( text == "popc" && !popc
				    && result.bit_operation != matrix_bit_operation::none )
				{
					popc = true;
				}
				else if ( const auto kind = find_name( text, kind_names ) )
				{
					accepted = result.kind == matrix_kind::none;
					result.kind = *kind;
				}
				else if ( text == "block_scale" && !result.block_scale )
				{
					result.block_scale = true;
				}
				else if ( const auto scale = find_name( text, scale_names ) )
				{
					accepted = result.scale_vector == 0;
					result.scale_vector = *scale;
				}
				else if ( const auto type = find_name( text, type_names ) )
				{
					accepted = result.type_count < result.types.size();
					if ( accepted )
					{
						result.types[ result.type_count++ ] = *type;
					}
				}
				else
				{
					accepted = result.m == 0 && parse_shape( text, result );
				}
				if ( !accepted )
				{
					return modifiers.unsupported();
				}
				modifiers.consume( text );
			}
			if ( !sync )
			{
				return modifiers.missing( "'.sync'" );
			}
			if ( !aligned )
			{
				return modifiers.missing( "'.aligned'" );
			}
			if ( result.bit_operation != matrix_bit_operation::none && !popc )
			{
				return modifiers.missing( "'.popc'" );
			}
			return true;
		}

		bool fragment( context& input, matrix_instruction& value )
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
			auto& item = value.fragments[ value.fragment_count++ ];
			item.first = static_cast<std::uint8_t>( value.registers.size() );
			for ( ;; )
			{
				if ( item.count == vector_operand::capacity )
				{
					return input.fail( input.current().span,
					    "a matrix fragment holds at most 8 registers" );
				}
				if ( !input.reg( value.registers.emplace_back() ) )
				{
					return false;
				}
				++item.count;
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
			item.span = {
			    start.offset, close.span.offset + close.span.length - start.offset };
			return input.advance();
		}

		bool single_register( context& input, matrix_instruction& value )
		{
			auto& item = value.fragments[ value.fragment_count++ ];
			item.first = static_cast<std::uint8_t>( value.registers.size() );
			item.count = 1;
			auto& reg = value.registers.emplace_back();
			if ( !input.reg( reg ) )
			{
				return false;
			}
			item.span = reg.span;
			return true;
		}

		bool scalar( context& input, matrix_instruction& value )
		{
			return input.comma() && input.source( value.scalars.emplace_back() );
		}

		// `{byte-id, thread-id}` of a block-scale selector.
		bool selector_pair( context& input, matrix_instruction& value )
		{
			if ( !input.comma() )
			{
				return false;
			}
			if ( input.current().kind != token_kind::left_brace )
			{
				return input.fail( input.current().span, "expected '{'" );
			}
			if ( !input.advance() || !input.source( value.scalars.emplace_back() )
			    || !scalar( input, value ) )
			{
				return false;
			}
			if ( input.current().kind != token_kind::right_brace )
			{
				return input.fail( input.current().span, "expected '}'" );
			}
			return input.advance();
		}

		bool optional_stride( context& input, matrix_instruction& value )
		{
			return input.current().kind != token_kind::comma || scalar( input, value );
		}

		bool decode_operands( context& input, matrix_instruction& value )
		{
			const auto& qualifiers = value.qualifiers;
			switch ( qualifiers.operation )
			{
			case matrix_operation::mma:
			case matrix_operation::wmma_mma:
				for ( int index = 0; index < 4; ++index )
				{
					if ( ( index > 0 && !input.comma() )
					    || !fragment( input, value ) )
					{
						return false;
					}
				}
				if ( qualifiers.sparsity != matrix_sparsity::dense
				    && ( !scalar( input, value ) || !scalar( input, value ) ) )
				{
					return false;
				}
				return !qualifiers.block_scale
				    || ( scalar( input, value ) && selector_pair( input, value )
				        && scalar( input, value )
				        && selector_pair( input, value ) );
			case matrix_operation::load:
				return fragment( input, value ) && input.comma()
				    && input.address( value.address, qualifiers.space );
			case matrix_operation::store:
				return input.address( value.address, qualifiers.space )
				    && input.comma() && fragment( input, value );
			case matrix_operation::transpose:
				return single_register( input, value ) && input.comma()
				    && single_register( input, value );
			case matrix_operation::wmma_load:
				return fragment( input, value ) && input.comma()
				    && input.address( value.address, qualifiers.space )
				    && optional_stride( input, value );
			case matrix_operation::wmma_store:
				return input.address( value.address, qualifiers.space )
				    && input.comma() && fragment( input, value )
				    && optional_stride( input, value );
			}
			return false;
		}
	}

	bool decode_matrix( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		matrix_instruction value{};
		auto& qualifiers = value.qualifiers;
		const auto base = modifiers.base();
		if ( base == "mma" )
		{
			qualifiers.operation = matrix_operation::mma;
		}
		else if ( base == "ldmatrix" )
		{
			qualifiers.operation = matrix_operation::load;
		}
		else if ( base == "stmatrix" )
		{
			qualifiers.operation = matrix_operation::store;
		}
		else if ( base == "movmatrix" )
		{
			qualifiers.operation = matrix_operation::transpose;
		}
		else if ( modifiers.consume( "load" ) )
		{
			qualifiers.operation = matrix_operation::wmma_load;
			constexpr std::array roles{
			    std::pair{ std::string_view( "a" ), matrix_role::a },
			    std::pair{ std::string_view( "b" ), matrix_role::b },
			    std::pair{ std::string_view( "c" ), matrix_role::c } };
			for ( const auto& [ name, role ] : roles )
			{
				if ( modifiers.consume( name ) )
				{
					qualifiers.role = role;
					break;
				}
			}
			if ( qualifiers.role == matrix_role::none )
			{
				return modifiers.required( "matrix '.a', '.b' or '.c'" );
			}
		}
		else if ( modifiers.consume( "store" ) )
		{
			qualifiers.operation = matrix_operation::wmma_store;
			if ( !modifiers.consume( "d" ) )
			{
				return modifiers.required( "matrix '.d'" );
			}
			qualifiers.role = matrix_role::d;
		}
		else if ( modifiers.consume( "mma" ) )
		{
			qualifiers.operation = matrix_operation::wmma_mma;
		}
		else
		{
			return modifiers.required( "wmma operation" );
		}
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
		if ( !decode_qualifiers( modifiers, qualifiers )
		    || !decode_operands( input, value ) )
		{
			return false;
		}
		result = std::move( value );
		return true;
	}
}
