// Recreated from the PTX ISA 9.5 documentation; applypriority.async.bulk{.tensor} is not
// executed on hardware (requires sm_107f).
#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool decode_discard(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			discard_cache value{};
			value.space = modifiers.consume( "global" ) ? memory_space::global
			                                            : memory_space::generic;
			if ( !modifiers.consume( "L2" ) )
			{
				return modifiers.required( "cache level" );
			}
			if ( !modifiers.finish() || !input.address( value.address, value.space )
			    || !input.comma() || !input.source( value.size ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		// `[tensor_map{, gAddrToOverride}{, {sizes}{, {lower strides}, upper strides}},
		// {coordinates}]`.
		bool tensor( context& input, tensor_apply_priority& value, std::uint8_t count )
		{
			const auto start = input.current().span.offset;
			if ( input.current().kind != token_kind::left_bracket )
			{
				return input.fail( input.current().span, "expected '['" );
			}
			if ( !input.advance() || !input.reg( value.tensor.map ) || !input.comma() )
			{
				return false;
			}
			if ( value.override_address
			    && ( !input.reg( value.global_address ) || !input.comma() ) )
			{
				return false;
			}
			switch ( value.attribute )
			{
			case tensor_attribute_override::none:
				break;
			case tensor_attribute_override::global_dim:
				if ( !input.vector( value.sizes, 1, false ) || !input.comma() )
				{
					return false;
				}
				break;
			case tensor_attribute_override::global_dim_stride:
				if ( !input.vector( value.sizes, value.dimensions, false )
				    || !input.comma()
				    || !input.vector(
				        value.lower_strides, value.dimensions - 1u, false )
				    || !input.comma() || !input.reg( value.upper_strides )
				    || !input.comma() )
				{
					return false;
				}
				break;
			}
			if ( !input.vector( value.tensor.coordinates, count, false ) )
			{
				return false;
			}
			const auto end = input.current().span;
			if ( input.current().kind != token_kind::right_bracket )
			{
				return input.fail( end, "expected ']'" );
			}
			value.tensor.span = { start, end.offset + end.length - start };
			return input.advance();
		}

		bool decode_tensor_priority(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			constexpr std::array<std::string_view, 5> dimension_names{
			    "1d", "2d", "3d", "4d", "5d" };
			constexpr std::array modes{
			    std::pair{ std::string_view( "tile" ), tensor_mode::tile },
			    std::pair{ std::string_view( "tile::gather4" ), tensor_mode::gather4 },
			    std::pair{ std::string_view( "im2col" ), tensor_mode::im2col },
			    std::pair{ std::string_view( "im2col::w" ), tensor_mode::im2col_w },
			    std::pair{
			        std::string_view( "im2col::w::128" ), tensor_mode::im2col_w_128 } };
			tensor_apply_priority value{};
			for ( std::size_t index = 0; index < dimension_names.size(); ++index )
			{
				if ( modifiers.consume( dimension_names[ index ] ) )
				{
					value.dimensions = static_cast<std::uint8_t>( index + 1 );
					break;
				}
			}
			if ( value.dimensions == 0 )
			{
				return modifiers.required( "tensor dimension" );
			}
			value.space = modifiers.consume( "global" ) ? memory_space::global
			                                            : memory_space::generic;
			if ( !modifiers.consume( "bulk_group" ) )
			{
				return modifiers.required( "completion mechanism" );
			}
			for ( const auto& [ name, mode ] : modes )
			{
				if ( modifiers.consume( name ) )
				{
					value.mode = mode;
					break;
				}
			}
			if ( !modifiers.consume( "L2::evict_normal" ) )
			{
				return modifiers.required( "eviction priority" );
			}
			value.override_address = modifiers.consume( "override::global_address" );
			if ( modifiers.consume( "override::global_dim" ) )
			{
				value.attribute = tensor_attribute_override::global_dim;
			}
			else if ( modifiers.consume( "override::global_dim_stride" ) )
			{
				value.attribute = tensor_attribute_override::global_dim_stride;
			}
			// Five coordinates for gather4; the im2col offsets (dimensions - 2) or wHalo and
			// wOffset of the im2col modes.
			const std::uint8_t coordinates
			    = value.mode == tensor_mode::gather4 ? 5 : value.dimensions;
			std::uint8_t offsets = 0;
			if ( value.mode == tensor_mode::im2col && value.dimensions > 2 )
			{
				offsets = static_cast<std::uint8_t>( value.dimensions - 2 );
			}
			else if ( value.mode == tensor_mode::im2col_w
			    || value.mode == tensor_mode::im2col_w_128 )
			{
				offsets = 2;
			}
			if ( !modifiers.finish() || !tensor( input, value, coordinates ) )
			{
				return false;
			}
			if ( offsets != 0
			    && ( !input.comma() || !input.vector( value.im2col, offsets, false ) ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool is_bulk_apply_priority( std::string_view opcode )
	{
		return opcode.starts_with( "applypriority.async." );
	}

	bool decode_l2_hint( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.base() == "discard" )
		{
			return decode_discard( modifiers, input, result );
		}
		if ( !modifiers.consume( "async" ) || !modifiers.consume( "bulk" ) )
		{
			return modifiers.required( "'.bulk' modifier" );
		}
		if ( modifiers.consume( "tensor" ) )
		{
			return decode_tensor_priority( modifiers, input, result );
		}
		bulk_apply_priority value{};
		value.space
		    = modifiers.consume( "global" ) ? memory_space::global : memory_space::generic;
		if ( !modifiers.consume( "bulk_group" ) )
		{
			return modifiers.required( "completion mechanism" );
		}
		if ( !modifiers.consume( "L2::evict_normal" ) )
		{
			return modifiers.required( "eviction priority" );
		}
		if ( !modifiers.finish() || !input.address( value.address, value.space )
		    || !input.comma() || !input.source( value.size ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
