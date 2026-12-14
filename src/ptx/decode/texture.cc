// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires
// multisample textures or indirect .texref handles for non-dimension txq attributes).
#include "texture.hh"

#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array<std::string_view, 9> geometries{
		    "1d", "2d", "3d", "a1d", "a2d", "cube", "acube", "2dms", "a2dms" };
		constexpr std::array<std::string_view, 4> gather_geometries{
		    "2d", "a2d", "cube", "acube" };
		// ISA 9.7.12.3: 3d, a2d, cube and 2dms require a fourth coordinate
		// even though it is ignored. Cubemaps take no offsets.
		constexpr std::array<std::uint8_t, 9> coordinate_counts{
		    1, 2, 4, 2, 4, 4, 4, 4, 4 };
		constexpr std::array<std::uint8_t, 9> gradient_counts{ 1, 2, 4, 1, 2, 4, 4, 2, 2 };
		constexpr std::array<std::uint8_t, 9> offset_counts{ 1, 2, 4, 1, 2, 0, 0, 2, 2 };
		constexpr std::array<std::string_view, 3> dimensions{ "width", "height", "depth" };
		constexpr std::array<std::string_view, 10> reference_attributes{
		    "channel_data_type", "channel_order", "normalized_coords", "array_size",
		    "num_mipmap_levels", "num_samples", "filter_mode", "addr_mode_0", "addr_mode_1",
		    "addr_mode_2" };
		constexpr std::array<std::string_view, 3> opaque_types{
		    "texref", "samplerref", "surfref" };

		bool expect( context& input, token_kind kind, std::string_view what )
		{
			if ( input.current().kind != kind )
			{
				return input.fail(
				    input.current().span, "expected " + std::string( what ) );
			}
			return input.advance();
		}

		template <std::size_t Size>
		std::optional<std::size_t> parse_choice(
		    mnemonic& modifiers, const std::array<std::string_view, Size>& names )
		{
			for ( std::size_t index = 0; index < Size; ++index )
			{
				if ( modifiers.consume( names[ index ] ) )
				{
					return index;
				}
			}
			return std::nullopt;
		}

		// PTX 9.7.12.3 accepts legacy four-lane coordinates. ptxas also
		// accepts a pair for 1d and the same padding on offset operands.
		bool padded_vector( context& input, source_vector& result, std::size_t count )
		{
			if ( count == 4 )
			{
				return input.source_vector( result, count );
			}
			if ( input.current().kind != token_kind::left_brace )
			{
				vector_operand vector;
				if ( !input.vector_register( vector ) )
				{
					return false;
				}
				if ( vector.count > result.capacity )
				{
					return input.fail(
					    vector.span, "expected at most 4 vector elements" );
				}
				result.span = vector.span;
				result.elements.reserve( vector.count );
				for ( std::size_t index = 0; index < vector.count; ++index )
				{
					const auto& lane = vector.elements[ index ];
					result.elements.push_back( { *lane.id, lane.span } );
				}
				return true;
			}
			const auto start = input.current().span.offset;
			if ( !input.advance() )
			{
				return false;
			}
			result.elements.reserve( count );
			for ( ;; )
			{
				if ( result.elements.size() == result.capacity )
				{
					return input.fail( input.current().span,
					    "expected at most 4 vector elements" );
				}
				if ( !input.source( result.elements.emplace_back() ) )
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
			const auto end = input.current().span;
			result.span = { start, end.offset + end.length - start };
			if ( result.elements.size() < count || result.elements.size() == 3 )
			{
				return input.fail( result.span,
				    count == 1 ? "expected 1, 2 or 4 vector elements"
				               : "expected 2 or 4 vector elements" );
			}
			return expect( input, token_kind::right_brace, "'}'" );
		}

		bool singleton_register( context& input, source_vector& result )
		{
			register_operand scalar;
			if ( !input.reg( scalar ) )
			{
				return false;
			}
			result.elements.push_back( { scalar.id, scalar.span } );
			result.span = scalar.span;
			return true;
		}

		bool fetch_address( context& input, texture_fetch& value, std::size_t count )
		{
			if ( !expect( input, token_kind::left_bracket, "'['" )
			    || !input.reg( value.handle ) || !input.comma() )
			{
				return false;
			}
			const auto sampler = input.current().span;
			if ( input.vector_ahead() )
			{
				if ( !padded_vector( input, value.coordinates, count ) )
				{
					return false;
				}
			}
			else if ( count == 1 )
			{
				if ( !singleton_register( input, value.coordinates ) )
				{
					return false;
				}
			}
			else
			{
				return input.fail(
				    sampler, "explicit sampler operands are unsupported" );
			}
			if ( input.current().kind == token_kind::comma )
			{
				return input.fail(
				    sampler, "explicit sampler operands are unsupported" );
			}
			return expect( input, token_kind::right_bracket, "']'" );
		}

		// Even for tex.1d, ptxas treats a trailing scalar as a depth comparison.
		// An offset must be a vector.
		bool decode_fetch(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			texture_fetch value{};
			if ( modifiers.base() == "tld4" )
			{
				constexpr std::array<std::string_view, 4> components{
				    "r", "g", "b", "a" };
				const auto component = parse_choice( modifiers, components );
				if ( !component )
				{
					return modifiers.required( "texture component" );
				}
				value.gather = static_cast<std::uint8_t>( *component );
				const auto geometry = parse_choice( modifiers, gather_geometries );
				if ( !geometry )
				{
					return modifiers.required( "geometry" );
				}
				constexpr std::array<texture_geometry, 4> gather_kinds{
				    texture_geometry::d2, texture_geometry::array2d,
				    texture_geometry::cube, texture_geometry::array_cube };
				value.geometry = gather_kinds[ *geometry ];
			}
			else
			{
				if ( modifiers.consume( "base" ) )
				{
					value.lod = texture_lod::base;
				}
				else if ( modifiers.consume( "level" ) )
				{
					value.lod = texture_lod::level;
				}
				else if ( modifiers.consume( "grad" ) )
				{
					value.lod = texture_lod::gradient;
				}
				const auto geometry = parse_choice( modifiers, geometries );
				if ( !geometry )
				{
					return modifiers.required( "geometry" );
				}
				value.geometry = static_cast<texture_geometry>( *geometry );
			}
			std::size_t destinations = 4;
			if ( !value.gather && modifiers.consume( "v2" ) )
			{
				destinations = 2;
			}
			else if ( !modifiers.consume( "v4" ) )
			{
				return modifiers.required( "vector size .v4" );
			}
			if ( !modifiers.type( value.type, "destination type" )
			    || !modifiers.type( value.coordinate_type, "coordinate type" )
			    || !modifiers.finish()
			    || !input.vector( value.destination, destinations, destinations == 4 )
			    || !input.second_destination( value.resident, false )
			    || !input.comma() )
			{
				return false;
			}
			const auto geometry = static_cast<std::size_t>( value.geometry );
			if ( !fetch_address( input, value, coordinate_counts[ geometry ] ) )
			{
				return false;
			}
			if ( value.lod == texture_lod::level
			    && ( !input.comma() || !input.source( value.level ) ) )
			{
				return false;
			}
			// Unlike a 1d coordinate, even a one-element gradient must be a tuple.
			if ( value.lod == texture_lod::gradient
			    && ( !input.comma()
			        || !input.source_vector(
			            value.gradient_x, gradient_counts[ geometry ] )
			        || !input.comma()
			        || !input.source_vector(
			            value.gradient_y, gradient_counts[ geometry ] ) ) )
			{
				return false;
			}
			if ( input.current().kind != token_kind::comma )
			{
				result = std::move( value );
				return true;
			}
			if ( !input.comma() )
			{
				return false;
			}
			if ( input.vector_ahead() )
			{
				if ( offset_counts[ geometry ] == 0 )
				{
					return input.fail( input.current().span,
					    "cubemap textures take no offset vector" );
				}
				if ( !padded_vector(
				         input, value.offsets, offset_counts[ geometry ] ) )
				{
					return false;
				}
				if ( input.current().kind != token_kind::comma )
				{
					result = std::move( value );
					return true;
				}
				if ( !input.comma() )
				{
					return false;
				}
			}
			if ( !input.source( value.depth.emplace() ) )
			{
				return false;
			}
			result = std::move( value );
			return true;
		}

		// PTX ISA 9.7.12.5: only dimensions have .level syntax. Unified mode queries
		// both texture and sampler attributes through the same indirect .texref.
		bool decode_query(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			texture_query value{};
			value.level = modifiers.consume( "level" );
			if ( const auto dimension = parse_choice( modifiers, dimensions ) )
			{
				value.attribute = static_cast<texture_attribute>( *dimension );
			}
			else
			{
				if ( value.level )
				{
					return modifiers.required( "texture dimension" );
				}
				if ( !modifiers.empty()
				    && modifiers.modifier().text == "force_unnormalized_coords" )
				{
					return input.fail( modifiers.modifier().span,
					    "'.force_unnormalized_coords' requires a .samplerref "
					    "in independent texture mode" );
				}
				const auto attribute
				    = parse_choice( modifiers, reference_attributes );
				if ( !attribute )
				{
					return modifiers.required( "texture attribute" );
				}
				value.attribute = static_cast<texture_attribute>(
				    dimensions.size() + *attribute );
			}
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !resource_handle( input, value.handle ) )
			{
				return false;
			}
			if ( value.level && ( !input.comma() || !input.source( value.lod ) ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_type_test(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			opaque_type_test value{};
			const auto type = parse_choice( modifiers, opaque_types );
			if ( !type )
			{
				return modifiers.required( "opaque type" );
			}
			value.type = static_cast<opaque_type>( *type );
			if ( !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.reg( value.handle ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool coordinate_vector( context& input, vector_operand& result, std::size_t count )
	{
		if ( count == 1 && input.current().kind != token_kind::left_brace )
		{
			register_operand value;
			if ( !input.reg( value ) )
			{
				return false;
			}
			result.elements[ 0 ] = { value.id, value.span };
			result.count = 1;
			result.span = value.span;
			return true;
		}
		return input.vector( result, count, false );
	}

	bool resource_address( context& input, register_operand& handle,
	    vector_operand& coordinates, std::size_t count )
	{
		if ( !expect( input, token_kind::left_bracket, "'['" ) || !input.reg( handle )
		    || !input.comma() )
		{
			return false;
		}
		const auto sampler = input.current().span;
		if ( count != 1 && input.current().kind == token_kind::identifier )
		{
			return input.fail( sampler, "explicit sampler operands are unsupported" );
		}
		if ( !coordinate_vector( input, coordinates, count ) )
		{
			return false;
		}
		if ( input.current().kind == token_kind::comma )
		{
			return input.fail( sampler, "explicit sampler operands are unsupported" );
		}
		return expect( input, token_kind::right_bracket, "']'" );
	}

	bool resource_handle( context& input, register_operand& handle )
	{
		return expect( input, token_kind::left_bracket, "'['" ) && input.reg( handle )
		    && expect( input, token_kind::right_bracket, "']'" );
	}

	bool decode_texture( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "txq" )
		{
			return decode_query( modifiers, input, result );
		}
		if ( base == "istypep" )
		{
			return decode_type_test( modifiers, input, result );
		}
		return decode_fetch( modifiers, input, result );
	}
}
