// Recreated from the PTX ISA 9.5 documentation; non-dimension suq queries are not
// executed on hardware (the driver rejects the module).
#include "families.hh"
#include "texture.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array<std::string_view, 5> geometries{
		    "1d", "2d", "3d", "a1d", "a2d" };
		// PTX ISA 9.7.13.1: 3d and a2d coordinates are four-element vectors whose fourth
		// element is ignored.
		constexpr std::array<std::uint8_t, 5> coordinate_counts{ 1, 2, 4, 2, 4 };
		constexpr std::array<std::string_view, 3> clamps{ "trap", "clamp", "zero" };
		constexpr std::pair<std::string_view, texture_attribute> attributes[]{
		    { "width", texture_attribute::width },
		    { "height", texture_attribute::height },
		    { "depth", texture_attribute::depth },
		    { "channel_data_type", texture_attribute::channel_data_type },
		    { "channel_order", texture_attribute::channel_order },
		    { "array_size", texture_attribute::array_size },
		    { "memory_layout", texture_attribute::memory_layout },
		};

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

		template <typename Access>
		bool decode_modifiers( mnemonic& modifiers, Access& value,
		    std::span<const std::pair<std::string_view, surface_cache>> caches )
		{
			const auto geometry = parse_choice( modifiers, geometries );
			if ( !geometry )
			{
				return modifiers.required( "geometry" );
			}
			value.geometry = static_cast<surface_geometry>( *geometry );
			for ( const auto& [ name, cache ] : caches )
			{
				if ( modifiers.consume( name ) )
				{
					value.cache = cache;
					break;
				}
			}
			value.data.count = modifiers.consume( "v2" ) ? 2
			    : modifiers.consume( "v4" )              ? 4
			                                             : 1;
			if ( !modifiers.type( value.type ) )
			{
				return false;
			}
			const auto clamp = parse_choice( modifiers, clamps );
			if ( !clamp )
			{
				return modifiers.required( "clamp mode" );
			}
			value.clamp = static_cast<surface_clamp>( *clamp );
			return modifiers.finish();
		}

		bool data_operand( context& input, vector_operand& result, std::size_t count )
		{
			if ( count == 1 && input.current().kind != token_kind::left_brace )
			{
				register_or_sink value;
				if ( !input.destination( value, false ) )
				{
					return false;
				}
				result.elements[ 0 ] = value;
				result.count = 1;
				result.span = value.span;
				return true;
			}
			return input.vector( result, count, false );
		}

		bool decode_load(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			constexpr std::array<std::pair<std::string_view, surface_cache>, 4> caches{
			    {
			        { "ca", surface_cache::ca },
			        { "cg", surface_cache::cg },
			        { "cs", surface_cache::cs },
			        { "cv", surface_cache::cv },
			    } };
			surface_load value{};
			if ( !modifiers.consume( "b" ) )
			{
				return modifiers.required( "access kind .b" );
			}
			if ( !decode_modifiers( modifiers, value, caches )
			    || !data_operand( input, value.data, value.data.count )
			    || !input.comma()
			    || !resource_address( input, value.handle, value.coordinates,
			        coordinate_counts[ static_cast<std::size_t>( value.geometry ) ] ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		// Formatted stores (sust.p) take no cache operator (ISA 9.7.13.2).
		bool decode_store(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			constexpr std::array<std::pair<std::string_view, surface_cache>, 4> caches{
			    {
			        { "wb", surface_cache::wb },
			        { "cg", surface_cache::cg },
			        { "cs", surface_cache::cs },
			        { "wt", surface_cache::wt },
			    } };
			surface_store value{};
			value.formatted = modifiers.consume( "p" );
			if ( !value.formatted && !modifiers.consume( "b" ) )
			{
				return modifiers.required( "access kind .b or .p" );
			}
			if ( !decode_modifiers( modifiers, value,
			         value.formatted
			             ? std::span<const std::pair<std::string_view, surface_cache>>{}
			             : std::span{ caches } )
			    || !resource_address( input, value.handle, value.coordinates,
			        coordinate_counts[ static_cast<std::size_t>( value.geometry ) ] )
			    || !input.comma()
			    || !data_operand( input, value.data, value.data.count ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_reduce(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			constexpr std::array<std::string_view, 5> operations{
			    "add", "min", "max", "and", "or" };
			constexpr std::array<std::string_view, 3> reduce_geometries{
			    "1d", "2d", "3d" };
			surface_reduce value{};
			value.formatted = modifiers.consume( "p" );
			if ( !value.formatted && !modifiers.consume( "b" ) )
			{
				return modifiers.required( "access kind .b or .p" );
			}
			const auto operation = parse_choice( modifiers, operations );
			if ( !operation )
			{
				return modifiers.required( "reduction operation" );
			}
			value.operation = static_cast<surface_reduction>( *operation );
			const auto geometry = parse_choice( modifiers, reduce_geometries );
			if ( !geometry )
			{
				return modifiers.required( "geometry" );
			}
			value.geometry = static_cast<surface_geometry>( *geometry );
			if ( !modifiers.type( value.type ) )
			{
				return false;
			}
			const auto clamp = parse_choice( modifiers, clamps );
			if ( !clamp )
			{
				return modifiers.required( "clamp mode" );
			}
			value.clamp = static_cast<surface_clamp>( *clamp );
			if ( !modifiers.finish()
			    || !resource_address( input, value.handle, value.coordinates,
			        coordinate_counts[ static_cast<std::size_t>( value.geometry ) ] )
			    || !input.comma() || !input.reg( value.value ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_query(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			for ( const auto& [ name, attribute ] : attributes )
			{
				if ( !modifiers.consume( name ) )
				{
					continue;
				}
				surface_query value{};
				value.attribute = attribute;
				if ( !modifiers.type( value.type ) || !modifiers.finish()
				    || !input.reg( value.destination ) || !input.comma()
				    || !resource_handle( input, value.handle ) )
				{
					return false;
				}
				result = value;
				return true;
			}
			return modifiers.required( "surface attribute" );
		}
	}

	bool decode_surface( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "suq" )
		{
			return decode_query( modifiers, input, result );
		}
		if ( base == "sust" )
		{
			return decode_store( modifiers, input, result );
		}
		if ( base == "sured" )
		{
			return decode_reduce( modifiers, input, result );
		}
		return decode_load( modifiers, input, result );
	}
}
