#include "nodes.hh"
#include "texture.hh"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		constexpr std::array<std::string_view, 5> function_names{
		    "surf1D", "surf2D", "surf3D", "surf1DLayered", "surf2DLayered" };
		constexpr std::array<std::string_view, 3> clamp_names{
		    "cudaBoundaryModeTrap", "cudaBoundaryModeClamp", "cudaBoundaryModeZero" };
		constexpr std::array<std::string_view, 5> ptx_geometries{
		    ".1d", ".2d", ".3d", ".a1d", ".a2d" };
		constexpr std::array<std::string_view, 3> ptx_clamps{ ".trap", ".clamp", ".zero" };
		constexpr std::array<std::string_view, 6> ptx_caches{
		    ".ca", ".cg", ".cs", ".cv", ".wb", ".wt" };
		constexpr std::array<std::string_view, 5> ptx_reductions{
		    ".add", ".min", ".max", ".and", ".or" };
		constexpr std::array<std::string_view, 6> ptx_data{
		    ".b32", ".u32", ".s32", ".b64", ".u64", ".s64" };
		// PTX vector sizes of the coordinate operand per geometry.
		constexpr std::array<std::size_t, 5> coordinate_vectors{ 1, 2, 4, 2, 4 };

		std::string_view data_type( ir::width element, std::size_t count )
		{
			constexpr std::array<std::array<std::string_view, 3>, 4> names{ {
			    { "unsigned char", "uchar2", "uchar4" },
			    { "unsigned short", "ushort2", "ushort4" },
			    { "unsigned int", "uint2", "uint4" },
			    { "unsigned long long", "ulonglong2", "" },
			} };
			const std::size_t row = element == ir::width::b8 ? 0
			    : element == ir::width::b16                  ? 1
			    : element == ir::width::b32                  ? 2
			                                                 : 3;
			return names[ row ][ count == 1 ? 0 : count == 2 ? 1 : 2 ];
		}

		std::string_view bit_type( ir::width element )
		{
			switch ( element )
			{
			case ir::width::b8:
				return ".b8";
			case ir::width::b16:
				return ".b16";
			case ir::width::b64:
				return ".b64";
			default:
				return ".b32";
			}
		}

		std::string_view vector_suffix( std::size_t count )
		{
			return count == 1 ? "" : count == 2 ? ".v2" : ".v4";
		}

		// The spatial coordinates, then the array index, then the boundary mode.
		template <typename Access>
		void arguments( context& renderer, const Access& operation )
		{
			auto& output = renderer.output();
			const bool array = operation.geometry == ir::surface_geometry::array1d
			    || operation.geometry == ir::surface_geometry::array2d;
			renderer.require_helper( write_signed_bits, ir::width::b32 );
			const auto coordinate = [ & ]( std::size_t index )
			{
				output += ", ";
				output += renderer.prefix();
				output += "s32(";
				renderer.argument( operation.coordinates[ index ] );
				output += ')';
			};
			for ( std::size_t index = array ? 1 : 0; index < operation.coordinate_count;
			    ++index )
			{
				coordinate( index );
			}
			if ( array )
			{
				coordinate( 0 );
			}
			output += ", ";
			output += clamp_names[ std::to_underlying( operation.clamp ) ];
			output += ')';
		}

		template <typename Access>
		void address( resource_asm& instruction, const Access& operation )
		{
			instruction.text( "[" );
			instruction.input( operation.handle );
			instruction.text( ", " );
			instruction.vector( operation.coordinates.data(),
			    operation.coordinate_count,
			    coordinate_vectors[ std::to_underlying( operation.geometry ) ] );
			instruction.text( "]" );
		}

		template <typename Access>
		void modifiers( resource_asm& instruction, const Access& operation )
		{
			instruction.text(
			    ptx_geometries[ std::to_underlying( operation.geometry ) ] );
			if ( operation.cache )
			{
				instruction.text(
				    ptx_caches[ std::to_underlying( *operation.cache ) ] );
			}
			instruction.text( vector_suffix( operation.count ) );
		}
	}

	// CUDA surface functions cover only unformatted suld/sust without cache operators.
	void emit( context& renderer, const ir::surface_load& operation )
	{
		auto& output = renderer.output();
		if ( operation.cache )
		{
			resource_asm instruction( renderer, operation.count, false );
			instruction.text( "suld.b" );
			modifiers( instruction, operation );
			instruction.text( bit_type( operation.element ) );
			instruction.text( ptx_clamps[ std::to_underlying( operation.clamp ) ] );
			instruction.text( operation.count == 1 ? " " : " {" );
			for ( std::size_t index = 0; index < operation.count; ++index )
			{
				instruction.text( index == 0 ? "" : ", " );
				instruction.output( operation.destinations[ index ] );
			}
			instruction.text( operation.count == 1 ? ", " : "}, " );
			address( instruction, operation );
			instruction.finish( std::nullopt, true );
			return;
		}
		const auto type = data_type( operation.element, operation.count );
		output += "{ const ";
		output += type;
		output += ' ';
		output += renderer.prefix();
		output += "texel = ";
		output += function_names[ std::to_underlying( operation.geometry ) ];
		output += "read<";
		output += type;
		output += ">(";
		renderer.argument( operation.handle );
		arguments( renderer, operation );
		output += ';';
		for ( std::size_t index = 0; index < operation.count; ++index )
		{
			output += ' ';
			renderer.name( 'r', operation.destinations[ index ].index );
			output += " = ";
			output += renderer.prefix();
			output += "texel";
			if ( operation.count != 1 )
			{
				output += '.';
				output += "xyzw"[ index ];
			}
			output += ';';
		}
		output += " }";
	}

	void emit( context& renderer, const ir::surface_store& operation )
	{
		auto& output = renderer.output();
		const auto element = renderer.at( operation.values[ 0 ] ).type;
		if ( operation.formatted || operation.cache )
		{
			resource_asm instruction( renderer, 0, false );
			instruction.text( operation.formatted ? "sust.p" : "sust.b" );
			modifiers( instruction, operation );
			instruction.text( bit_type( element ) );
			instruction.text( ptx_clamps[ std::to_underlying( operation.clamp ) ] );
			instruction.text( " " );
			address( instruction, operation );
			instruction.text( ", " );
			if ( operation.count == 1 )
			{
				instruction.input( operation.values[ 0 ] );
			}
			else
			{
				instruction.vector(
				    operation.values.data(), operation.count, operation.count );
			}
			instruction.finish( std::nullopt, true );
			return;
		}
		const auto type = data_type( element, operation.count );
		output += function_names[ std::to_underlying( operation.geometry ) ];
		output += "write<";
		output += type;
		output += ">(";
		if ( operation.count != 1 )
		{
			output += "make_";
			output += type;
			output += '(';
		}
		for ( std::size_t index = 0; index < operation.count; ++index )
		{
			if ( index != 0 )
			{
				output += ", ";
			}
			renderer.argument( operation.values[ index ] );
		}
		if ( operation.count != 1 )
		{
			output += ')';
		}
		output += ", ";
		renderer.argument( operation.handle );
		arguments( renderer, operation );
	}

	void emit( context& renderer, const ir::surface_reduce& operation )
	{
		resource_asm instruction( renderer, 0, false );
		instruction.text( operation.formatted ? "sured.p" : "sured.b" );
		instruction.text( ptx_reductions[ std::to_underlying( operation.operation ) ] );
		instruction.text( ptx_geometries[ std::to_underlying( operation.geometry ) ] );
		instruction.text( ptx_data[ std::to_underlying( operation.type ) ] );
		instruction.text( ptx_clamps[ std::to_underlying( operation.clamp ) ] );
		instruction.text( " " );
		address( instruction, operation );
		instruction.text( ", " );
		instruction.input( operation.value );
		instruction.finish( std::nullopt, true );
	}
}
