// Packed set: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
#include "nodes.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		struct lane_function
		{
			ir::packed_operation operation{};
			std::uint8_t lane_bits{};
			bool signed_lanes{};
			bool saturate{};
			bool relu{};

			bool operator==( const lane_function& ) const = default;
		};

		constexpr lane_function arithmetic_functions[]{
		    { ir::packed_operation::add, 8, false, false, false },
		    { ir::packed_operation::add, 8, true, false, false },
		    { ir::packed_operation::add, 8, false, true, false },
		    { ir::packed_operation::add, 8, true, true, false },
		    { ir::packed_operation::add, 16, false, true, false },
		    { ir::packed_operation::add, 16, true, true, false },
		    { ir::packed_operation::subtract, 8, false, false, false },
		    { ir::packed_operation::subtract, 8, true, false, false },
		    { ir::packed_operation::subtract, 8, false, true, false },
		    { ir::packed_operation::subtract, 8, true, true, false },
		    { ir::packed_operation::minimum, 8, false, false, false },
		    { ir::packed_operation::minimum, 8, true, false, false },
		    { ir::packed_operation::minimum, 8, true, false, true },
		    { ir::packed_operation::maximum, 8, false, false, false },
		    { ir::packed_operation::maximum, 8, true, false, false },
		    { ir::packed_operation::maximum, 8, true, false, true },
		    { ir::packed_operation::negate, 8, true, false, false },
		};

		constexpr auto lane_functions = []
		{
			std::array<lane_function, std::size( arithmetic_functions ) + 32>
			    functions{};
			auto next
			    = std::ranges::copy( arithmetic_functions, functions.begin() ).out;
			for ( auto op = std::to_underlying( ir::packed_operation::set_eq );
			    op <= std::to_underlying( ir::packed_operation::set_hs ); ++op )
			{
				const auto comparison = static_cast<ir::packed_operation>( op );
				for ( const bool sign : { false, true } )
				{
					if ( sign && comparison >= ir::packed_operation::set_lo )
					{
						continue;
					}
					*next++ = { comparison, 8, sign };
					*next++ = { comparison, 16, sign };
				}
			}
			return functions;
		}();

		std::string lane_function_name(
		    const lane_function& function, char separator = '_' )
		{
			constexpr std::string_view names[]{ "add", "sub", "min", "max", "neg", "eq",
			    "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs" };
			std::string name;
			if ( function.operation >= ir::packed_operation::set_eq )
			{
				name += "set";
				name += separator;
			}
			name += names[ std::to_underlying( function.operation ) ];
			if ( function.saturate )
			{
				name += "_sat";
			}
			if ( function.relu )
			{
				name += "_relu";
			}
			name += separator;
			name += function.signed_lanes ? 's' : 'u';
			name += std::to_string( function.lane_bits );
			name += function.lane_bits == 8 ? "x4" : "x2";
			return name;
		}

		void write_lane_read(
		    std::string& output, char name, char source, unsigned bits, bool signed_lane )
		{
			const auto lane_mask = std::to_string( ( 1u << bits ) - 1 ) + 'u';
			output += "        const std::int32_t ";
			output += name;
			output += " = static_cast<std::int32_t>(";
			if ( signed_lane )
			{
				const auto sign = std::to_string( 1u << ( bits - 1 ) );
				output += "((";
				output += source;
				output += " >> i) & ";
				output += lane_mask;
				output += ") ^ ";
				output += sign;
				output += "u) - ";
				output += sign;
			}
			else
			{
				output += '(';
				output += source;
				output += " >> i) & ";
				output += lane_mask;
				output += ')';
			}
			output += ";\n";
		}

		void write_lane_function(
		    const lane_function& function, std::string_view prefix, std::string& output )
		{
			const bool unary = function.operation == ir::packed_operation::negate;
			const unsigned bits = function.lane_bits;
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += lane_function_name( function );
			output += unary ? "(std::uint32_t a)\n{\n"
			                : "(std::uint32_t a, std::uint32_t b)\n{\n";
			// __vcmp*2/4 do not emit the packed set instructions on sm_107f.
			if ( function.operation >= ir::packed_operation::set_eq )
			{
				output += "    std::uint32_t d;\n    asm(\"";
				output += lane_function_name( function, '.' );
				output += " %0, %1, %2;\" : \"=r\"(d) : \"r\"(a), \"r\"(b));\n"
				          "    return d;\n}\n";
				return;
			}
			output += "    std::uint32_t d = 0u;\n    for (std::uint32_t i = 0u; i < "
			          "32u; i += ";
			output += std::to_string( bits );
			output += "u)\n    {\n";
			write_lane_read( output, 'x', 'a', bits, function.signed_lanes );
			if ( !unary )
			{
				write_lane_read( output, 'y', 'b', bits, function.signed_lanes );
			}
			output += "        std::int32_t r = ";
			switch ( function.operation )
			{
			case ir::packed_operation::add:
				output += "x + y";
				break;
			case ir::packed_operation::subtract:
				output += "x - y";
				break;
			case ir::packed_operation::minimum:
				output += "x < y ? x : y";
				break;
			case ir::packed_operation::maximum:
				output += "x > y ? x : y";
				break;
			case ir::packed_operation::negate:
				output += "-x";
				break;
			default:
				std::unreachable();
			}
			output += ";\n";
			if ( function.saturate )
			{
				const auto lowest = function.signed_lanes
				    ? "-" + std::to_string( 1u << ( bits - 1 ) )
				    : std::string( "0" );
				const auto highest = std::to_string( function.signed_lanes
				        ? ( 1u << ( bits - 1 ) ) - 1
				        : ( 1u << bits ) - 1 );
				output += "        r = r < ";
				output += lowest;
				output += " ? ";
				output += lowest;
				output += " : r > ";
				output += highest;
				output += " ? ";
				output += highest;
				output += " : r;\n";
			}
			if ( function.relu )
			{
				output += "        r = r < 0 ? 0 : r;\n";
			}
			output += "        d |= (static_cast<std::uint32_t>(r) & ";
			output += std::to_string( ( 1u << bits ) - 1 );
			output += "u) << i;\n    }\n    return d;\n}\n";
		}

		template <std::size_t Index>
		void write_lane_helper( ir::width, std::string_view prefix, std::string& output )
		{
			write_lane_function( lane_functions[ Index ], prefix, output );
		}

		template <std::size_t... Indexes>
		constexpr std::array<helper_writer, sizeof...( Indexes )> lane_writers(
		    std::index_sequence<Indexes...> )
		{
			return { write_lane_helper<Indexes>... };
		}

		constexpr auto lane_helper_writers
		    = lane_writers( std::make_index_sequence<std::size( lane_functions )>() );

		void write_numeric_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda/std/numeric>\n";
		}

		// On sm_90+ NVCC 13.5 lowers __vadd2 to add.u16x2, bit-identical to add.s16x2.
		std::string_view half_lanes_intrinsic( const ir::packed_integer& operation )
		{
			const bool minimum = operation.operation == ir::packed_operation::minimum;
			switch ( operation.operation )
			{
			case ir::packed_operation::add:
				return operation.saturate ? std::string_view{} : "__vadd2";
			case ir::packed_operation::minimum:
			case ir::packed_operation::maximum:
				if ( operation.relu )
				{
					return minimum ? "__vimin_s16x2_relu"
					               : "__vimax_s16x2_relu";
				}
				if ( operation.signed_lanes )
				{
					return minimum ? "__vmins2" : "__vmaxs2";
				}
				return minimum ? "__vminu2" : "__vmaxu2";
			default:
				return {};
			}
		}
	}

	void emit( context& renderer, const ir::packed_integer& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto arguments = [ & ]( std::string_view open, std::string_view close )
		{
			output += open;
			renderer.argument( operation.left );
			output += close;
			output += ", ";
			output += open;
			renderer.argument( operation.right );
			output += close;
			output += ')';
		};
		if ( operation.lane_bits == 32 )
		{
			if ( operation.relu )
			{
				output += "static_cast<std::uint32_t>(";
				output += operation.operation == ir::packed_operation::minimum
				    ? "__vimin_s32_relu("
				    : "__vimax_s32_relu(";
				arguments( "static_cast<std::int32_t>(", ")" );
				output += ')';
				return;
			}
			// `cuda::std::saturating_add` compiles to `add.sat.u32` for sm_120f.
			renderer.require_helper( write_numeric_header, ir::width::b32 );
			output += "cuda::std::saturating_add<std::uint32_t>(";
			arguments( {}, {} );
			return;
		}
		if ( operation.lane_bits == 16 )
		{
			if ( const auto name = half_lanes_intrinsic( operation ); !name.empty() )
			{
				output += name;
				output += '(';
				arguments( {}, {} );
				return;
			}
		}
		const lane_function function{ operation.operation, operation.lane_bits,
		    operation.signed_lanes, operation.saturate, operation.relu };
		const auto index = static_cast<std::size_t>(
		    std::find( std::begin( lane_functions ), std::end( lane_functions ), function )
		    - std::begin( lane_functions ) );
		renderer.require_helper( lane_helper_writers[ index ], ir::width::b32 );
		output += renderer.prefix();
		output += lane_function_name( function );
		output += '(';
		if ( operation.operation == ir::packed_operation::negate )
		{
			renderer.argument( operation.left );
			output += ')';
			return;
		}
		arguments( {}, {} );
	}
}
