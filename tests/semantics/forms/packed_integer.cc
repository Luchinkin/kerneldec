// Packed set: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		struct lane_spec
		{
			char operation{};
			unsigned bits{};
			bool sign{};
			bool saturate{};
			bool relu{};
		};

		// PTX ISA 9.7.1.1-9.7.1.14: each lane is computed exactly; `.sat` clamps to the lane
		// range and `.relu` raises negative results to zero.
		std::uint64_t compute_lanes(
		    const lane_spec& spec, std::uint64_t a, std::uint64_t b )
		{
			std::uint64_t result = 0;
			for ( unsigned shift = 0; shift < 32; shift += spec.bits )
			{
				const auto x = static_cast<std::int64_t>(
				    extend( a >> shift, spec.bits, spec.sign ) );
				const auto y = static_cast<std::int64_t>(
				    extend( b >> shift, spec.bits, spec.sign ) );
				std::int64_t lane{};
				switch ( spec.operation )
				{
				case '+':
					lane = x + y;
					break;
				case '-':
					lane = x - y;
					break;
				case '<':
					lane = std::min( x, y );
					break;
				case '>':
					lane = std::max( x, y );
					break;
				default:
					lane = -x;
					break;
				}
				if ( spec.saturate )
				{
					const auto half = std::int64_t{ 1 } << ( spec.bits - 1 );
					lane = spec.sign
					    ? std::clamp( lane, -half, half - 1 )
					    : std::clamp( lane, std::int64_t{}, 2 * half - 1 );
				}
				if ( spec.relu )
				{
					lane = std::max( lane, std::int64_t{} );
				}
				result |= ( static_cast<std::uint64_t>( lane ) & mask( spec.bits ) )
				    << shift;
			}
			return result;
		}

		// Each lane sees every pair of boundary values.
		std::vector<input> lane_boundaries( unsigned bits )
		{
			const auto sign = std::uint64_t{ 1 } << ( bits - 1 );
			const std::array<std::uint64_t, 6> values{
			    0, 1, sign - 1, sign, sign + 1, mask( bits ) };
			std::vector<std::uint64_t> words;
			for ( const std::size_t step : { 1u, 2u } )
			{
				for ( std::size_t first = 0; first < values.size(); ++first )
				{
					std::uint64_t word = 0;
					for ( unsigned lane = 0; lane * bits < 32; ++lane )
					{
						word |= values[ ( first + lane * step )
						            % values.size() ]
						    << ( lane * bits );
					}
					words.push_back( word );
				}
			}
			return boundary_inputs( words, words );
		}

		std::string spelling_of( const lane_spec& spec, std::string_view base )
		{
			std::string result( base );
			if ( spec.saturate )
			{
				result += ".sat";
			}
			if ( spec.relu )
			{
				result += ".relu";
			}
			result += spec.sign ? ".s" : ".u";
			result += std::to_string( spec.bits );
			if ( spec.bits != 32 )
			{
				result += spec.bits == 16 ? "x2" : "x4";
			}
			return result;
		}

		void append_lanes( std::vector<form>& result, const lane_spec& spec,
		    std::string spelling, std::string_view operands, unsigned target, char variant,
		    std::optional<std::uint64_t> right_literal = std::nullopt )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'u', 32 ), operands ) );
			item.target = target;
			item.target_variant = variant;
			item.boundaries = spec.bits == 32 ? standard_boundaries( 32 )
			                                  : lane_boundaries( spec.bits );
			item.reference = lane_reference(
			    [ spec, right_literal ]( const form&, const input& values, std::size_t )
			    {
				    return compute_lanes(
				        spec, values.a, right_literal.value_or( values.b ) );
			    } );
		}
	}

	std::vector<form> packed_integer_forms()
	{
		std::vector<form> result;
		const auto append = [ & ]( std::string_view base, const lane_spec& spec,
		                        unsigned target, char variant )
		{
			append_lanes( result, spec, spelling_of( spec, base ),
			    spec.operation == 'n' ? "%d, %a" : "%d, %a, %b", target, variant );
		};
		for ( const bool sign : { false, true } )
		{
			append( "add", { '+', 16, sign }, 90, 0 );
			append( "min", { '<', 16, sign }, 90, 0 );
			append( "max", { '>', 16, sign }, 90, 0 );
		}
		for ( const unsigned bits : { 16u, 32u } )
		{
			append( "min", { '<', bits, true, false, true }, 90, 0 );
			append( "max", { '>', bits, true, false, true }, 90, 0 );
		}
		// The CUDA headers spell the qualifier after the type; literals are allowed for .s32.
		append_lanes(
		    result, { '>', 16, true, false, true }, "max.s16x2.relu", "%d, %a, %b", 90, 0 );
		append_lanes(
		    result, { '<', 32, true, false, true }, "min.s32.relu", "%d, %a, %b", 90, 0 );
		append_lanes(
		    result, { '>', 32, true, false, true }, "max.relu.s32", "%d, %a, 0", 90, 0, 0 );
		for ( const bool sign : { false, true } )
		{
			for ( const bool saturate : { false, true } )
			{
				append( "add", { '+', 8, sign, saturate }, 120, 'f' );
				append( "sub", { '-', 8, sign, saturate }, 120, 'f' );
			}
			append( "add", { '+', 16, sign, true }, 120, 'f' );
			append( "min", { '<', 8, sign }, 120, 'f' );
			append( "max", { '>', 8, sign }, 120, 'f' );
		}
		append( "min", { '<', 8, true, false, true }, 120, 'f' );
		append( "max", { '>', 8, true, false, true }, 120, 'f' );
		append( "neg", { 'n', 8, true }, 120, 'f' );
		append( "add", { '+', 32, false, true }, 120, 'f' );
		append_lanes(
		    result, { '+', 8, true, true }, "add.s8x4.sat", "%d, %a, %b", 120, 'f' );
		append_lanes( result, { '+', 32, false, true }, "add.sat.u32", "%d, %a, 4294967295",
		    120, 'f', 0xffffffffull );
		// PTX ISA 9.7.7.1: the last four comparison operators are unsigned aliases.
		for ( const std::string_view comparison :
		    { "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs" } )
		{
			const auto append_set = [ & ]( std::string_view type )
			{
				auto& item = result.emplace_back( make_form(
				    "set." + std::string( comparison ) + "." + std::string( type ),
				    make_scalar( 'b', 32 ), "%d, %a, %b" ) );
				item.target = 107;
				item.target_variant = 'f';
				item.doc_derived = true;
			};
			append_set( "u8x4" );
			append_set( "u16x2" );
			if ( comparison != "lo" && comparison != "ls" && comparison != "hi"
			    && comparison != "hs" )
			{
				append_set( "s8x4" );
				append_set( "s16x2" );
			}
		}
		return result;
	}
}
