#include "families.hh"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		std::uint32_t flush( std::uint32_t value )
		{
			return ( value & 0x7f800000u ) == 0 ? value & 0x80000000u : value;
		}

		// PTX ISA 9.7.3.7: JIT-compiled for sm_20 and newer, sm_1x mad.f32 is
		// fma.rn.ftz.f32 (subnormal operands and results flush to signed zero, NaN results
		// are 0x7fffffff); .sat clamps to [+0, 1] with NaN giving +0.
		std::uint32_t fused(
		    bool saturate, std::uint32_t a, std::uint32_t b, std::uint32_t c )
		{
			const auto result = std::fmaf( std::bit_cast<float>( flush( a ) ),
			    std::bit_cast<float>( flush( b ) ),
			    std::bit_cast<float>( flush( c ) ) );
			auto bits = std::isnan( result )
			    ? 0x7fffffffu
			    : flush( std::bit_cast<std::uint32_t>( result ) );
			if ( saturate )
			{
				bits = bits > 0x7f800000u
				    ? 0u
				    : ( bits > 0x3f800000u ? 0x3f800000u : bits );
			}
			return bits;
		}

		void add_multiply_add_forms( std::vector<form>& result )
		{
			constexpr std::array<std::uint64_t, 13> values{ 0, 0x80000000u, 0x3f800000u,
			    0xbf800000u, 0x3fc00000u, 0x00800000u, 0x00000001u, 0x807fffffu,
			    0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f7fffffu, 0x40400000u };
			for ( const std::string modifiers : { "", ".ftz", ".sat", ".ftz.sat" } )
			{
				auto& item
				    = result.emplace_back( make_form( "mad" + modifiers + ".f32",
				        make_scalar( 'b', 32 ), "%d, %a, %b, %c" ) );
				item.target = 13;
				item.boundaries = boundary_inputs( values, values );
				const bool saturate = modifiers.ends_with( "sat" );
				item.reference = lane_reference(
				    [ saturate ]( const form&, const input& values,
				        std::size_t ) -> std::uint64_t
				    {
					    return fused( saturate,
					        static_cast<std::uint32_t>( values.a ),
					        static_cast<std::uint32_t>( values.b ),
					        static_cast<std::uint32_t>( values.c ) );
				    } );
			}
		}
	}

	std::vector<form> legacy_forms()
	{
		std::vector<form> result;
		add_multiply_add_forms( result );
		return result;
	}
}
