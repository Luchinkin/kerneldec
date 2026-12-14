#include "families.hh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// PTX ISA 9.7.10.25: each .s32 source saturates to the convert type; b lands in the
		// low `bits`, a above it, and c's low bits fill the rest of a narrow result.
		std::uint64_t pack( unsigned bits, bool is_signed, bool fill, const input& values )
		{
			const auto saturate = [ & ]( std::uint64_t raw ) -> std::uint64_t
			{
				const auto value
				    = static_cast<std::int64_t>( static_cast<std::int32_t>(
				        static_cast<std::uint32_t>( raw ) ) );
				const std::int64_t maximum = is_signed
				    ? ( std::int64_t{ 1 } << ( bits - 1 ) ) - 1
				    : ( std::int64_t{ 1 } << bits ) - 1;
				const std::int64_t minimum = is_signed ? -maximum - 1 : 0;
				return static_cast<std::uint64_t>(
				           std::clamp( value, minimum, maximum ) )
				    & mask( bits );
			};
			auto result = saturate( values.b ) | saturate( values.a ) << bits;
			if ( fill )
			{
				result |= values.c << ( 2 * bits );
			}
			return result & mask( 32 );
		}
	}

	std::vector<form> pack_forms()
	{
		std::vector<form> result;
		const auto source = make_scalar( 's', 32 );
		const auto values = boundary_values( 32, 32 );
		auto boundaries = boundary_inputs( values, values );
		for ( const unsigned bits : { 2u, 4u, 8u, 16u } )
		{
			for ( const bool is_signed : { false, true } )
			{
				const bool fill = bits != 16;
				const auto name = "cvt.pack.sat."
				    + std::string( is_signed ? "s" : "u" ) + std::to_string( bits )
				    + ".s32" + ( fill ? ".b32" : "" );
				const std::string operands = fill ? "%d, %a, %b, %c" : "%d, %a, %b";
				for ( const bool immediate_fill : { false, true } )
				{
					if ( immediate_fill && !fill )
					{
						continue;
					}
					auto& item = result.emplace_back( make_form( name, source,
					    immediate_fill ? "%d, %a, %b, 0x5a5a5a5a" : operands,
					    32 ) );
					item.boundaries = boundaries;
					item.reference = lane_reference(
					    [ bits, is_signed, fill, immediate_fill ](
					        const form&, const input& inputs, std::size_t )
					    {
						    auto copy = inputs;
						    if ( immediate_fill )
						    {
							    copy.c = 0x5a5a5a5a;
						    }
						    return pack( bits, is_signed, fill, copy );
					    } );
				}
			}
		}
		return result;
	}
}
