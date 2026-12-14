#include "families.hh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// PTX ISA 9.7.9.7: shift b:a by min(c, 32) (.clamp) or c & 31 (.wrap); shf.l keeps
		// the 32 most significant bits, shf.r the 32 least significant ones.
		std::uint64_t funnel( bool left, bool clamp, std::uint64_t low, std::uint64_t high,
		    std::uint64_t amount )
		{
			const auto count = static_cast<std::uint32_t>( amount );
			const auto shift = clamp ? std::min( count, 32u ) : count & 31u;
			const auto value = ( ( high & mask( 32 ) ) << 32 ) | ( low & mask( 32 ) );
			return ( left ? ( value << shift ) >> 32 : value >> shift ) & mask( 32 );
		}

		// Bits above bit 31 of the raw shift amount must not affect the result.
		std::vector<input> funnel_inputs()
		{
			std::vector<std::uint64_t> amounts;
			for ( std::uint64_t amount = 0; amount <= 70; ++amount )
			{
				amounts.push_back( amount );
			}
			for ( const std::uint64_t amount :
			    { 95u, 96u, 100u, 127u, 128u, 255u, 0x7fffffffu, 0x80000000u,
			        0x80000001u, 0x80000020u, 0xffffffe0u, 0xffffffffu } )
			{
				amounts.push_back( amount );
			}
			constexpr std::array<std::uint64_t, 7> words{
			    0, 1, 0x7fffffffu, 0x80000000u, 0xffffffffu, 0x12345678u, 0xdeadbeefu };
			std::vector<input> result;
			const auto append
			    = [ & ]( std::uint64_t a, std::uint64_t b, std::uint64_t c )
			{
				const auto raw_c
				    = c | ( ( result.size() & 6u ) * 0x5a5a0000'00000000ull );
				result.push_back( { a, b, raw_c, 0 } );
				result.push_back( { a, b, raw_c, 1 } );
			};
			for ( const auto amount : amounts )
			{
				append( 0x89abcdefu, 0x01234567u, amount );
			}
			for ( std::size_t index = 0; result.size() < thread_count; ++index )
			{
				append( words[ index % words.size() ],
				    words[ ( index / words.size() ) % words.size() ],
				    amounts[ ( index * 5 ) % amounts.size() ] );
			}
			return result;
		}

		struct funnel_source
		{
			std::string text;
			char field{};
			std::uint64_t constant{};

			[[nodiscard]] std::uint64_t value( const input& values ) const
			{
				switch ( field )
				{
				case 'a':
					return values.a;
				case 'b':
					return values.b;
				case 'c':
					return values.c;
				default:
					return constant;
				}
			}
		};

		void append_funnel( std::vector<form>& result, bool left, bool clamp,
		    const funnel_source& low, const funnel_source& high,
		    const funnel_source& amount, const std::vector<input>& inputs,
		    std::string amount_type = {} )
		{
			auto& item = result.emplace_back(
			    make_form( std::string( left ? "shf.l." : "shf.r." )
			            + ( clamp ? "clamp" : "wrap" ) + ".b32",
			        make_scalar( 'b', 32 ),
			        "%d, " + low.text + ", " + high.text + ", " + amount.text ) );
			if ( !amount_type.empty() )
			{
				item.declarations = "\t.reg ." + amount_type + " %amount;\n";
				item.body = []( const form& written, std::ostream& out )
				{
					out << "\tcvt.u32.u64 %amount, %raw_c;\n";
					write_standard_body( written, out );
				};
			}
			item.boundaries = inputs;
			item.reference = lane_reference(
			    [ left, clamp, low, high, amount ](
			        const form&, const input& values, std::size_t ) -> std::uint64_t
			    {
				    return funnel( left, clamp, low.value( values ),
				        high.value( values ), amount.value( values ) );
			    } );
		}
	}

	std::vector<form> funnel_forms()
	{
		std::vector<form> result;
		const auto inputs = funnel_inputs();
		const funnel_source a{ "%a", 'a' };
		const funnel_source b{ "%b", 'b' };
		const funnel_source c{ "%c", 'c' };
		for ( const bool left : { true, false } )
		{
			for ( const bool clamp : { true, false } )
			{
				append_funnel( result, left, clamp, a, b, c, inputs );
				for ( const auto amount_type : { "u32", "s32" } )
				{
					append_funnel( result, left, clamp, a, b,
					    { "%amount", 'c' }, inputs, amount_type );
				}
				for ( const std::uint64_t amount : { 0ull, 1ull, 31ull, 32ull,
				          33ull, 64ull, 0xffffffffull, 0x100000021ull } )
				{
					append_funnel( result, left, clamp, a, b,
					    { std::to_string( amount ), 'k', amount }, inputs );
				}
			}
		}
		append_funnel(
		    result, false, false, { "2309737967", 'k', 0x89abcdefu }, b, c, inputs );
		append_funnel( result, true, true, a, { "19088743", 'k', 0x01234567u }, c, inputs );
		append_funnel( result, true, false, a, a, c, inputs );
		append_funnel( result, false, true, b, b, c, inputs );
		return result;
	}
}
