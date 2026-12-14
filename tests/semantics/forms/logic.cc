#include "families.hh"

#include <array>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		std::uint64_t bitwise_and( const form& item, const input& values, std::size_t )
		{
			return values.a & values.b & mask( item.type.bits );
		}

		std::uint64_t bitwise_or( const form& item, const input& values, std::size_t )
		{
			return ( values.a | values.b ) & mask( item.type.bits );
		}

		std::uint64_t bitwise_xor( const form& item, const input& values, std::size_t )
		{
			return ( values.a ^ values.b ) & mask( item.type.bits );
		}

		std::uint64_t bitwise_not( const form& item, const input& values, std::size_t )
		{
			return ~( values.a & mask( item.type.bits ) );
		}

		std::uint64_t shift(
		    const form& item, std::uint64_t value, bool left, std::uint32_t amount )
		{
			const unsigned bits = item.type.bits;
			const auto a = value & mask( bits );
			if ( left )
			{
				return amount >= bits ? 0 : a << amount;
			}
			const auto sign
			    = item.type.is_signed ? std::uint64_t{ 1 } << ( bits - 1 ) : 0;
			const auto fill = ( a & sign ) != 0 ? mask( bits ) : 0;
			return amount >= bits ? fill : ( ( a ^ fill ) >> amount ) ^ fill;
		}

		void write_shift_body( const form& item, std::ostream& out )
		{
			out << "\tcvt.u32.u64 %amount, %raw_b;\n";
			write_standard_body( item, out );
		}

		// PTX ISA 9.7.9.6: immLut = F(0xF0, 0xCC, 0xAA), so table bit a*4 + b*2 + c selects
		// the minterm of inputs (a, b, c).
		std::uint64_t lookup(
		    std::uint32_t table, std::uint64_t a, std::uint64_t b, std::uint64_t c )
		{
			std::uint64_t result = 0;
			for ( unsigned index = 0; index < 8; ++index )
			{
				if ( ( ( table >> index ) & 1u ) != 0 )
				{
					result |= ( ( index & 4u ) != 0 ? a : ~a )
					    & ( ( index & 2u ) != 0 ? b : ~b )
					    & ( ( index & 1u ) != 0 ? c : ~c );
				}
			}
			return result & mask( 32 );
		}

		std::uint64_t predicate_bit( std::uint64_t raw )
		{
			return ( raw >> 32 ) & 1u;
		}

		// Rotating the truth-table words exercises every index at every bit position.
		// Bit 32 of b and c seeds .BoolOp without changing the 32-bit operands.
		std::vector<input> lookup_inputs()
		{
			std::vector<std::array<std::uint64_t, 3>> triples;
			const auto rotate = []( std::uint64_t value, unsigned shift )
			{
				return ( ( value << shift ) | ( value >> ( 32 - shift ) ) )
				    & mask( 32 );
			};
			for ( unsigned shift = 0; shift < 8; ++shift )
			{
				triples.push_back( { rotate( 0xf0f0f0f0u, shift ),
				    rotate( 0xccccccccu, shift ), rotate( 0xaaaaaaaau, shift ) } );
			}
			constexpr std::array<std::uint64_t, 5> edges{
			    0, 1, 0x7fffffffu, 0x80000000u, 0xffffffffu };
			for ( const auto a : edges )
			{
				for ( const auto b : edges )
				{
					for ( const auto c : edges )
					{
						triples.push_back( { a, b, c } );
					}
				}
			}
			std::uint64_t state = 0x9e3779b97f4a7c15ull;
			const auto next = [ &state ]
			{
				state += 0x9e3779b97f4a7c15ull;
				auto value = state;
				value = ( value ^ ( value >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
				value = ( value ^ ( value >> 27 ) ) * 0x94d049bb133111ebull;
				return value ^ ( value >> 31 );
			};
			while ( triples.size() < thread_count / 2 )
			{
				triples.push_back( { next(), next(), next() } );
			}
			std::vector<input> result;
			for ( std::size_t index = 0; index < triples.size(); ++index )
			{
				const auto [ a, b, c ] = triples[ index ];
				const auto b_flag = std::uint64_t{ index & 1u } << 32;
				const auto c_flag = std::uint64_t{ ( index >> 1 ) & 1u } << 32;
				const input values{ a, b ^ b_flag, c ^ c_flag, 0 };
				result.push_back( values );
				result.push_back( { values.a, values.b, values.c, 1 } );
			}
			return result;
		}

		struct lookup_source
		{
			std::string_view text;
			std::optional<std::uint64_t> constant;

			[[nodiscard]] std::uint64_t value( std::uint64_t operand ) const
			{
				return constant.value_or( operand );
			}
		};

		void append_lookup( std::vector<form>& result, std::uint32_t table,
		    const lookup_source& a, const lookup_source& b, const lookup_source& c,
		    std::span<const input> inputs )
		{
			auto& item
			    = result.emplace_back( make_form( "lop3.b32", make_scalar( 'b', 32 ),
			        "%d, " + std::string( a.text ) + ", " + std::string( b.text ) + ", "
			            + std::string( c.text ) + ", " + std::to_string( table ) ) );
			item.boundaries.assign( inputs.begin(), inputs.end() );
			item.reference = lane_reference(
			    [ table, a, b, c ](
			        const form&, const input& values, std::size_t ) -> std::uint64_t
			    {
				    return lookup( table, a.value( values.a ), b.value( values.b ),
				        c.value( values.c ) );
			    } );
		}

		struct combined_case
		{
			std::string_view operation;
			std::uint32_t table{};
			std::string_view destination;
			std::string_view first;
			std::string_view predicate;
		};

		// Writes %r|%p as (%p << 32) | %r; %r starts as a, %p as bit 32 of b, %q as bit 32
		// of c, so aliased operands and skipped instructions are visible.
		void write_combined_body( const form& item, std::ostream& out )
		{
			out << "\tcvt.u32.u64 %lc, %raw_c;\n"
			    << "\tshr.b64 %value, %raw_b, 32;\n\tand.b64 %value, %value, 1;\n"
			    << "\tsetp.ne.u64 %p, %value, 0;\n"
			    << "\tshr.b64 %value, %raw_c, 32;\n\tand.b64 %value, %value, 1;\n"
			    << "\tsetp.ne.u64 %q, %value, 0;\n\tmov.b32 %r, %a;\n";
			write_dispatch( out, item.instruction );
			out << "done:\n\tcvt.u64.u32 %value, %r;\n\tselp.u64 %d, 4294967296, 0, "
			       "%p;\n"
			    << "\tor.b64 %value, %value, %d;\n\tst.global.u64 [%out], %value;\n";
		}

		void append_combined( std::vector<form>& result, const combined_case& with,
		    std::span<const input> inputs )
		{
			auto& item = result.emplace_back(
			    make_form( "lop3." + std::string( with.operation ) + ".b32",
			        make_scalar( 'b', 32 ),
			        std::string( with.destination ) + ", " + std::string( with.first )
			            + ", %b, %lc, " + std::to_string( with.table ) + ", "
			            + std::string( with.predicate ),
			        64 ) );
			item.declarations = "\t.reg .b32 %r, %lc;\n\t.reg .pred %p, %q;\n";
			item.boundaries.assign( inputs.begin(), inputs.end() );
			item.body = write_combined_body;
			item.reference
			    = [ with ]( const form&, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				const auto initial = values.a & mask( 32 );
				const auto initial_predicate = predicate_bit( values.b );
				if ( !is_active( values, guard_mode ) )
				{
					return ( initial_predicate << 32 ) | initial;
				}
				const auto d = lookup( with.table, values.a, values.b, values.c );
				bool source = false;
				if ( with.predicate == "%q" || with.predicate == "!%q" )
				{
					source = ( predicate_bit( values.c ) != 0 )
					    == ( with.predicate == "%q" );
				}
				else if ( with.predicate == "%p" )
				{
					source = initial_predicate != 0;
				}
				else
				{
					source = with.predicate != "0";
				}
				const bool flag = with.operation == "and" ? ( d != 0 && source )
				                                          : ( d != 0 || source );
				const auto low = with.destination.starts_with( "_" ) ? initial : d;
				return ( std::uint64_t{ flag } << 32 ) | low;
			};
		}
	}

	std::vector<form> logic_forms()
	{
		std::vector<form> result;
		for ( const auto& t : std::array{ make_scalar( 'b', 16 ), make_scalar( 'b', 32 ),
		          make_scalar( 'b', 64 ), scalar{ "pred", 1, false } } )
		{
			for ( const auto& [ name, compute, operands ] :
			    std::array{ std::tuple{ "and", bitwise_and, "%d, %a, %b" },
			        std::tuple{ "or", bitwise_or, "%d, %a, %b" },
			        std::tuple{ "xor", bitwise_xor, "%d, %a, %b" },
			        std::tuple{ "not", bitwise_not, "%d, %a" } } )
			{
				auto& item = result.emplace_back(
				    make_form( std::string( name ) + "." + t.name, t, operands ) );
				item.boundaries = standard_boundaries( item.type.bits );
				item.reference = lane_reference( compute );
			}
		}
		for ( const char kind : { 'b', 'u', 's' } )
		{
			for ( const unsigned bits : { 16u, 32u, 64u } )
			{
				const auto t = make_scalar( kind, bits );
				const std::array<std::uint64_t, 8> amounts{
				    0, 1, bits - 1, bits, bits + 1, 63, 64, 0xffffffffull };
				const auto shifted_values = boundary_values( bits, bits );
				const auto boundaries = boundary_inputs( shifted_values, amounts );
				const auto append = [ & ]( bool left, std::string_view operands,
				                        std::string_view amount_type,
				                        std::optional<std::uint32_t> immediate )
				{
					auto& item = result.emplace_back( make_form(
					    ( left ? "shl." : "shr." ) + t.name, t, operands ) );
					item.declarations = "\t.reg ." + std::string( amount_type )
					    + " %amount;\n";
					item.boundaries = boundaries;
					item.body = write_shift_body;
					item.reference = lane_reference(
					    [ left, immediate ]( const form& shifted,
					        const input& values, std::size_t ) -> std::uint64_t
					    {
						    return shift( shifted, values.a, left,
						        immediate.value_or(
						            static_cast<std::uint32_t>(
						                values.b ) ) );
					    } );
				};
				for ( const bool left : { true, false } )
				{
					if ( left && kind != 'b' )
					{
						continue;
					}
					for ( const unsigned amount :
					    { 0u, bits - 1, bits, bits + 1 } )
					{
						append( left, "%d, %a, " + std::to_string( amount ),
						    "u32", amount );
					}
					for ( const auto amount_type : { "b32", "u32", "s32" } )
					{
						append( left, "%d, %a, %amount", amount_type,
						    std::nullopt );
					}
				}
			}
		}
		const auto inputs = lookup_inputs();
		const lookup_source a{ "%a", std::nullopt };
		const lookup_source b{ "%b", std::nullopt };
		const lookup_source c{ "%c", std::nullopt };
		for ( std::uint32_t table = 0; table < 256; ++table )
		{
			append_lookup( result, table, a, b, c, inputs );
		}
		append_lookup( result, 0xe8, { "252641535", 0x0f0f00ffu }, b, c, inputs );
		append_lookup( result, 0x96, a, { "2147483649", 0x80000001u }, c, inputs );
		append_lookup( result, 0x1e, a, b, { "4294967295", 0xffffffffu }, inputs );
		for ( const auto& with : std::array<combined_case, 11>{ {
		          { "and", 0x80, "%r|%p", "%a", "%q" },
		          { "or", 0x80, "%r|%p", "%a", "%q" },
		          { "and", 0xe8, "%r|%p", "%a", "!%q" },
		          { "or", 0x96, "%r|%p", "%a", "!%q" },
		          { "and", 0x3f, "_|%p", "%a", "%q" },
		          { "or", 0x01, "_|%p", "%a", "!%q" },
		          { "and", 0xfe, "%r|%p", "%r", "%p" },
		          { "or", 0x78, "%r|%p", "%r", "%p" },
		          { "and", 0xca, "%r|%p", "%a", "2" },
		          { "or", 0x00, "%r|%p", "%a", "0" },
		          { "or", 0x6a, "_|%p", "%r", "%p" },
		      } } )
		{
			append_combined( result, with, inputs );
		}
		return result;
	}
}
