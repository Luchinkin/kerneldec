#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		struct operand_values
		{
			std::uint64_t a{};
			std::uint64_t b{};
			std::uint64_t sign{};
		};

		operand_values read( const form& item, const input& values )
		{
			const unsigned bits = item.type.bits;
			return { values.a & mask( bits ), values.b & mask( bits ),
			    item.type.is_signed ? std::uint64_t{ 1 } << ( bits - 1 ) : 0 };
		}

		bool is_less( const operand_values& value )
		{
			return ( value.a ^ value.sign ) < ( value.b ^ value.sign );
		}

		std::uint64_t high_product( std::uint64_t a, std::uint64_t b, unsigned bits )
		{
			// ISA 9.7.1.3: extract the upper half of the full product, using base-2^32 limbs.
			if ( bits < 64 )
			{
				return ( a * b ) >> bits;
			}
			const auto al = a & 0xffffffffull;
			const auto bl = b & 0xffffffffull;
			const auto ah = a >> 32;
			const auto bh = b >> 32;
			const auto middle = ah * bl + ( ( al * bl ) >> 32 );
			const auto carry = ( middle & 0xffffffffull ) + al * bh;
			return ah * bh + ( middle >> 32 ) + ( carry >> 32 );
		}

		std::uint64_t add( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return value.a + value.b;
		}

		std::uint64_t subtract( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return value.a - value.b;
		}

		std::uint64_t minimum( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return is_less( value ) ? value.a : value.b;
		}

		std::uint64_t maximum( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return is_less( value ) ? value.b : value.a;
		}

		std::uint64_t multiply_low( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return value.a * value.b;
		}

		std::uint64_t multiply_high( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			auto result = high_product( value.a, value.b, item.type.bits );
			if ( ( value.a & value.sign ) != 0 )
			{
				result -= value.b;
			}
			if ( ( value.b & value.sign ) != 0 )
			{
				result -= value.a;
			}
			return result;
		}

		std::uint64_t multiply_wide( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return extend( value.a, item.type.bits, item.type.is_signed )
			    * extend( value.b, item.type.bits, item.type.is_signed );
		}

		std::uint64_t multiply_add_low(
		    const form& item, const input& values, std::size_t thread )
		{
			return multiply_low( item, values, thread ) + values.c;
		}

		std::uint64_t multiply_add_high(
		    const form& item, const input& values, std::size_t thread )
		{
			return multiply_high( item, values, thread ) + values.c;
		}

		std::uint64_t multiply_add_wide(
		    const form& item, const input& values, std::size_t thread )
		{
			return multiply_wide( item, values, thread ) + values.c;
		}

		std::uint64_t negate( const form& item, const input& values, std::size_t )
		{
			return 0 - read( item, values ).a;
		}

		std::uint64_t absolute( const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return ( value.a & value.sign ) != 0 ? 0 - value.a : value.a;
		}

		struct product
		{
			std::string_view name;
			lane_function compute;
			bool accumulates{};
			bool wide{};
		};

		constexpr std::uint64_t word_mask = 0xffffffffull;

		struct signed_magnitudes
		{
			std::uint64_t a{};
			std::uint64_t b{};
			bool a_negative{};
			bool b_negative{};
		};

		signed_magnitudes split_signs( const form& item, const input& values )
		{
			const auto value = read( item, values );
			const auto bits = item.type.bits;
			const bool a_negative = ( value.a & value.sign ) != 0;
			const bool b_negative = ( value.b & value.sign ) != 0;
			return { a_negative ? ( 0 - value.a ) & mask( bits ) : value.a,
			    b_negative ? ( 0 - value.b ) & mask( bits ) : value.b, a_negative,
			    b_negative };
		}

		// ISA 9.7.1.9: quotient truncated toward zero; boundaries exclude zero divisors.
		std::uint64_t divide( const form& item, const input& values, std::size_t )
		{
			const auto value = split_signs( item, values );
			const auto quotient = value.a / value.b;
			return value.a_negative != value.b_negative ? 0 - quotient : quotient;
		}

		// ISA 9.7.1.10: the remainder takes the dividend's sign.
		std::uint64_t remainder( const form& item, const input& values, std::size_t )
		{
			const auto value = split_signs( item, values );
			const auto rest = value.a % value.b;
			return value.a_negative ? 0 - rest : rest;
		}

		std::int64_t signed_word( std::uint64_t value )
		{
			return static_cast<std::int64_t>( extend( value, 32, true ) );
		}

		std::uint64_t saturate_word( std::int64_t value )
		{
			const auto clamped = std::clamp<std::int64_t>( value,
			    std::numeric_limits<std::int32_t>::min(),
			    std::numeric_limits<std::int32_t>::max() );
			return static_cast<std::uint64_t>( clamped ) & word_mask;
		}

		std::uint64_t add_saturate( const form&, const input& values, std::size_t )
		{
			return saturate_word( signed_word( values.a ) + signed_word( values.b ) );
		}

		std::uint64_t subtract_saturate( const form&, const input& values, std::size_t )
		{
			return saturate_word( signed_word( values.a ) - signed_word( values.b ) );
		}

		// ISA 9.7.1.5: XOR of `b << i` for every set bit i of `a`, split into 64-bit halves,
		// then XOR with `c`.
		std::uint64_t carryless_product( std::uint64_t a, std::uint64_t b, bool high )
		{
			std::uint64_t low = 0;
			std::uint64_t upper = 0;
			for ( unsigned bit = 0; bit < 64; ++bit )
			{
				if ( ( ( a >> bit ) & 1 ) != 0 )
				{
					low ^= b << bit;
					upper ^= bit == 0 ? 0 : b >> ( 64 - bit );
				}
			}
			return high ? upper : low;
		}

		std::uint64_t carryless_multiply_add_low(
		    const form&, const input& values, std::size_t )
		{
			return carryless_product( values.a, values.b, false ) ^ values.c;
		}

		std::uint64_t carryless_multiply_add_high(
		    const form&, const input& values, std::size_t )
		{
			return carryless_product( values.a, values.b, true ) ^ values.c;
		}

		// ISA 9.7.1.4: the upper half of the signed product plus c, limited to the s32 range.
		std::uint64_t multiply_add_high_saturate(
		    const form&, const input& values, std::size_t )
		{
			const auto high
			    = ( signed_word( values.a ) * signed_word( values.b ) ) >> 32;
			return saturate_word( high + signed_word( values.c ) );
		}

		// ISA 9.7.1.6: a 24x24-bit product of the low 24 bits of each operand; the 64-bit
		// wraparound product equals the sign- or zero-extended 48-bit result.
		std::uint64_t product24( const form& item, const input& values )
		{
			return extend( values.a, 24, item.type.is_signed )
			    * extend( values.b, 24, item.type.is_signed );
		}

		std::uint64_t multiply24_low( const form& item, const input& values, std::size_t )
		{
			return product24( item, values );
		}

		std::uint64_t multiply24_high( const form& item, const input& values, std::size_t )
		{
			return product24( item, values ) >> 16;
		}

		std::uint64_t multiply_add24_low(
		    const form& item, const input& values, std::size_t )
		{
			return product24( item, values ) + values.c;
		}

		std::uint64_t multiply_add24_high(
		    const form& item, const input& values, std::size_t )
		{
			return ( product24( item, values ) >> 16 ) + values.c;
		}

		std::uint64_t multiply_add24_high_saturate(
		    const form& item, const input& values, std::size_t )
		{
			return saturate_word( signed_word( product24( item, values ) >> 16 )
			    + signed_word( values.c ) );
		}

		std::uint64_t absolute_difference(
		    const form& item, const input& values, std::size_t )
		{
			const auto value = read( item, values );
			return values.c
			    + ( is_less( value ) ? value.b - value.a : value.a - value.b );
		}

		struct dot_spelling
		{
			std::string_view name;
			unsigned lanes{};
			unsigned left_bits{};
			unsigned right_offset{};
		};

		// ISA 9.7.1.24-25: lanes are sign- or zero-extended and accumulated modulo 2^32.
		std::uint64_t dot_product( const dot_spelling& spelling, bool left_signed,
		    bool right_signed, const input& values )
		{
			auto total = values.c;
			for ( unsigned lane = 0; lane < spelling.lanes; ++lane )
			{
				const auto left = extend( values.a >> ( spelling.left_bits * lane ),
				    spelling.left_bits, left_signed );
				const auto right
				    = extend( values.b >> ( 8 * ( spelling.right_offset + lane ) ),
				        8, right_signed );
				total += left * right;
			}
			return total;
		}

		enum class carry_kind : std::uint8_t
		{
			add,
			subtract,
			multiply_low,
			multiply_high,
		};

		struct carry_spelling
		{
			std::string_view name;
			carry_kind kind{};
			bool carry_in{};
			bool carry_out{};
		};

		struct carry_result
		{
			std::uint64_t value{};
			bool carry{};
		};

		carry_result add_words(
		    std::uint64_t a, std::uint64_t b, bool carry_in, unsigned bits )
		{
			const auto low
			    = ( a & word_mask ) + ( b & word_mask ) + ( carry_in ? 1 : 0 );
			if ( bits == 32 )
			{
				return { low & word_mask, ( low >> 32 ) != 0 };
			}
			const auto high = ( a >> 32 ) + ( b >> 32 ) + ( low >> 32 );
			return { ( high << 32 ) | ( low & word_mask ), ( high >> 32 ) != 0 };
		}

		// Measured on sm_120 (CUDA 13.5): sub.cc/subc compute a + ~b + CF and write the carry-out
		// (not a borrow) to CC.CF; sub.cc uses CF = 1. Add and subtract chains share the flag.
		carry_result subtract_words(
		    std::uint64_t a, std::uint64_t b, bool carry_in, unsigned bits )
		{
			return add_words( a, ~b & mask( bits ), carry_in, bits );
		}

		carry_result carry_chain(
		    const form& item, const input& values, carry_kind kind, bool carry_in )
		{
			const auto bits = item.type.bits;
			const auto value = read( item, values );
			auto left = value.a;
			auto right = value.b;
			if ( kind == carry_kind::multiply_low || kind == carry_kind::multiply_high )
			{
				left = ( kind == carry_kind::multiply_low
				               ? value.a * value.b
				               : multiply_high( item, values, 0 ) )
				    & mask( bits );
				right = values.c & mask( bits );
			}
			return kind == carry_kind::subtract
			    ? subtract_words( left, right, carry_in, bits )
			    : add_words( left, right, carry_in, bits );
		}

		bool carry_seed( std::size_t thread )
		{
			return ( ( thread >> 1 ) & 1 ) != 0;
		}

		// Each (a, b, c) occupies four consecutive threads covering both guards and both seeds.
		std::vector<input> carry_boundaries( unsigned bits )
		{
			const auto values = boundary_values( bits, bits );
			std::vector<input> result;
			result.reserve( values.size() * values.size() * 4 );
			for ( std::size_t left = 0; left < values.size(); ++left )
			{
				for ( std::size_t right = 0; right < values.size(); ++right )
				{
					const auto c = values[ ( left * 3 + right * 5 + 1 )
					    % values.size() ];
					for ( const std::uint64_t guard : { 0, 1, 0, 1 } )
					{
						result.push_back(
						    { values[ left ], values[ right ], c, guard } );
					}
				}
			}
			return result;
		}

		void write_carry_body( const form& item, std::ostream& out, bool observe_carry )
		{
			out << "\tshr.u32 %seed, %index, 1;\n\tand.b32 %seed, %seed, 1;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n";
			for ( const auto& [ label, guard ] :
			    std::array{ std::pair{ "", "" }, std::pair{ "positive:\n", "@%guard " },
			        std::pair{ "negative:\n", "@!%guard " } } )
			{
				out << label << "\tadd.cc.u32 %temp, %seed, 0xffffffff;\n\t"
				    << guard << item.instruction << '\n';
				if ( observe_carry )
				{
					out << "\tmov.u32 %flag, 0;\n\taddc.u32 %flag, %flag, 0;\n";
				}
				out << "\tbra done;\n";
			}
			out << "done:\n";
			if ( observe_carry )
			{
				out << "\tcvt.u64.u32 %value, %flag;\n";
			}
			else
			{
				write_value( out, item );
			}
			out << "\tst.global.u64 [%out], %value;\n";
		}

		void append_extended_forms( std::vector<form>& result )
		{
			const auto append
			    = [ & ]( std::string spelling, const scalar& value_type,
			          std::string_view operands, std::vector<input> boundaries,
			          reference_function reference ) -> form&
			{
				auto& item = result.emplace_back(
				    make_form( std::move( spelling ), value_type, operands ) );
				item.boundaries = std::move( boundaries );
				item.reference = std::move( reference );
				return item;
			};
			for ( const char kind : { 'u', 's' } )
			{
				for ( const unsigned bits : { 16u, 32u, 64u } )
				{
					const auto t = make_scalar( kind, bits );
					const auto values = boundary_values( bits, bits );
					std::vector<std::uint64_t> divisors;
					std::ranges::copy_if( values,
					    std::back_inserter( divisors ),
					    [ bits ]( std::uint64_t value )
					    { return ( value & mask( bits ) ) != 0; } );
					const auto boundaries = boundary_inputs( values, divisors );
					append( "div." + t.name, t, "%d, %a, %b", boundaries,
					    lane_reference( divide ) );
					append( "rem." + t.name, t, "%d, %a, %b", boundaries,
					    lane_reference( remainder ) );
					append( "sad." + t.name, t, "%d, %a, %b, %c",
					    standard_boundaries( bits ),
					    lane_reference( absolute_difference ) );
				}
			}
			const auto s32 = make_scalar( 's', 32 );
			append( "add.sat.s32", s32, "%d, %a, %b", standard_boundaries( 32 ),
			    lane_reference( add_saturate ) );
			append( "sub.sat.s32", s32, "%d, %a, %b", standard_boundaries( 32 ),
			    lane_reference( subtract_saturate ) );
			append( "mad.hi.sat.s32", s32, "%d, %a, %b, %c", standard_boundaries( 32 ),
			    lane_reference( multiply_add_high_saturate ) );

			constexpr std::array<std::uint64_t, 12> values24{ 0, 1, 0x7fffff, 0x800000,
			    0x800001, 0xffffff, 0x1000000, 0x7fffffff, 0x80000000, 0xffffffff,
			    0xaaaaaaaa, 0xff812345 };
			const auto boundaries24 = boundary_inputs( values24, values24 );
			for ( const char kind : { 'u', 's' } )
			{
				const auto t = make_scalar( kind, 32 );
				for ( const auto& [ name, operands, compute ] : std::array{
				          std::tuple{ "mul24.lo.", "%d, %a, %b", multiply24_low },
				          std::tuple{ "mul24.hi.", "%d, %a, %b", multiply24_high },
				          std::tuple{
				              "mad24.lo.", "%d, %a, %b, %c", multiply_add24_low },
				          std::tuple{ "mad24.hi.", "%d, %a, %b, %c",
				              multiply_add24_high } } )
				{
					append( name + t.name, t, operands, boundaries24,
					    lane_reference( compute ) );
				}
			}
			append( "mad24.hi.sat.s32", s32, "%d, %a, %b, %c", boundaries24,
			    lane_reference( multiply_add24_high_saturate ) );

			constexpr std::array<std::uint64_t, 12> carryless_values{ 0, 1, 2,
			    0x00000000ffffffffull, 0x0123456789abcdefull, 0x5555555555555555ull,
			    0x7fffffffffffffffull, 0x8000000000000000ull, 0x8000000000000001ull,
			    0xaaaaaaaaaaaaaaaaull, 0xfedcba9876543210ull, 0xffffffffffffffffull };
			const auto u64 = make_scalar( 'u', 64 );
			for ( const bool high : { false, true } )
			{
				append( high ? "clmad.hi.u64" : "clmad.lo.u64", u64,
				    "%d, %a, %b, %c",
				    boundary_inputs( carryless_values, carryless_values ),
				    lane_reference( high ? carryless_multiply_add_high
				                         : carryless_multiply_add_low ) );
			}

			constexpr std::array<std::uint64_t, 10> packed{ 0, 1, 0x7f7f7f7f,
			    0x80808080, 0xffffffff, 0x01ff807f, 0x7f80ff01, 0x80017fff, 0x12345678,
			    0xaaaaaaaa };
			const auto packed_boundaries = boundary_inputs( packed, packed );
			for ( const auto& spelling :
			    { dot_spelling{ "dp4a", 4, 8, 0 }, dot_spelling{ "dp2a.lo", 2, 16, 0 },
			        dot_spelling{ "dp2a.hi", 2, 16, 2 } } )
			{
				for ( const bool left_signed : { false, true } )
				{
					for ( const bool right_signed : { false, true } )
					{
						const auto left
						    = make_scalar( left_signed ? 's' : 'u', 32 );
						const auto right
						    = make_scalar( right_signed ? 's' : 'u', 32 );
						append( std::string( spelling.name ) + "."
						        + left.name + "." + right.name,
						    left, "%d, %a, %b, %c", packed_boundaries,
						    lane_reference(
						        [ spelling, left_signed, right_signed ](
						            const form&, const input& values,
						            std::size_t )
						        {
							        return dot_product( spelling,
							            left_signed, right_signed,
							            values );
						        } ) );
					}
				}
			}

			constexpr std::array carry_spellings{
			    carry_spelling{ "add.cc", carry_kind::add, false, true },
			    carry_spelling{ "addc", carry_kind::add, true, false },
			    carry_spelling{ "addc.cc", carry_kind::add, true, true },
			    carry_spelling{ "sub.cc", carry_kind::subtract, false, true },
			    carry_spelling{ "subc", carry_kind::subtract, true, false },
			    carry_spelling{ "subc.cc", carry_kind::subtract, true, true },
			    carry_spelling{ "mad.lo.cc", carry_kind::multiply_low, false, true },
			    carry_spelling{ "madc.lo", carry_kind::multiply_low, true, false },
			    carry_spelling{ "madc.lo.cc", carry_kind::multiply_low, true, true },
			    carry_spelling{ "mad.hi.cc", carry_kind::multiply_high, false, true },
			    carry_spelling{ "madc.hi", carry_kind::multiply_high, true, false },
			    carry_spelling{ "madc.hi.cc", carry_kind::multiply_high, true, true } };
			for ( const auto& spelling : carry_spellings )
			{
				const bool accumulates = spelling.kind == carry_kind::multiply_low
				    || spelling.kind == carry_kind::multiply_high;
				for ( const char kind : { 'u', 's' } )
				{
					for ( const unsigned bits : { 32u, 64u } )
					{
						const auto t = make_scalar( kind, bits );
						for ( const bool observe_carry : { false, true } )
						{
							if ( observe_carry && !spelling.carry_out )
							{
								continue;
							}
							auto& item = append(
							    std::string( spelling.name ) + "."
							        + t.name,
							    t,
							    accumulates ? "%d, %a, %b, %c"
							                : "%d, %a, %b",
							    carry_boundaries( bits ),
							    [ spelling, observe_carry ](
							        const form& probe,
							        std::span<const input>
							            launch_inputs,
							        std::size_t thread,
							        unsigned guard_mode )
							        -> std::uint64_t
							    {
								    const auto& values
								        = launch_inputs[ thread ];
								    const bool seed
								        = carry_seed( thread );
								    if ( !is_active(
								             values, guard_mode ) )
								    {
									    return observe_carry
									        ? ( seed ? 1 : 0 )
									        : output_sentinel
									            & mask( probe
									                    .destination_bits );
								    }
								    const auto outcome
								        = carry_chain( probe,
								            values, spelling.kind,
								            spelling.carry_in
								                ? seed
								                : spelling.kind
								                    == carry_kind::
								                        subtract );
								    return observe_carry
								        ? ( outcome.carry ? 1 : 0 )
								        : outcome.value
								            & mask( probe
								                    .destination_bits );
							    } );
							item.declarations
							    = "\t.reg .b32 %seed, %flag;\n";
							item.body
							    = [ observe_carry ]( const form& probe,
							          std::ostream& out )
							{
								write_carry_body(
								    probe, out, observe_carry );
							};
						}
					}
				}
			}
		}
	}

	std::vector<form> arithmetic_forms()
	{
		std::vector<form> result;
		const auto append = [ & ]( std::string spelling, const scalar& value_type,
		                        std::string_view operands, lane_function compute,
		                        unsigned result_bits = 0 )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), value_type, operands, result_bits ) );
			item.boundaries = standard_boundaries( item.type.bits );
			item.reference = lane_reference( compute );
		};
		for ( const char kind : { 'u', 's' } )
		{
			for ( const unsigned bits : { 16u, 32u, 64u } )
			{
				const auto t = make_scalar( kind, bits );
				for ( const auto& [ name, compute ] :
				    std::array{ std::pair{ "add", add },
				        std::pair{ "sub", subtract }, std::pair{ "min", minimum },
				        std::pair{ "max", maximum } } )
				{
					append( std::string( name ) + "." + t.name, t, "%d, %a, %b",
					    compute );
				}
				for ( const auto& operation :
				    std::array{ product{ "mul.lo", multiply_low, false, false },
				        product{ "mul.hi", multiply_high, false, false },
				        product{ "mad.lo", multiply_add_low, true, false },
				        product{ "mad.hi", multiply_add_high, true, false },
				        product{ "mul.wide", multiply_wide, false, true },
				        product{ "mad.wide", multiply_add_wide, true, true } } )
				{
					if ( operation.wide && bits == 64 )
					{
						continue;
					}
					append( std::string( operation.name ) + "." + t.name, t,
					    operation.accumulates ? "%d, %a, %b, %c" : "%d, %a, %b",
					    operation.compute, operation.wide ? bits * 2 : bits );
				}
				if ( kind == 's' )
				{
					append( "neg." + t.name, t, "%d, %a", negate );
					append( "abs." + t.name, t, "%d, %a", absolute );
				}
			}
		}
		append_extended_forms( result );
		return result;
	}
}
