#include "families.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// Exact IEEE 754 reference of PTX ISA 9.7.3. Where the ISA leaves NaN results open,
		// it follows sm_80+ hardware: binary32 yields 0x7fffffff, binary64 quiets the first
		// NaN operand in the instruction's priority order or yields 0xfff8000000000000.
		struct binary_format
		{
			unsigned bits{};
			int precision{};
			int minimum_exponent{};
			std::uint64_t sign{};
			std::uint64_t infinity{};
			std::uint64_t quiet{};
			std::uint64_t invalid{};
			std::uint64_t one{};
		};

		constexpr binary_format binary32{
		    32, 24, -126, 0x80000000u, 0x7f800000u, 0x00400000u, 0x7fffffffu, 0x3f800000u };
		constexpr binary_format binary64{ 64, 53, -1022, 0x8000000000000000ull,
		    0x7ff0000000000000ull, 0x0008000000000000ull, 0xfff8000000000000ull,
		    0x3ff0000000000000ull };

		enum class rounding : std::uint8_t
		{
			nearest_even,
			toward_zero,
			toward_negative,
			toward_positive,
		};

		struct wide
		{
			std::array<std::uint64_t, 4> words{};
		};

		constexpr unsigned wide_bits = 256;

		wide make_wide( std::uint64_t value )
		{
			wide result;
			result.words[ 0 ] = value;
			return result;
		}

		unsigned width_of( const wide& value )
		{
			for ( std::size_t index = value.words.size(); index-- > 0; )
			{
				if ( value.words[ index ] != 0 )
				{
					return static_cast<unsigned>(
					    64 * index + std::bit_width( value.words[ index ] ) );
				}
			}
			return 0;
		}

		bool bit_of( const wide& value, unsigned index )
		{
			return index < wide_bits
			    && ( ( value.words[ index / 64 ] >> ( index % 64 ) ) & 1 ) != 0;
		}

		bool any_below( const wide& value, unsigned count )
		{
			for ( unsigned index = 0; index < std::min( count, wide_bits ); ++index )
			{
				if ( bit_of( value, index ) )
				{
					return true;
				}
			}
			return false;
		}

		wide shift_left( const wide& value, unsigned amount )
		{
			wide result;
			for ( unsigned index = 0; index + amount < wide_bits; ++index )
			{
				if ( bit_of( value, index ) )
				{
					const auto target = index + amount;
					result.words[ target / 64 ] |= std::uint64_t{ 1 }
					    << ( target % 64 );
				}
			}
			return result;
		}

		wide shift_right( const wide& value, unsigned amount )
		{
			wide result;
			for ( unsigned index = amount; index < wide_bits; ++index )
			{
				if ( bit_of( value, index ) )
				{
					const auto target = index - amount;
					result.words[ target / 64 ] |= std::uint64_t{ 1 }
					    << ( target % 64 );
				}
			}
			return result;
		}

		int compare( const wide& left, const wide& right )
		{
			for ( std::size_t index = left.words.size(); index-- > 0; )
			{
				if ( left.words[ index ] != right.words[ index ] )
				{
					return left.words[ index ] < right.words[ index ] ? -1 : 1;
				}
			}
			return 0;
		}

		wide add( const wide& left, const wide& right )
		{
			wide result;
			std::uint64_t carry = 0;
			for ( std::size_t index = 0; index < result.words.size(); ++index )
			{
				const auto partial = left.words[ index ] + right.words[ index ];
				const auto sum = partial + carry;
				carry = ( partial < left.words[ index ] || sum < partial ) ? 1 : 0;
				result.words[ index ] = sum;
			}
			return result;
		}

		wide subtract( const wide& left, const wide& right )
		{
			wide result;
			std::uint64_t borrow = 0;
			for ( std::size_t index = 0; index < result.words.size(); ++index )
			{
				const auto partial = left.words[ index ] - right.words[ index ];
				const auto difference = partial - borrow;
				borrow = ( left.words[ index ] < right.words[ index ]
				             || partial < borrow )
				    ? 1
				    : 0;
				result.words[ index ] = difference;
			}
			return result;
		}

		wide multiply( std::uint64_t left, std::uint64_t right )
		{
			wide result;
			for ( unsigned index = 0; index < 64; ++index )
			{
				if ( ( right >> index & 1 ) != 0 )
				{
					result
					    = add( result, shift_left( make_wide( left ), index ) );
				}
			}
			return result;
		}

		wide divide( const wide& numerator, const wide& denominator, bool& inexact )
		{
			wide quotient;
			wide remainder;
			for ( unsigned index = width_of( numerator ); index-- > 0; )
			{
				remainder = shift_left( remainder, 1 );
				remainder.words[ 0 ] |= bit_of( numerator, index ) ? 1 : 0;
				if ( compare( remainder, denominator ) >= 0 )
				{
					remainder = subtract( remainder, denominator );
					quotient.words[ index / 64 ] |= std::uint64_t{ 1 }
					    << ( index % 64 );
				}
			}
			inexact = width_of( remainder ) != 0;
			return quotient;
		}

		wide square_root( const wide& value, bool& inexact )
		{
			wide root;
			wide remainder;
			for ( unsigned index = ( width_of( value ) + 1 ) & ~1u; index > 0;
			    index -= 2 )
			{
				remainder = shift_left( remainder, 2 );
				remainder.words[ 0 ] |= ( bit_of( value, index - 1 ) ? 2u : 0u )
				    | ( bit_of( value, index - 2 ) ? 1u : 0u );
				auto trial = shift_left( root, 2 );
				trial.words[ 0 ] |= 1;
				root = shift_left( root, 1 );
				if ( compare( remainder, trial ) >= 0 )
				{
					remainder = subtract( remainder, trial );
					root.words[ 0 ] |= 1;
				}
			}
			inexact = width_of( remainder ) != 0;
			return root;
		}

		std::uint64_t exponent_field( const binary_format& format, std::uint64_t value )
		{
			return value & format.infinity;
		}

		std::uint64_t magnitude_of( const binary_format& format, std::uint64_t value )
		{
			return value & ~format.sign & mask( format.bits );
		}

		bool is_nan( const binary_format& format, std::uint64_t value )
		{
			return magnitude_of( format, value ) > format.infinity;
		}

		bool is_infinite( const binary_format& format, std::uint64_t value )
		{
			return magnitude_of( format, value ) == format.infinity;
		}

		bool is_zero( const binary_format& format, std::uint64_t value )
		{
			return magnitude_of( format, value ) == 0;
		}

		bool is_negative( const binary_format& format, std::uint64_t value )
		{
			return ( value & format.sign ) != 0;
		}

		std::uint64_t flush( const binary_format& format, std::uint64_t value )
		{
			return exponent_field( format, value ) == 0 ? value & format.sign : value;
		}

		std::uint64_t nan_result(
		    const binary_format& format, std::initializer_list<std::uint64_t> priority )
		{
			if ( format.bits == 32 )
			{
				return format.invalid;
			}
			for ( const auto value : priority )
			{
				if ( is_nan( format, value ) )
				{
					return value | format.quiet;
				}
			}
			return format.invalid;
		}

		std::uint64_t signed_zero( const binary_format& format, bool negative )
		{
			return negative ? format.sign : 0;
		}

		std::uint64_t signed_infinity( const binary_format& format, bool negative )
		{
			return signed_zero( format, negative ) | format.infinity;
		}

		struct finite
		{
			bool negative{};
			wide magnitude;
			int exponent{};
		};

		finite unpack( const binary_format& format, std::uint64_t value )
		{
			const auto fraction_bits = format.precision - 1;
			const auto field
			    = static_cast<int>( exponent_field( format, value ) >> fraction_bits );
			const auto fraction
			    = value & ( ( std::uint64_t{ 1 } << fraction_bits ) - 1 );
			const auto lowest = format.minimum_exponent - fraction_bits;
			if ( field == 0 )
			{
				return {
				    is_negative( format, value ), make_wide( fraction ), lowest };
			}
			return { is_negative( format, value ),
			    make_wide( fraction | ( std::uint64_t{ 1 } << fraction_bits ) ),
			    lowest + field - 1 };
		}

		std::uint64_t round_at( const wide& magnitude, int exponent, bool sticky, int lsb,
		    bool negative, rounding mode )
		{
			const int shift = lsb - exponent;
			if ( shift <= 0 )
			{
				return shift_left( magnitude, static_cast<unsigned>( -shift ) )
				    .words[ 0 ];
			}
			const auto amount = static_cast<unsigned>( shift );
			const auto kept = shift_right( magnitude, amount ).words[ 0 ];
			const bool guard = bit_of( magnitude, amount - 1 );
			const bool rest = sticky || any_below( magnitude, amount - 1 );
			bool increment = false;
			switch ( mode )
			{
			case rounding::nearest_even:
				increment = guard && ( rest || ( kept & 1 ) != 0 );
				break;
			case rounding::toward_zero:
				break;
			case rounding::toward_negative:
				increment = negative && ( guard || rest );
				break;
			case rounding::toward_positive:
				increment = !negative && ( guard || rest );
				break;
			}
			return kept + ( increment ? 1 : 0 );
		}

		// Rounds a nonzero magnitude * 2^exponent (plus less than one unit when sticky). With
		// flush, a result whose exponent-unbounded rounding is below the smallest normal
		// becomes a signed zero (sm_20+ .ftz, verified on hardware).
		std::uint64_t round( const binary_format& format, bool negative,
		    const wide& magnitude, int exponent, bool sticky, rounding mode,
		    bool flush_result )
		{
			const auto sign = signed_zero( format, negative );
			const int top = exponent + static_cast<int>( width_of( magnitude ) ) - 1;
			const bool to_infinity = mode == rounding::nearest_even
			    || ( mode == rounding::toward_positive && !negative )
			    || ( mode == rounding::toward_negative && negative );
			const auto overflow
			    = sign | ( to_infinity ? format.infinity : format.infinity - 1 );
			if ( top > 1 - format.minimum_exponent )
			{
				return overflow;
			}
			if ( flush_result )
			{
				const auto kept = round_at( magnitude, exponent, sticky,
				    top - ( format.precision - 1 ), negative, mode );
				const bool carried = kept >> format.precision != 0;
				if ( top + ( carried ? 1 : 0 ) < format.minimum_exponent )
				{
					return sign;
				}
			}
			const int lowest = format.minimum_exponent - ( format.precision - 1 );
			const int lsb = std::max( top - ( format.precision - 1 ), lowest );
			const auto kept
			    = round_at( magnitude, exponent, sticky, lsb, negative, mode );
			const auto bits = ( static_cast<std::uint64_t>( lsb - lowest )
			                      << ( format.precision - 1 ) )
			    + kept;
			return bits >= format.infinity ? overflow : sign | bits;
		}

		std::uint64_t exact_sum( const binary_format& format, finite left, finite right,
		    rounding mode, bool flush_result )
		{
			if ( left.exponent < right.exponent )
			{
				std::swap( left, right );
			}
			const auto distance = left.exponent - right.exponent;
			wide larger;
			wide smaller;
			int exponent = right.exponent;
			bool sticky = false;
			if ( distance > 128 )
			{
				larger = shift_left( left.magnitude, 3 );
				smaller = make_wide( 0 );
				exponent = left.exponent - 3;
				sticky = true;
			}
			else
			{
				larger = shift_left(
				    left.magnitude, static_cast<unsigned>( distance ) );
				smaller = right.magnitude;
			}
			if ( left.negative == right.negative )
			{
				return round( format, left.negative, add( larger, smaller ),
				    exponent, sticky, mode, flush_result );
			}
			if ( sticky )
			{
				return round( format, left.negative,
				    subtract( larger, make_wide( 1 ) ), exponent, true, mode,
				    flush_result );
			}
			const auto order = compare( larger, smaller );
			if ( order == 0 )
			{
				return signed_zero( format, mode == rounding::toward_negative );
			}
			return order > 0
			    ? round( format, left.negative, subtract( larger, smaller ), exponent,
			          false, mode, flush_result )
			    : round( format, right.negative, subtract( smaller, larger ), exponent,
			          false, mode, flush_result );
		}

		std::uint64_t add_values( const binary_format& format, std::uint64_t a,
		    std::uint64_t b, rounding mode, bool flush_subnormals )
		{
			if ( flush_subnormals )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			if ( is_nan( format, a ) || is_nan( format, b ) )
			{
				return nan_result( format, { b, a } );
			}
			if ( is_infinite( format, a ) && is_infinite( format, b ) )
			{
				return is_negative( format, a ) == is_negative( format, b )
				    ? a
				    : format.invalid;
			}
			if ( is_infinite( format, a ) || is_zero( format, b ) )
			{
				if ( is_zero( format, a ) && is_zero( format, b ) )
				{
					return is_negative( format, a ) == is_negative( format, b )
					    ? a
					    : signed_zero(
					          format, mode == rounding::toward_negative );
				}
				return a;
			}
			if ( is_infinite( format, b ) || is_zero( format, a ) )
			{
				return b;
			}
			return exact_sum( format, unpack( format, a ), unpack( format, b ), mode,
			    flush_subnormals );
		}

		std::uint64_t subtract_values( const binary_format& format, std::uint64_t a,
		    std::uint64_t b, rounding mode, bool flush_subnormals )
		{
			return add_values( format, a, is_nan( format, b ) ? b : b ^ format.sign,
			    mode, flush_subnormals );
		}

		std::uint64_t multiply_values( const binary_format& format, std::uint64_t a,
		    std::uint64_t b, rounding mode, bool flush_subnormals )
		{
			if ( flush_subnormals )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			if ( is_nan( format, a ) || is_nan( format, b ) )
			{
				return nan_result( format, { b, a } );
			}
			const bool negative = is_negative( format, a ) != is_negative( format, b );
			if ( ( is_infinite( format, a ) && is_zero( format, b ) )
			    || ( is_zero( format, a ) && is_infinite( format, b ) ) )
			{
				return format.invalid;
			}
			if ( is_infinite( format, a ) || is_infinite( format, b ) )
			{
				return signed_infinity( format, negative );
			}
			if ( is_zero( format, a ) || is_zero( format, b ) )
			{
				return signed_zero( format, negative );
			}
			const auto left = unpack( format, a );
			const auto right = unpack( format, b );
			return round( format, negative,
			    multiply( left.magnitude.words[ 0 ], right.magnitude.words[ 0 ] ),
			    left.exponent + right.exponent, false, mode, flush_subnormals );
		}

		std::uint64_t fused_values( const binary_format& format, std::uint64_t a,
		    std::uint64_t b, std::uint64_t c, rounding mode, bool flush_subnormals )
		{
			if ( flush_subnormals )
			{
				a = flush( format, a );
				b = flush( format, b );
				c = flush( format, c );
			}
			if ( is_nan( format, a ) || is_nan( format, b ) || is_nan( format, c ) )
			{
				return nan_result( format, { b, c, a } );
			}
			const bool negative = is_negative( format, a ) != is_negative( format, b );
			if ( ( is_infinite( format, a ) && is_zero( format, b ) )
			    || ( is_zero( format, a ) && is_infinite( format, b ) ) )
			{
				return format.invalid;
			}
			if ( is_infinite( format, a ) || is_infinite( format, b ) )
			{
				return is_infinite( format, c )
				        && is_negative( format, c ) != negative
				    ? format.invalid
				    : signed_infinity( format, negative );
			}
			if ( is_infinite( format, c ) )
			{
				return c;
			}
			if ( is_zero( format, a ) || is_zero( format, b ) )
			{
				if ( !is_zero( format, c ) )
				{
					return c;
				}
				return is_negative( format, c ) == negative
				    ? c
				    : signed_zero( format, mode == rounding::toward_negative );
			}
			const auto left = unpack( format, a );
			const auto right = unpack( format, b );
			const finite product{ negative,
			    multiply( left.magnitude.words[ 0 ], right.magnitude.words[ 0 ] ),
			    left.exponent + right.exponent };
			if ( is_zero( format, c ) )
			{
				return round( format, negative, product.magnitude, product.exponent,
				    false, mode, flush_subnormals );
			}
			return exact_sum(
			    format, product, unpack( format, c ), mode, flush_subnormals );
		}

		std::uint64_t divide_values( const binary_format& format, std::uint64_t a,
		    std::uint64_t b, rounding mode, bool flush_subnormals )
		{
			if ( flush_subnormals )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			if ( is_nan( format, a ) || is_nan( format, b ) )
			{
				return nan_result( format, { a, b } );
			}
			const bool negative = is_negative( format, a ) != is_negative( format, b );
			if ( ( is_infinite( format, a ) && is_infinite( format, b ) )
			    || ( is_zero( format, a ) && is_zero( format, b ) ) )
			{
				return format.invalid;
			}
			if ( is_infinite( format, a ) || is_zero( format, b ) )
			{
				return signed_infinity( format, negative );
			}
			if ( is_infinite( format, b ) || is_zero( format, a ) )
			{
				return signed_zero( format, negative );
			}
			const auto left = unpack( format, a );
			const auto right = unpack( format, b );
			const auto scale = static_cast<unsigned>( 2 * format.precision + 3 );
			bool inexact = false;
			const auto quotient = divide(
			    shift_left( left.magnitude, scale ), right.magnitude, inexact );
			return round( format, negative, quotient,
			    left.exponent - right.exponent - static_cast<int>( scale ), inexact,
			    mode, flush_subnormals );
		}

		std::uint64_t square_root_value( const binary_format& format, std::uint64_t a,
		    rounding mode, bool flush_subnormals )
		{
			if ( flush_subnormals )
			{
				a = flush( format, a );
			}
			if ( is_nan( format, a ) )
			{
				return nan_result( format, { a } );
			}
			if ( is_zero( format, a ) )
			{
				return a;
			}
			if ( is_negative( format, a ) )
			{
				return format.invalid;
			}
			if ( is_infinite( format, a ) )
			{
				return a;
			}
			const auto value = unpack( format, a );
			auto scale = static_cast<unsigned>( 2 * format.precision + 4 );
			if ( ( value.exponent - static_cast<int>( scale ) ) % 2 != 0 )
			{
				++scale;
			}
			bool inexact = false;
			const auto root
			    = square_root( shift_left( value.magnitude, scale ), inexact );
			return round( format, false, root,
			    ( value.exponent - static_cast<int>( scale ) ) / 2, inexact, mode,
			    flush_subnormals );
		}

		std::uint64_t ordering_key( const binary_format& format, std::uint64_t value )
		{
			return is_negative( format, value ) ? ~value & mask( format.bits )
			                                    : value | format.sign;
		}

		std::uint64_t extremum( const binary_format& format, std::uint64_t a,
		    std::uint64_t b, bool maximum, bool propagate_nan, bool flush_subnormals )
		{
			if ( flush_subnormals )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			const bool a_nan = is_nan( format, a );
			const bool b_nan = is_nan( format, b );
			if ( a_nan || b_nan )
			{
				if ( propagate_nan || ( a_nan && b_nan ) )
				{
					return nan_result( format, { b, a } );
				}
				return a_nan ? b : a;
			}
			const bool a_less = ordering_key( format, a ) < ordering_key( format, b );
			return a_less != maximum ? a : b;
		}

		std::uint64_t negate_value(
		    const binary_format& format, std::uint64_t a, bool flush_subnormals )
		{
			if ( is_nan( format, a ) )
			{
				return nan_result( format, { a } );
			}
			return ( flush_subnormals ? flush( format, a ) : a ) ^ format.sign;
		}

		std::uint64_t absolute_value(
		    const binary_format& format, std::uint64_t a, bool flush_subnormals )
		{
			if ( is_nan( format, a ) )
			{
				return nan_result( format, { a } );
			}
			return ( flush_subnormals ? flush( format, a ) : a ) & ~format.sign;
		}

		std::uint64_t saturate( std::uint64_t value )
		{
			if ( is_nan( binary32, value ) || is_negative( binary32, value ) )
			{
				return 0;
			}
			return std::min<std::uint64_t>( value, binary32.one );
		}

		enum class float_base : std::uint8_t
		{
			add,
			sub,
			mul,
			fma,
			mad,
			div,
			rcp,
			sqrt,
			rsqrt,
			sin,
			cos,
			lg2,
			ex2,
			tanh,
			min,
			max,
			neg,
			abs,
			copysign,
			testp,
		};

		enum class mode : std::uint8_t
		{
			implicit,
			nearest_even,
			toward_zero,
			toward_negative,
			toward_positive,
			approximate,
			full_range,
		};

		constexpr std::array<std::string_view, 20> base_names{ "add", "sub", "mul", "fma",
		    "mad", "div", "rcp", "sqrt", "rsqrt", "sin", "cos", "lg2", "ex2", "tanh", "min",
		    "max", "neg", "abs", "copysign", "testp" };
		constexpr std::array<std::string_view, 7> mode_names{
		    "", ".rn", ".rz", ".rm", ".rp", ".approx", ".full" };
		constexpr std::array<std::string_view, 6> property_names{
		    "finite", "infinite", "number", "notanumber", "normal", "subnormal" };

		struct spelling
		{
			float_base base{};
			mode rounding_mode{};
			bool flush_subnormals{};
			bool saturate{};
			bool propagate_nan{};
			unsigned property{};
			unsigned bits{};
			bool cycles{};
			bool xor_sign{};
			bool absolute{};
			bool three{};
			bool pair{};
		};

		rounding rounding_of( mode value )
		{
			switch ( value )
			{
			case mode::toward_zero:
				return rounding::toward_zero;
			case mode::toward_negative:
				return rounding::toward_negative;
			case mode::toward_positive:
				return rounding::toward_positive;
			default:
				return rounding::nearest_even;
			}
		}

		// PTX ISA 9.7.3.13-22 corner-case tables; other inputs have no exact specification.
		// With .ftz, subnormal operands read as signed zero, and the probes add operands
		// whose result is far enough below 2^-126 to flush.
		std::uint64_t approximate_value( const binary_format& format, float_base base,
		    std::uint64_t a, bool flush_subnormals )
		{
			if ( is_nan( format, a ) )
			{
				return nan_result( format, { a } );
			}
			if ( flush_subnormals )
			{
				a = flush( format, a );
			}
			const bool negative = is_negative( format, a );
			const bool infinite = is_infinite( format, a );
			const bool zero = is_zero( format, a );
			switch ( base )
			{
			case float_base::rcp:
				// Zero and the probed subnormals overflow; infinities and the probed .ftz
				// magnitudes from 2^127 give a zero or flushed result.
				return magnitude_of( format, a ) >= 0x7f000000u
				    ? signed_zero( format, negative )
				    : signed_infinity( format, negative );
			case float_base::rsqrt:
				if ( zero )
				{
					return signed_infinity( format, negative );
				}
				return negative ? format.invalid : 0;
			case float_base::sin:
				return infinite ? format.invalid : a;
			case float_base::cos:
				return infinite ? format.invalid : format.one;
			case float_base::lg2:
				if ( zero )
				{
					return signed_infinity( format, true );
				}
				return negative ? format.invalid : a;
			case float_base::ex2:
				if ( zero )
				{
					return format.one;
				}
				return negative ? 0 : a;
			case float_base::tanh:
				return infinite ? signed_zero( format, negative ) | format.one : a;
			default:
				return format.invalid;
			}
		}

		// d = a * (1/b) (PTX ISA 9.7.3.8): without .full, divisors above 2^126 give signed zero
		// (NaN for an infinite a); zero, infinite, and NaN operands follow the product of a
		// with the reciprocal. Finite nonzero quotients have no exact specification.
		std::uint64_t approximate_divide(
		    std::uint64_t a, std::uint64_t b, bool full_range, bool flush_subnormals )
		{
			const auto& format = binary32;
			if ( flush_subnormals )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			if ( is_nan( format, a ) || is_nan( format, b ) )
			{
				return format.invalid;
			}
			const bool negative = is_negative( format, a ) != is_negative( format, b );
			const bool huge = !full_range && magnitude_of( format, b ) > 0x7e800000u;
			if ( is_infinite( format, a ) )
			{
				return huge || is_infinite( format, b )
				    ? format.invalid
				    : signed_infinity( format, negative );
			}
			if ( is_zero( format, b ) )
			{
				return is_zero( format, a ) ? format.invalid
				                            : signed_infinity( format, negative );
			}
			return signed_zero( format, negative );
		}

		// PTX ISA 9.7.3.11-12: the extremum of the magnitudes takes the XOR of the operand
		// signs unless it is NaN.
		std::uint64_t xor_sign_extremum( std::uint64_t a, std::uint64_t b, bool maximum,
		    bool propagate_nan, bool flush_subnormals )
		{
			const auto& format = binary32;
			if ( flush_subnormals )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			const auto value = extremum( format, a & ~format.sign, b & ~format.sign,
			    maximum, propagate_nan, false );
			return is_nan( format, value ) ? value
			                               : value | ( ( a ^ b ) & format.sign );
		}

		bool test_property(
		    const binary_format& format, unsigned property, std::uint64_t a )
		{
			const bool nan = is_nan( format, a );
			const bool infinite = is_infinite( format, a );
			const bool subnormal
			    = exponent_field( format, a ) == 0 && !is_zero( format, a );
			switch ( property )
			{
			case 0:
				return !nan && !infinite;
			case 1:
				return infinite;
			case 2:
				return !nan;
			case 3:
				return nan;
			case 4:
				return !nan && !infinite && !subnormal;
			default:
				return subnormal;
			}
		}

		// PTX ISA 9.7.3.11-12: `.abs` applies to every input, then the third input combines
		// with the extremum of the first two.
		std::uint64_t three_input_extremum(
		    const spelling& item, std::uint64_t a, std::uint64_t b, std::uint64_t c )
		{
			const auto& format = binary32;
			std::array<std::uint64_t, 3> values{
			    a & mask( 32 ), b & mask( 32 ), c & mask( 32 ) };
			if ( item.absolute )
			{
				for ( auto& value : values )
				{
					value = absolute_value(
					    format, value, item.flush_subnormals );
				}
			}
			const bool maximum = item.base == float_base::max;
			const auto first = extremum( format, values[ 0 ], values[ 1 ], maximum,
			    item.propagate_nan, item.flush_subnormals );
			return extremum( format, first, values[ 2 ], maximum, item.propagate_nan,
			    item.flush_subnormals );
		}

		std::uint64_t evaluate(
		    const spelling& item, std::uint64_t a, std::uint64_t b, std::uint64_t c );

		std::uint64_t evaluate_pair(
		    const spelling& item, std::uint64_t a, std::uint64_t b, std::uint64_t c )
		{
			auto lane = item;
			lane.pair = false;
			return evaluate( lane, a, b, c )
			    | ( evaluate( lane, a >> 32, b >> 32, c >> 32 ) << 32 );
		}

		std::uint64_t evaluate(
		    const spelling& item, std::uint64_t a, std::uint64_t b, std::uint64_t c )
		{
			if ( item.pair )
			{
				return evaluate_pair( item, a, b, c );
			}
			if ( item.three )
			{
				return three_input_extremum( item, a, b, c );
			}
			const auto& format = item.bits == 64 ? binary64 : binary32;
			a &= mask( item.bits );
			b &= mask( item.bits );
			c &= mask( item.bits );
			const auto mode_value = rounding_of( item.rounding_mode );
			const bool flush_subnormals = item.flush_subnormals;
			std::uint64_t value = 0;
			switch ( item.base )
			{
			case float_base::add:
				value = add_values( format, a, b, mode_value, flush_subnormals );
				break;
			case float_base::sub:
				value
				    = subtract_values( format, a, b, mode_value, flush_subnormals );
				break;
			case float_base::mul:
				value
				    = multiply_values( format, a, b, mode_value, flush_subnormals );
				break;
			case float_base::fma:
			case float_base::mad:
				value
				    = fused_values( format, a, b, c, mode_value, flush_subnormals );
				break;
			case float_base::div:
				value = item.rounding_mode == mode::approximate
				        || item.rounding_mode == mode::full_range
				    ? approximate_divide( a, b,
				          item.rounding_mode == mode::full_range, flush_subnormals )
				    : divide_values( format, a, b, mode_value, flush_subnormals );
				break;
			case float_base::rcp:
				value = item.rounding_mode == mode::approximate
				    ? approximate_value( format, item.base, a, flush_subnormals )
				    : divide_values(
				          format, format.one, a, mode_value, flush_subnormals );
				break;
			case float_base::sqrt:
				value
				    = square_root_value( format, a, mode_value, flush_subnormals );
				break;
			case float_base::min:
			case float_base::max:
				value = item.xor_sign
				    ? xor_sign_extremum( a, b, item.base == float_base::max,
				          item.propagate_nan, flush_subnormals )
				    : extremum( format, a, b, item.base == float_base::max,
				          item.propagate_nan, flush_subnormals );
				break;
			case float_base::neg:
				value = negate_value( format, a, flush_subnormals );
				break;
			case float_base::abs:
				value = absolute_value( format, a, flush_subnormals );
				break;
			case float_base::copysign:
				value = ( b & ~format.sign ) | ( a & format.sign );
				break;
			case float_base::testp:
				value = test_property( format, item.property, a ) ? 1 : 0;
				break;
			default:
				value = approximate_value( format, item.base, a, flush_subnormals );
				break;
			}
			return item.saturate ? saturate( value ) : value;
		}

		std::vector<spelling> spellings()
		{
			std::vector<spelling> result;
			const auto push
			    = [ & ]( float_base base, mode rounding_mode, bool flush,
			          bool saturate_result, bool propagate_nan, unsigned bits )
			{
				result.push_back( { base, rounding_mode, flush, saturate_result,
				    propagate_nan, 0, bits } );
			};
			constexpr std::array roundings{ mode::nearest_even, mode::toward_zero,
			    mode::toward_negative, mode::toward_positive };
			constexpr std::array optional_roundings{ mode::implicit, mode::nearest_even,
			    mode::toward_zero, mode::toward_negative, mode::toward_positive };
			for ( const auto base :
			    { float_base::add, float_base::sub, float_base::mul } )
			{
				for ( const auto rounding_mode : optional_roundings )
				{
					for ( const bool flush : { false, true } )
					{
						for ( const bool saturate_result : { false, true } )
						{
							push( base, rounding_mode, flush,
							    saturate_result, false, 32 );
						}
					}
				}
				for ( const auto rounding_mode : optional_roundings )
				{
					push( base, rounding_mode, false, false, false, 64 );
				}
			}
			for ( const auto base : { float_base::fma, float_base::mad } )
			{
				for ( const auto rounding_mode : roundings )
				{
					for ( const bool flush : { false, true } )
					{
						for ( const bool saturate_result : { false, true } )
						{
							push( base, rounding_mode, flush,
							    saturate_result, false, 32 );
						}
					}
				}
				for ( const auto rounding_mode : roundings )
				{
					push( base, rounding_mode, false, false, false, 64 );
				}
			}
			for ( const auto base :
			    { float_base::div, float_base::rcp, float_base::sqrt } )
			{
				for ( const auto rounding_mode : roundings )
				{
					for ( const bool flush : { false, true } )
					{
						push(
						    base, rounding_mode, flush, false, false, 32 );
					}
				}
				if ( base == float_base::div )
				{
					for ( const auto rounding_mode :
					    { mode::approximate, mode::full_range } )
					{
						for ( const bool flush : { false, true } )
						{
							push( base, rounding_mode, flush, false,
							    false, 32 );
						}
					}
				}
				if ( base == float_base::rcp )
				{
					push( base, mode::approximate, false, false, false, 32 );
					push( base, mode::approximate, true, false, false, 32 );
				}
				for ( const auto rounding_mode : roundings )
				{
					push( base, rounding_mode, false, false, false, 64 );
				}
			}
			push( float_base::rsqrt, mode::approximate, false, false, false, 32 );
			push( float_base::rsqrt, mode::approximate, true, false, false, 32 );
			push( float_base::rsqrt, mode::approximate, false, false, false, 64 );
			for ( const auto base :
			    { float_base::sin, float_base::cos, float_base::lg2, float_base::ex2 } )
			{
				push( base, mode::approximate, false, false, false, 32 );
				push( base, mode::approximate, true, false, false, 32 );
			}
			for ( const auto base : { float_base::sin, float_base::cos } )
			{
				push( base, mode::approximate, true, false, false, 32 );
				result.back().cycles = true;
			}
			push( float_base::tanh, mode::approximate, false, false, false, 32 );
			for ( const auto base : { float_base::min, float_base::max } )
			{
				for ( const bool flush : { false, true } )
				{
					for ( const bool propagate_nan : { false, true } )
					{
						push( base, mode::implicit, flush, false,
						    propagate_nan, 32 );
					}
				}
				push( base, mode::implicit, false, false, false, 64 );
				for ( const bool flush : { false, true } )
				{
					for ( const bool propagate_nan : { false, true } )
					{
						push( base, mode::implicit, flush, false,
						    propagate_nan, 32 );
						result.back().xor_sign = true;
					}
				}
			}
			for ( const auto base : { float_base::neg, float_base::abs } )
			{
				push( base, mode::implicit, false, false, false, 32 );
				push( base, mode::implicit, true, false, false, 32 );
				push( base, mode::implicit, false, false, false, 64 );
			}
			push( float_base::copysign, mode::implicit, false, false, false, 32 );
			push( float_base::copysign, mode::implicit, false, false, false, 64 );
			for ( unsigned property = 0; property < property_names.size(); ++property )
			{
				for ( const unsigned bits : { 32u, 64u } )
				{
					push( float_base::testp, mode::implicit, false, false,
					    false, bits );
					result.back().property = property;
				}
			}
			// Three-input min/max (PTX 8.8) and .f32x2 (PTX 8.6), both sm_100.
			for ( const auto base : { float_base::min, float_base::max } )
			{
				for ( const bool flush : { false, true } )
				{
					for ( const bool propagate_nan : { false, true } )
					{
						for ( const bool absolute : { false, true } )
						{
							push( base, mode::implicit, flush, false,
							    propagate_nan, 32 );
							result.back().absolute = absolute;
							result.back().three = true;
						}
					}
				}
			}
			for ( const auto base :
			    { float_base::add, float_base::sub, float_base::mul } )
			{
				for ( const auto rounding_mode : optional_roundings )
				{
					for ( const bool flush : { false, true } )
					{
						push(
						    base, rounding_mode, flush, false, false, 32 );
						result.back().pair = true;
					}
				}
			}
			for ( const auto rounding_mode : roundings )
			{
				for ( const bool flush : { false, true } )
				{
					push( float_base::fma, rounding_mode, flush, false, false,
					    32 );
					result.back().pair = true;
				}
			}
			return result;
		}

		std::string spelling_text( const spelling& item )
		{
			std::string text( base_names[ std::to_underlying( item.base ) ] );
			text += mode_names[ std::to_underlying( item.rounding_mode ) ];
			if ( item.cycles )
			{
				text += ".2pi";
			}
			if ( item.flush_subnormals )
			{
				text += ".ftz";
			}
			if ( item.saturate )
			{
				text += ".sat";
			}
			if ( item.propagate_nan )
			{
				text += ".NaN";
			}
			if ( item.xor_sign )
			{
				text += ".xorsign.abs";
			}
			if ( item.absolute )
			{
				text += ".abs";
			}
			if ( item.base == float_base::testp )
			{
				text += '.';
				text += property_names[ item.property ];
			}
			text += item.pair ? ".f32x2" : item.bits == 64 ? ".f64" : ".f32";
			return text;
		}

		unsigned arity_of( float_base base )
		{
			switch ( base )
			{
			case float_base::fma:
			case float_base::mad:
				return 3;
			case float_base::add:
			case float_base::sub:
			case float_base::mul:
			case float_base::div:
			case float_base::min:
			case float_base::max:
			case float_base::copysign:
				return 2;
			default:
				return 1;
			}
		}

		bool is_approximate_function( const spelling& item )
		{
			return item.rounding_mode == mode::approximate
			    && item.base != float_base::div;
		}

		struct value_set
		{
			std::vector<std::uint64_t> values;
			std::vector<input> pairs;
			std::vector<input> singles;
			std::vector<input> triples;
		};

		std::vector<input> with_guards( std::span<const input> tuples )
		{
			std::vector<input> result;
			result.reserve( tuples.size() * 2 );
			for ( const auto& tuple : tuples )
			{
				result.push_back( { tuple.a, tuple.b, tuple.c, 0 } );
				result.push_back( { tuple.a, tuple.b, tuple.c, 1 } );
			}
			return result;
		}

		value_set single_inputs()
		{
			value_set set;
			set.values = { 0x00000000u, 0x80000000u, 0x00000001u, 0x807fffffu,
			    0x00800000u, 0x3f800000u, 0xbf800001u, 0x3f7fffffu, 0x7f7fffffu,
			    0xff800000u, 0x7f800000u, 0x7fc12345u, 0xff812345u };
			std::vector<input> pairs;
			for ( const auto a : set.values )
			{
				for ( const auto b : set.values )
				{
					pairs.push_back( { a, b, 0, 0 } );
				}
			}
			for ( const auto& [ a, b ] :
			    std::initializer_list<std::pair<std::uint64_t, std::uint64_t>>{
			        { 0x3f800000u, 0x33800000u }, { 0x3f800001u, 0x33800000u },
			        { 0xbf800000u, 0xb3800000u }, { 0x3f800000u, 0x33000001u },
			        { 0x3f7fffffu, 0x00800000u }, { 0x80800000u, 0x3f7fffffu },
			        { 0x00800000u, 0x3f800001u }, { 0x3f800000u, 0x40400000u },
			        { 0x40000000u, 0x40400000u }, { 0x7f7fffffu, 0x3f800001u },
			        { 0x00800000u, 0x80800001u }, { 0x3f800000u, 0xbf800000u },
			        { 0x40490fdbu, 0x402df854u }, { 0x00000003u, 0x3f000000u },
			        { 0x00400000u, 0x40000000u }, { 0x00ffffffu, 0x3f000000u },
			        { 0x3f000000u, 0x00ffffffu }, { 0x80ffffffu, 0x3f000000u },
			        { 0x3e800000u, 0x3f800000u }, { 0x3f800000u, 0x00000001u },
			        { 0x7f000000u, 0x40000000u }, { 0x00800000u, 0x3f7fffffu },
			        { 0xff7fffffu, 0x7f7fffffu } } )
			{
				pairs.push_back( { a, b, 0, 0 } );
			}
			set.pairs = with_guards( pairs );
			std::vector<input> singles;
			for ( const auto a : set.values )
			{
				singles.push_back( { a, 0, 0, 0 } );
			}
			for ( const std::uint64_t a : { 0x40000000u, 0x40400000u, 0x7e800001u,
			          0x7e800000u, 0x7f000000u, 0x3effffffu, 0x00000002u, 0x80000001u,
			          0x0000ffffu, 0xc0800000u, 0x40800000u, 0x3f800001u, 0xfe800001u,
			          0x7effffffu, 0x7f800001u, 0xffffffffu, 0x00400000u } )
			{
				singles.push_back( { a, 0, 0, 0 } );
			}
			set.singles = with_guards( singles );
			constexpr std::array<std::uint64_t, 6> factors{ 0x80000000u, 0x00000001u,
			    0x3f800001u, 0xbf7fffffu, 0x7f7fffffu, 0xff800000u };
			constexpr std::array<std::uint64_t, 5> addends{
			    0x00000000u, 0x80800000u, 0x3f800000u, 0x7f800000u, 0x7fc12345u };
			std::vector<input> triples;
			for ( const auto a : factors )
			{
				for ( const auto b : factors )
				{
					for ( const auto c : addends )
					{
						triples.push_back( { a, b, c, 0 } );
					}
				}
			}
			for ( const auto& tuple : std::initializer_list<input>{
			          { 0x00800af0u, 0xbf7fea22u, 0x01000000u, 0 },
			          { 0x3f7fffffu, 0x00800000u, 0x80000000u, 0 },
			          { 0x3f800001u, 0x3f7fffffu, 0xbf800000u, 0 },
			          { 0x7f7fffffu, 0x40000000u, 0xff7fffffu, 0 },
			          { 0x7fc12345u, 0xff812345u, 0x7fc00001u, 0 },
			          { 0xff812345u, 0x3f800000u, 0x7fc00001u, 0 },
			          { 0x00000000u, 0x7f800000u, 0x7fc12345u, 0 },
			          { 0x3f800000u, 0x3f800000u, 0xbf800000u, 0 },
			          { 0x3f800000u, 0x33800000u, 0x3f800000u, 0 },
			          { 0x00800000u, 0x3f000000u, 0x00000001u, 0 },
			          { 0x3f800000u, 0x80000000u, 0x00000000u, 0 },
			          { 0x3effffffu, 0x01000000u, 0x80000001u, 0 } } )
			{
				triples.push_back( tuple );
			}
			set.triples = with_guards( triples );
			return set;
		}

		value_set double_inputs()
		{
			value_set set;
			set.values = { 0x0000000000000000ull, 0x8000000000000000ull,
			    0x0000000000000001ull, 0x800fffffffffffffull, 0x0010000000000000ull,
			    0x3ff0000000000000ull, 0xbff0000000000001ull, 0x3fefffffffffffffull,
			    0x7fefffffffffffffull, 0xfff0000000000000ull, 0x7ff0000000000000ull,
			    0x7ff8000000012345ull, 0xfff0000000054321ull };
			std::vector<input> pairs;
			for ( const auto a : set.values )
			{
				for ( const auto b : set.values )
				{
					pairs.push_back( { a, b, 0, 0 } );
				}
			}
			for ( const auto& [ a, b ] :
			    std::initializer_list<std::pair<std::uint64_t, std::uint64_t>>{
			        { 0x3ff0000000000000ull, 0x3ca0000000000000ull },
			        { 0x3ff0000000000001ull, 0x3ca0000000000000ull },
			        { 0xbff0000000000000ull, 0xbca0000000000000ull },
			        { 0x3ff0000000000000ull, 0x4008000000000000ull },
			        { 0x4000000000000000ull, 0x4008000000000000ull },
			        { 0x7fefffffffffffffull, 0x3ff0000000000001ull },
			        { 0x0010000000000000ull, 0x8010000000000001ull },
			        { 0x3ff0000000000000ull, 0xbff0000000000000ull },
			        { 0x400921fb54442d18ull, 0x4005bf0a8b145769ull },
			        { 0x0000000000000003ull, 0x3fe0000000000000ull },
			        { 0x001fffffffffffffull, 0x3fe0000000000000ull },
			        { 0x3fefffffffffffffull, 0x0010000000000000ull },
			        { 0x7ff8000000000005ull, 0xfff8000000000009ull },
			        { 0xfff8000000000009ull, 0x7ff0000000000005ull },
			        { 0x7fe0000000000000ull, 0x4000000000000000ull },
			        { 0xffefffffffffffffull, 0x7fefffffffffffffull } } )
			{
				pairs.push_back( { a, b, 0, 0 } );
			}
			set.pairs = with_guards( pairs );
			std::vector<input> singles;
			for ( const auto a : set.values )
			{
				singles.push_back( { a, 0, 0, 0 } );
			}
			for ( const std::uint64_t a :
			    { 0x4000000000000000ull, 0x4008000000000000ull, 0x7fd0000000000001ull,
			        0x7fd0000000000000ull, 0x7fe0000000000000ull, 0x0000000000000002ull,
			        0x8000000000000001ull, 0xc010000000000000ull, 0x4010000000000000ull,
			        0x3ff0000000000001ull, 0x7ff0000000000001ull,
			        0xfff8000000000001ull } )
			{
				singles.push_back( { a, 0, 0, 0 } );
			}
			set.singles = with_guards( singles );
			constexpr std::array<std::uint64_t, 6> factors{ 0x8000000000000000ull,
			    0x0000000000000001ull, 0x3ff0000000000001ull, 0xbfefffffffffffffull,
			    0x7fefffffffffffffull, 0xfff0000000000000ull };
			constexpr std::array<std::uint64_t, 5> addends{ 0x0000000000000000ull,
			    0x8010000000000000ull, 0x3ff0000000000000ull, 0x7ff0000000000000ull,
			    0x7ff8000000012345ull };
			std::vector<input> triples;
			for ( const auto a : factors )
			{
				for ( const auto b : factors )
				{
					for ( const auto c : addends )
					{
						triples.push_back( { a, b, c, 0 } );
					}
				}
			}
			for ( const auto& tuple : std::initializer_list<input>{
			          { 0x7ff800000000000aull, 0x3ff0000000000000ull,
			              0x7ff800000000000cull, 0 },
			          { 0x7ff800000000000aull, 0x7ff000000000000bull,
			              0x7ff800000000000cull, 0 },
			          { 0x3ff0000000000000ull, 0xfff800000000000bull,
			              0x7ff000000000000cull, 0 },
			          { 0x7ff000000000000aull, 0x3ff0000000000000ull,
			              0x3ff0000000000000ull, 0 },
			          { 0x3ff0000000000001ull, 0x3fefffffffffffffull,
			              0xbff0000000000000ull, 0 },
			          { 0x7fefffffffffffffull, 0x4000000000000000ull,
			              0xffefffffffffffffull, 0 },
			          { 0x0000000000000000ull, 0x7ff0000000000000ull,
			              0x7ff8000000012345ull, 0 },
			          { 0x3ff0000000000000ull, 0x3ca0000000000000ull,
			              0x3ff0000000000000ull, 0 },
			          { 0x0010000000000000ull, 0x3fe0000000000000ull,
			              0x0000000000000001ull, 0 },
			          { 0x3ff0000000000000ull, 0x8000000000000000ull,
			              0x0000000000000000ull, 0 },
			          { 0x7ff0000000000000ull, 0x3ff0000000000000ull,
			              0xfff0000000000000ull, 0 },
			          { 0x0000000000000001ull, 0x0000000000000001ull,
			              0x8000000000000000ull, 0 } } )
			{
				triples.push_back( tuple );
			}
			set.triples = with_guards( triples );
			return set;
		}

		std::vector<input> approximate_inputs( const spelling& item )
		{
			const bool wide_value = item.bits == 64;
			std::vector<input> singles;
			for ( const std::uint64_t a : wide_value
			        ? std::initializer_list<std::uint64_t>{ 0x0000000000000000ull,
			              0x8000000000000000ull, 0x7ff0000000000000ull,
			              0xfff0000000000000ull, 0x7ff8000000012345ull,
			              0xfff0000000054321ull, 0xbff0000000000000ull,
			              0xffefffffffffffffull }
			        : std::initializer_list<std::uint64_t>{ 0x00000000u, 0x80000000u,
			              0x7f800000u, 0xff800000u, 0x7fc12345u, 0xff812345u,
			              0xbf800000u, 0xff7fffffu } )
			{
				const bool negative_normal = a == 0xbf800000u || a == 0xff7fffffu
				    || a == 0xbff0000000000000ull || a == 0xffefffffffffffffull;
				if ( negative_normal && item.base != float_base::rsqrt
				    && item.base != float_base::lg2 )
				{
					continue;
				}
				singles.push_back( { a, 0, 0, 0 } );
			}
			std::vector<std::uint64_t> extra;
			if ( item.base == float_base::rcp )
			{
				extra.insert( extra.end(), { 0x00000001u, 0x80000001u } );
			}
			if ( item.flush_subnormals )
			{
				extra.insert( extra.end(), { 0x00000002u, 0x807fffffu } );
				if ( item.base == float_base::rcp )
				{
					extra.insert( extra.end(), { 0x7f000000u, 0xff7fffffu } );
				}
				if ( item.base == float_base::ex2 )
				{
					extra.insert( extra.end(), { 0xc2ff0000u, 0xc3480000u } );
				}
			}
			for ( const auto a : extra )
			{
				singles.push_back( { a, 0, 0, 0 } );
			}
			return with_guards( singles );
		}

		std::vector<input> approximate_divide_inputs( const spelling& item )
		{
			constexpr std::array<std::uint64_t, 5> specials{
			    0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc12345u };
			const bool full_range = item.rounding_mode == mode::full_range;
			std::vector<input> pairs;
			for ( const std::uint64_t a :
			    { 0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc12345u,
			        0xff812345u, 0x3f800000u, 0xc0400000u } )
			{
				const bool finite_nonzero = a == 0x3f800000u || a == 0xc0400000u;
				if ( full_range && finite_nonzero )
				{
					continue;
				}
				for ( const std::uint64_t b :
				    { 0x7ec00000u, 0xff7fffffu, 0x7e800001u, 0xfe800001u } )
				{
					pairs.push_back( { a, b, 0, 0 } );
				}
			}
			for ( const auto a : specials )
			{
				for ( const std::uint64_t b : { 0x3f800000u, 0xc0400000u,
				          0x00800000u, 0x7e800000u, 0x80800000u, 0x3f7fffffu } )
				{
					pairs.push_back( { a, b, 0, 0 } );
				}
			}
			for ( const std::uint64_t a :
			    { 0x3f800000u, 0xc0400000u, 0x00000000u, 0x7f800000u, 0x7fc12345u } )
			{
				for ( const auto b : specials )
				{
					pairs.push_back( { a, b, 0, 0 } );
				}
			}
			if ( item.flush_subnormals )
			{
				for ( const std::uint64_t subnormal : { 0x00000001u, 0x807fffffu } )
				{
					for ( const std::uint64_t normal :
					    { 0x3f800000u, 0xc0400000u } )
					{
						pairs.push_back( { subnormal, normal, 0, 0 } );
						pairs.push_back( { normal, subnormal, 0, 0 } );
					}
				}
			}
			return with_guards( pairs );
		}

		std::vector<input> three_inputs()
		{
			constexpr std::array<std::uint64_t, 5> values{
			    0x00000000u, 0x80000000u, 0x807fffffu, 0x3f800000u, 0xff812345u };
			std::vector<input> triples;
			for ( const auto a : values )
			{
				for ( const auto b : values )
				{
					for ( const auto c : values )
					{
						triples.push_back( { a, b, c, 0 } );
					}
				}
			}
			for ( const auto& tuple : std::initializer_list<input>{
			          { 0xff800000u, 0x7f800000u, 0x7fc12345u, 0 },
			          { 0x7fc12345u, 0xff812345u, 0x7fc00001u, 0 },
			          { 0xbf800001u, 0x3f800001u, 0x00000001u, 0 },
			          { 0x7f7fffffu, 0xff7fffffu, 0x00800000u, 0 },
			          { 0x00000001u, 0x80000001u, 0x00000000u, 0 } } )
			{
				triples.push_back( tuple );
			}
			return with_guards( triples );
		}

		// Offset the high lane to expose lane swaps.
		std::vector<input> pair_inputs( std::span<const input> lanes )
		{
			std::vector<input> result;
			result.reserve( lanes.size() );
			for ( std::size_t index = 0; index < lanes.size(); ++index )
			{
				const auto& low = lanes[ index ];
				const auto& high = lanes[ ( index + 34 ) % lanes.size() ];
				result.push_back(
				    { low.a | ( high.a << 32 ), low.b | ( high.b << 32 ),
				        low.c | ( high.c << 32 ), low.guard } );
			}
			return result;
		}

		std::string operands_of( const spelling& item )
		{
			switch ( item.three ? 3 : arity_of( item.base ) )
			{
			case 3:
				return "%d, %a, %b, %c";
			case 2:
				return "%d, %a, %b";
			default:
				return "%d, %a";
			}
		}

		void append_form( std::vector<form>& result, const spelling& item,
		    std::vector<input> boundaries, std::string_view operands )
		{
			auto& probe = result.emplace_back( make_form( spelling_text( item ),
			    item.pair ? make_scalar( 'b', 64 ) : make_scalar( 'f', item.bits ),
			    operands,
			    item.base == float_base::testp ? 1
			        : item.pair                ? 64
			                                   : item.bits ) );
			if ( item.base == float_base::testp )
			{
				// ptxas (CUDA 13.5) executes a predicated testp unconditionally, so the guard
				// applies to a copy of its result instead.
				probe.declarations = "\t.reg .pred %t;\n";
				probe.body = []( const form& test, std::ostream& out )
				{
					out << '\t' << test.spelling << " %t, %a;\n";
					write_dispatch( out, "mov.pred %d, %t;" );
					write_result( out, test );
				};
			}
			// PTX ISA 9.7.3.9-10: f32 neg/abs NaN results are unspecified, and ptxas emits
			// canonical or sign-flipped NaNs depending on predication.
			if ( item.bits == 32
			    && ( item.base == float_base::neg || item.base == float_base::abs ) )
			{
				std::erase_if( boundaries, []( const input& value )
				    { return is_nan( binary32, value.a ); } );
			}
			probe.boundaries = std::move( boundaries );
			if ( item.xor_sign )
			{
				probe.target = 86;
			}
			if ( item.three || item.pair )
			{
				probe.target = 100;
			}
			probe.reference = lane_reference(
			    [ item ]( const form&, const input& values, std::size_t )
			    { return evaluate( item, values.a, values.b, values.c ); } );
		}

		// PTX ISA 9.7.5.1-3: both narrow types widen exactly before the binary32 operation.
		std::uint64_t widen_mixed( std::uint64_t value, bool brain )
		{
			value &= 0xffff;
			if ( brain )
			{
				return value << 16;
			}
			constexpr binary_format binary16{
			    16, 11, -14, 0x8000, 0x7c00, 0x0200, 0x7fff, 0x3c00 };
			if ( is_nan( binary16, value ) )
			{
				return binary32.invalid;
			}
			if ( is_infinite( binary16, value ) )
			{
				return signed_infinity( binary32, is_negative( binary16, value ) );
			}
			if ( is_zero( binary16, value ) )
			{
				return signed_zero( binary32, is_negative( binary16, value ) );
			}
			const auto number = unpack( binary16, value );
			return round( binary32, number.negative, number.magnitude, number.exponent,
			    false, rounding::nearest_even, false );
		}

		std::vector<input> mixed_inputs( bool brain, bool fused )
		{
			const std::uint64_t one = brain ? 0x3f80 : 0x3c00;
			const std::uint64_t infinity = brain ? 0x7f80 : 0x7c00;
			const std::uint64_t normal = brain ? 0x0080 : 0x0400;
			const std::array<std::uint64_t, 14> narrow{ 0, 0x8000, 1, 0x8001,
			    normal - 1, normal, one - 1, one, one + 1, one | 0x8000, infinity - 1,
			    infinity, infinity + 1, 0xffff };
			// ±2^-24 gives halfway cases at one. Include cancellation and both
			// signs of zero, even for the product term of an FMA.
			constexpr std::array<std::uint64_t, 14> addends{ 0, 0x80000000, 1,
			    0x80000001, 0x007fffff, 0x00800000, 0x33800000, 0xb3800000, 0x3f800000,
			    0xbf800000, 0x7f7fffff, 0xff800000, 0x7f812345, 0xffc01234 };
			std::vector<input> tuples;
			for ( const auto a : narrow )
			{
				for ( const auto c : addends )
				{
					tuples.push_back( { a, one, c } );
				}
				if ( fused )
				{
					tuples.push_back( { one + 1, a, 0xbf800000 } );
					tuples.push_back( { a, a, 0x80000001 } );
					tuples.push_back( { a, 0, 0x3f000000 } );
				}
			}
			if ( fused && brain )
			{
				// Exact product overflows binary32 before cancellation with -FLT_MAX.
				tuples.push_back( { 0x7f00, 0x4000, 0xff7fffff } );
			}
			return with_guards( tuples );
		}

		void append_scalar_mixed( std::vector<form>& result, const spelling& item )
		{
			const bool fused = item.base == float_base::fma;
			for ( const bool brain : { false, true } )
			{
				auto& probe = result.emplace_back(
				    make_form( spelling_text( item ) + ( brain ? ".bf16" : ".f16" ),
				        make_scalar( 'b', 16 ),
				        fused ? "%d, %a, %b, %c" : "%d, %a, %c", 32 ) );
				probe.target = 100;
				probe.boundaries = mixed_inputs( brain, fused );
				probe.reference = lane_reference(
				    [ item, brain, fused ](
				        const form&, const input& values, std::size_t )
				    {
					    const auto a = widen_mixed( values.a, brain );
					    const auto b
					        = fused ? widen_mixed( values.b, brain ) : values.c;
					    return evaluate( item, a, b, values.c );
				    } );
			}
		}

		struct literal_form
		{
			spelling item;
			std::string_view operands;
			std::uint64_t b{};
		};
	}

	std::vector<form> float_arithmetic_forms()
	{
		const auto single = single_inputs();
		const auto wide_values = double_inputs();
		std::vector<form> result;
		for ( const auto& item : spellings() )
		{
			const auto& set = item.bits == 64 ? wide_values : single;
			std::vector<input> boundaries;
			if ( item.base == float_base::div
			    && ( item.rounding_mode == mode::approximate
			        || item.rounding_mode == mode::full_range ) )
			{
				boundaries = approximate_divide_inputs( item );
			}
			else if ( is_approximate_function( item ) )
			{
				boundaries = approximate_inputs( item );
			}
			else if ( item.three )
			{
				boundaries = three_inputs();
			}
			else
			{
				switch ( arity_of( item.base ) )
				{
				case 3:
					boundaries = set.triples;
					break;
				case 2:
					boundaries = set.pairs;
					break;
				default:
					boundaries = set.singles;
					break;
				}
				if ( item.pair )
				{
					boundaries = pair_inputs( boundaries );
				}
			}
			append_form( result, item, std::move( boundaries ), operands_of( item ) );
			if ( item.bits == 32 && !item.pair && !item.flush_subnormals
			    && ( item.base == float_base::add || item.base == float_base::sub
			        || item.base == float_base::fma ) )
			{
				append_scalar_mixed( result, item );
			}
		}
		// The decimal literal rounds from double to single precision.
		for ( const auto& literal : std::initializer_list<literal_form>{
		          { { float_base::add, mode::nearest_even, false, false, false, 0, 32 },
		              "%d, %a, 0f3FC00000", 0x3fc00000u },
		          { { float_base::mul, mode::toward_zero, false, false, false, 0, 32 },
		              "%d, %a, 0.1", 0x3dcccccdu },
		          { { float_base::max, mode::implicit, false, false, false, 0, 32 },
		              "%d, %a, 0f7FC00000", 0x7fc00000u },
		          { { float_base::div, mode::toward_positive, false, false, false, 0, 64 },
		              "%d, %a, 0d4008000000000000", 0x4008000000000000ull },
		          { { float_base::copysign, mode::implicit, false, false, false, 0, 64 },
		              "%d, 0dBFF0000000000000, %a", 0xbff0000000000000ull } } )
		{
			const auto& set = literal.item.bits == 64 ? wide_values : single;
			auto& probe = result.emplace_back( make_form( spelling_text( literal.item ),
			    make_scalar( 'f', literal.item.bits ), literal.operands ) );
			probe.boundaries = set.singles;
			probe.reference = lane_reference(
			    [ item = literal.item, value = literal.b,
			        first = literal.operands.starts_with( "%d, 0" ) ](
			        const form&, const input& values, std::size_t )
			    {
				    return first ? evaluate( item, value, values.a, 0 )
				                 : evaluate( item, values.a, value, 0 );
			    } );
		}
		return result;
	}
}
