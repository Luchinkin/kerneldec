#include "half.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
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
		enum class rounding : std::uint8_t
		{
			nearest,
			zero,
			down,
			up,
		};

		// 'u' and 's' are integers, 'f' IEEE binary16/32/64 and 'b' bfloat16.
		struct numeric
		{
			char kind{};
			unsigned bits{};
			bool operator==( const numeric& ) const = default;
		};

		constexpr numeric half_float{ 'f', 16 };
		constexpr numeric single_float{ 'f', 32 };
		constexpr numeric double_float{ 'f', 64 };
		constexpr numeric brain_float{ 'b', 16 };

		constexpr bool is_floating( numeric type )
		{
			return type.kind == 'f' || type.kind == 'b';
		}

		struct float_format
		{
			unsigned fraction{};
			unsigned exponent_bits{};
			int bias{};
		};

		constexpr float_format format_of( numeric type )
		{
			if ( type.kind == 'b' )
			{
				return { 7, 8, 127 };
			}
			if ( type.bits == 16 )
			{
				return { 10, 5, 15 };
			}
			if ( type.bits == 32 )
			{
				return { 23, 8, 127 };
			}
			return { 52, 11, 1023 };
		}

		// Finite values are significand * 2^exponent.
		struct number
		{
			bool negative{};
			bool nan{};
			bool infinite{};
			std::uint64_t significand{};
			int exponent{};
		};

		number decode_float( std::uint64_t bits, numeric type )
		{
			const auto format = format_of( type );
			const auto biased = static_cast<int>(
			    ( bits >> format.fraction ) & mask( format.exponent_bits ) );
			const auto fraction = bits & mask( format.fraction );
			number result;
			result.negative = ( ( bits >> ( type.bits - 1 ) ) & 1 ) != 0;
			if ( biased == static_cast<int>( mask( format.exponent_bits ) ) )
			{
				result.nan = fraction != 0;
				result.infinite = fraction == 0;
				return result;
			}
			const auto fraction_bits = static_cast<int>( format.fraction );
			result.significand = biased == 0
			    ? fraction
			    : fraction | ( std::uint64_t{ 1 } << format.fraction );
			result.exponent = std::max( biased, 1 ) - format.bias - fraction_bits;
			return result;
		}

		number decode_integer( std::uint64_t value, unsigned bits, bool is_signed )
		{
			const auto extended = extend( value, bits, is_signed );
			number result;
			result.negative = is_signed && ( extended >> 63 ) != 0;
			result.significand
			    = result.negative ? 0 - extended : extended & mask( bits );
			return result;
		}

		std::uint64_t round_shift(
		    std::uint64_t significand, int shift, bool negative, rounding mode )
		{
			if ( shift <= 0 )
			{
				return significand;
			}
			std::uint64_t kept = 0;
			bool half = false;
			bool sticky = significand != 0;
			if ( shift == 64 )
			{
				half = ( significand >> 63 ) != 0;
				sticky = ( significand & mask( 63 ) ) != 0;
			}
			else if ( shift < 64 )
			{
				const auto dropped = static_cast<unsigned>( shift );
				kept = significand >> dropped;
				half = ( ( significand >> ( dropped - 1 ) ) & 1 ) != 0;
				sticky = ( significand & mask( dropped - 1 ) ) != 0;
			}
			bool increment = false;
			switch ( mode )
			{
			case rounding::nearest:
				increment = half && ( sticky || ( kept & 1 ) != 0 );
				break;
			case rounding::zero:
				break;
			case rounding::down:
				increment = negative && ( half || sticky );
				break;
			case rounding::up:
				increment = !negative && ( half || sticky );
				break;
			}
			return kept + ( increment ? 1 : 0 );
		}

		std::uint64_t encode_float( const number& value, numeric type, rounding mode )
		{
			const auto format = format_of( type );
			const auto sign = std::uint64_t{ value.negative } << ( type.bits - 1 );
			const auto infinity = mask( format.exponent_bits ) << format.fraction;
			if ( value.infinite )
			{
				return sign | infinity;
			}
			if ( value.significand == 0 )
			{
				return sign;
			}
			const auto fraction_bits = static_cast<int>( format.fraction );
			const int zeros = std::countl_zero( value.significand );
			const auto significand = value.significand << zeros;
			const int exponent = value.exponent - zeros;
			int quantum = std::max( exponent + 63, 1 - format.bias ) - fraction_bits;
			auto kept
			    = round_shift( significand, quantum - exponent, value.negative, mode );
			if ( kept == std::uint64_t{ 2 } << format.fraction )
			{
				kept >>= 1;
				++quantum;
			}
			if ( kept < ( std::uint64_t{ 1 } << format.fraction ) )
			{
				return sign | kept;
			}
			const auto biased = quantum + fraction_bits + format.bias;
			if ( biased >= static_cast<int>( mask( format.exponent_bits ) ) )
			{
				const bool to_infinity = mode == rounding::nearest
				    || ( mode == rounding::down && value.negative )
				    || ( mode == rounding::up && !value.negative );
				return sign | ( to_infinity ? infinity : infinity - 1 );
			}
			return sign | ( static_cast<std::uint64_t>( biased ) << format.fraction )
			    | ( kept & mask( format.fraction ) );
		}

		// Tininess is detected after rounding to the target precision with an unbounded
		// exponent.
		bool is_tiny( const number& value, numeric type, rounding mode )
		{
			if ( value.nan || value.infinite || value.significand == 0 )
			{
				return false;
			}
			const auto format = format_of( type );
			const int zeros = std::countl_zero( value.significand );
			const auto kept = round_shift( value.significand << zeros,
			    63 - static_cast<int>( format.fraction ), value.negative, mode );
			const int top = value.exponent - zeros + 63
			    + ( kept == std::uint64_t{ 2 } << format.fraction ? 1 : 0 );
			return top < 1 - format.bias;
		}

		number round_integral( number value, rounding mode )
		{
			if ( value.nan || value.infinite || value.exponent >= 0 )
			{
				return value;
			}
			value.significand = round_shift(
			    value.significand, -value.exponent, value.negative, mode );
			value.exponent = 0;
			return value;
		}

		// ISA 9.7.10.24: float-to-integer conversions saturate; NaN becomes zero unless the
		// source is .f64 or the destination is 64 bits wide, which yields 1 << (bits - 1).
		std::uint64_t to_integer( const number& value, unsigned bits, bool is_signed,
		    unsigned source_bits, rounding mode )
		{
			if ( value.nan )
			{
				return source_bits == 64 || bits == 64
				    ? std::uint64_t{ 1 } << ( bits - 1 )
				    : 0;
			}
			const auto maximum = is_signed ? mask( bits - 1 ) : mask( bits );
			const auto lowest = is_signed ? std::uint64_t{ 1 } << ( bits - 1 ) : 0;
			bool overflow = value.infinite;
			std::uint64_t magnitude = 0;
			if ( !overflow && value.significand != 0 )
			{
				if ( value.exponent < 0 )
				{
					magnitude = round_shift( value.significand, -value.exponent,
					    value.negative, mode );
				}
				else if ( value.exponent > std::countl_zero( value.significand ) )
				{
					overflow = true;
				}
				else
				{
					magnitude = value.significand << value.exponent;
				}
			}
			if ( value.negative && ( overflow || magnitude != 0 ) )
			{
				return ( 0
				           - ( overflow || magnitude > lowest ? lowest
				                                              : magnitude ) )
				    & mask( bits );
			}
			return overflow || magnitude > maximum ? maximum : magnitude;
		}

		std::uint64_t canonical_nan( unsigned width )
		{
			return mask( width - 1 );
		}

		bool is_nan( std::uint64_t bits, numeric type )
		{
			return decode_float( bits, type ).nan;
		}

		// ISA 9.7.10.24: .ftz flushes .f32 subnormal inputs to sign-preserving zero; sm_120
		// also canonicalizes NaN inputs.
		std::uint64_t flush_input( std::uint64_t bits )
		{
			if ( ( bits & 0x7f800000u ) == 0 )
			{
				return bits & 0x80000000u;
			}
			return is_nan( bits, single_float ) ? canonical_nan( 32 ) : bits;
		}

		// ISA 9.7.10.24: .sat clamps to [0.0, 1.0] and flushes NaN to positive zero.
		std::uint64_t saturate( std::uint64_t bits, numeric type )
		{
			const auto value = decode_float( bits, type );
			if ( value.nan || value.negative )
			{
				return 0;
			}
			const auto one = std::uint64_t( format_of( type ).bias )
			    << format_of( type ).fraction;
			return std::min( bits, one );
		}

		// PTX leaves NaN payloads unspecified; sm_120 keeps the sign and leading fraction
		// bits and sets the quiet bit when the source or destination is .f64.
		std::uint64_t moved_nan( std::uint64_t bits, numeric from, numeric to )
		{
			const auto source = format_of( from );
			const auto target = format_of( to );
			const auto fraction = bits & mask( source.fraction );
			const auto moved = target.fraction >= source.fraction
			    ? fraction << ( target.fraction - source.fraction )
			    : fraction >> ( source.fraction - target.fraction );
			return ( ( ( bits >> ( from.bits - 1 ) ) & 1 ) << ( to.bits - 1 ) )
			    | ( mask( target.exponent_bits + 1 ) << ( target.fraction - 1 ) )
			    | moved;
		}

		struct conversion
		{
			numeric destination;
			numeric source;
			rounding mode{};
			bool integral{};
			bool flush{};
			bool saturate{};
			bool relu{};
			bool saturate_finite{};
		};

		// ISA 9.7.10.24: .satfinite turns infinities into the largest finite value of their
		// sign, then .relu turns negative values, -0.0 included, into +0.0; NaN results are
		// canonical.
		std::uint64_t saturate_narrow( const conversion& item, std::uint64_t result )
		{
			const auto destination = item.destination;
			const auto format = format_of( destination );
			const auto sign = std::uint64_t{ 1 } << ( destination.bits - 1 );
			const auto infinity = mask( format.exponent_bits ) << format.fraction;
			if ( is_nan( result, destination ) )
			{
				return canonical_nan( destination.bits );
			}
			if ( item.saturate_finite && ( result & ~sign ) == infinity )
			{
				result = ( result & sign ) | ( infinity - 1 );
			}
			return item.relu && ( result & sign ) != 0 ? 0 : result;
		}

		std::uint64_t convert_float( const conversion& item, std::uint64_t input )
		{
			const auto source = item.source;
			const auto destination = item.destination;
			auto bits = input & mask( source.bits );
			number value;
			if ( is_floating( source ) )
			{
				// sm_120 preserves subnormal inputs for cvt.{rm,rp}.ftz{.sat}.f16.f32.
				const bool directed_half = destination == half_float
				    && ( item.mode == rounding::down || item.mode == rounding::up );
				if ( item.flush && source == single_float && !directed_half )
				{
					bits = flush_input( bits );
				}
				value = decode_float( bits, source );
			}
			else
			{
				value = decode_integer( bits, source.bits, source.kind == 's' );
			}
			if ( !is_floating( destination ) )
			{
				return extend(
				    to_integer( value, destination.bits, destination.kind == 's',
				        source.bits, item.mode ),
				    destination.bits, destination.kind == 's' );
			}
			std::uint64_t result;
			if ( value.nan )
			{
				const bool plain = !item.integral && !item.flush;
				if ( source == destination && source.bits != 16 )
				{
					result = plain ? bits
					    : source.bits == 64
					    ? bits | ( std::uint64_t{ 1 } << 51 )
					    : canonical_nan( 32 );
				}
				else if ( source.bits == 64 || destination.bits == 64 )
				{
					result = moved_nan( bits, source, destination );
				}
				else if ( source == brain_float && destination == single_float
				    && plain )
				{
					// .bf16 is the upper half of a .f32 value; sm_120 keeps the payload.
					result = bits << 16;
				}
				else
				{
					result = canonical_nan( destination.bits );
				}
			}
			else
			{
				if ( item.integral )
				{
					value = round_integral( value, item.mode );
				}
				// ISA 9.7.10.24: .ftz flushes .f32 subnormal results to sign-preserving zero.
				result = item.flush && destination == single_float
				        && is_tiny( value, destination, item.mode )
				    ? std::uint64_t{ value.negative } << 31
				    : encode_float( value, destination, item.mode );
			}
			if ( item.relu || item.saturate_finite )
			{
				result = saturate_narrow( item, result );
			}
			return item.saturate ? saturate( result, destination ) : result;
		}

		std::uint64_t next_random( std::uint64_t& state )
		{
			state += 0x9e3779b97f4a7c15ull;
			auto value = state;
			value = ( value ^ ( value >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
			value = ( value ^ ( value >> 27 ) ) * 0x94d049bb133111ebull;
			return value ^ ( value >> 31 );
		}

		constexpr std::size_t value_limit = thread_count;

		void append_unique( std::vector<std::uint64_t>& values, std::uint64_t value )
		{
			if ( values.size() < value_limit
			    && std::ranges::find( values, value ) == values.end() )
			{
				values.push_back( value );
			}
		}

		std::vector<std::uint64_t> float_values( numeric type )
		{
			const auto format = format_of( type );
			const auto sign = std::uint64_t{ 1 } << ( type.bits - 1 );
			const auto infinity = mask( format.exponent_bits ) << format.fraction;
			const auto quiet = std::uint64_t{ 1 } << ( format.fraction - 1 );
			std::vector<std::uint64_t> values;
			const auto add = [ & ]( std::uint64_t magnitude )
			{
				append_unique( values, magnitude );
				append_unique( values, magnitude | sign );
			};
			for ( const auto magnitude :
			    { std::uint64_t{ 0 }, std::uint64_t{ 1 }, std::uint64_t{ 3 },
			        mask( format.fraction ), std::uint64_t{ 1 } << format.fraction,
			        infinity - 1, infinity, infinity | quiet, infinity | 1,
			        infinity | quiet | 0x15, infinity | ( quiet >> 1 ) } )
			{
				add( magnitude );
			}
			const auto add_value = [ & ]( double value )
			{
				add( encode_float(
				         decode_float(
				             std::bit_cast<std::uint64_t>( value ), double_float ),
				         type, rounding::nearest )
				    & ~sign );
			};
			// Halfway cases, overflow and underflow edges for every narrower format,
			// bfloat16 included.
			for ( const double value : { 0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 3.5,
			          0x1.fffffffffffffp-2, 0x1.0000000000001p-1, 0x1.000001p0,
			          0x1.000003p0, 0x1.000001000001p0, 0x1.002p0, 0x1.006p0,
			          0x1.00200001p0, 0x1.fffffep127, 0x1.ffffffp127, 0x1.fffffefffp127,
			          0x1p128, 65504.0, 65519.0, 65520.0, 65536.0, 0x1p-126,
			          0x1.fffffep-127, 0x1.ffffffp-127, 0x1.fffffe0002p-127, 0x1p-149,
			          0x1p-150, 0x1.8p-149, 0x1p-151, 0x1p-14, 0x1p-24, 0x1p-25,
			          0x1.8p-24, 0x1.8p-25, 1e30, 1e-30, 1e300, 1e-300, 0x1.01p0,
			          0x1.03p0, 0x1.010002p0, 0x1.fep127, 0x1.ffp127, 0x1.fefffep127,
			          0x1p-133, 0x1p-134, 0x1.8p-133, 0x1.fcp-127, 0x1.fep-127 } )
			{
				add_value( value );
			}
			// Integer saturation edges for every destination width.
			for ( const int power : { 7, 8, 15, 16, 24, 31, 32, 53, 63, 64 } )
			{
				const auto base = std::ldexp( 1.0, power );
				for ( const double offset : { -1.5, -1.0, -0.5, 0.0, 0.5, 1.0 } )
				{
					add_value( base + offset );
				}
				add_value( base * ( 1.0 - 0x1p-24 ) );
				add_value( base * ( 1.0 - 0x1p-53 ) );
			}
			std::uint64_t state = type.bits;
			while ( values.size() < value_limit )
			{
				const auto random = next_random( state );
				const auto top = static_cast<int>( mask( format.exponent_bits ) );
				const auto spread = static_cast<int>( random % 3 ) == 0
				    ? static_cast<int>(
				          ( random >> 8 ) % static_cast<unsigned>( top ) )
				    : format.bias - 30 + static_cast<int>( ( random >> 8 ) % 100 );
				const auto exponent = static_cast<std::uint64_t>(
				    std::clamp( spread, 0, top - 1 ) );
				auto fraction = ( random >> 20 ) & mask( format.fraction );
				if ( ( random & 4 ) != 0 )
				{
					fraction &= ~mask( static_cast<unsigned>(
					    ( random >> 3 ) % format.fraction ) );
				}
				append_unique( values,
				    ( ( ( random >> 7 ) & 1 ) * sign )
				        | ( exponent << format.fraction ) | fraction );
			}
			return values;
		}

		std::vector<std::uint64_t> integer_values( unsigned bits )
		{
			std::vector<std::uint64_t> values;
			if ( bits == 8 )
			{
				for ( std::uint64_t value = 0; value < 256; ++value )
				{
					values.push_back( value );
				}
				return values;
			}
			const auto add = [ & ]( std::uint64_t value )
			{
				append_unique( values, value & mask( bits ) );
				append_unique( values, ( 0 - value ) & mask( bits ) );
			};
			for ( unsigned power = 0; power <= bits; ++power )
			{
				for ( const std::uint64_t offset : { 0u, 1u, 2u, 3u } )
				{
					const auto base
					    = power == 64 ? 0 : std::uint64_t{ 1 } << power;
					add( base + offset );
					add( base - offset );
				}
			}
			std::uint64_t state = bits;
			while ( values.size() < value_limit )
			{
				const auto random = next_random( state );
				const auto length = 1 + static_cast<unsigned>( random % bits );
				auto value = next_random( state ) & mask( length );
				// A lone half bit in the discarded field gives an exact tie.
				if ( ( random & 0x100 ) != 0 && length > 2 )
				{
					const auto dropped = 1
					    + static_cast<unsigned>(
					        ( random >> 9 ) % ( length - 1 ) );
					value = ( value & ~mask( dropped ) )
					    | ( std::uint64_t{ 1 } << ( dropped - 1 ) );
				}
				add( value );
			}
			return values;
		}

		std::vector<input> inputs( char kind, unsigned bits )
		{
			auto values
			    = kind == 'f' ? float_values( { kind, bits } ) : integer_values( bits );
			std::vector<input> result;
			result.reserve( values.size() );
			std::uint64_t state = 0x5eed0000ull + bits;
			for ( const auto value : values )
			{
				// Relaxed operands must ignore bits above the instruction width.
				const auto chopped = bits == 64 ? 0 : next_random( state ) << bits;
				result.push_back( { value | chopped, 0, 0, result.size() % 2 } );
			}
			return result;
		}

		constexpr numeric numerics[]{ { 'u', 8 }, { 'u', 16 }, { 'u', 32 }, { 'u', 64 },
		    { 's', 8 }, { 's', 16 }, { 's', 32 }, { 's', 64 }, { 'f', 16 }, { 'f', 32 },
		    { 'f', 64 } };

		struct rounding_spelling
		{
			std::string_view name;
			rounding mode;
			bool integral;
		};

		constexpr rounding_spelling floating_roundings[]{
		    { "rn", rounding::nearest, false }, { "rz", rounding::zero, false },
		    { "rm", rounding::down, false }, { "rp", rounding::up, false } };
		constexpr rounding_spelling integral_roundings[]{
		    { "rni", rounding::nearest, true }, { "rzi", rounding::zero, true },
		    { "rmi", rounding::down, true }, { "rpi", rounding::up, true } };
		constexpr rounding_spelling no_rounding[]{ { "", rounding::nearest, false } };
		constexpr rounding_spelling optional_roundings[]{ { "", rounding::nearest, false },
		    { "rn", rounding::nearest, false }, { "rz", rounding::zero, false },
		    { "rm", rounding::down, false }, { "rp", rounding::up, false } };
		constexpr rounding_spelling narrowing_roundings[]{
		    { "rn", rounding::nearest, false }, { "rz", rounding::zero, false } };
		constexpr rounding_spelling same_size_roundings[]{ { "", rounding::nearest, false },
		    { "rni", rounding::nearest, true }, { "rzi", rounding::zero, true },
		    { "rmi", rounding::down, true }, { "rpi", rounding::up, true } };

		std::span<const rounding_spelling> roundings_for(
		    numeric destination, numeric source )
		{
			if ( source.kind != 'f'
			    || ( destination.kind == 'f' && destination.bits < source.bits ) )
			{
				return floating_roundings;
			}
			if ( destination.kind != 'f' )
			{
				return integral_roundings;
			}
			if ( destination.bits > source.bits )
			{
				return no_rounding;
			}
			return same_size_roundings;
		}

		std::string type_spelling( numeric value )
		{
			return value.kind == 'b'
			    ? "bf16"
			    : std::string( 1, value.kind ) + std::to_string( value.bits );
		}

		std::string conversion_name(
		    std::string_view modifiers, numeric destination, numeric source )
		{
			return "cvt" + std::string( modifiers ) + "." + type_spelling( destination )
			    + "." + type_spelling( source );
		}

		std::string rounding_modifier( const rounding_spelling& spelling )
		{
			return spelling.name.empty() ? "" : "." + std::string( spelling.name );
		}

		void append_float_forms( std::vector<form>& result )
		{
			std::array<std::vector<input>, std::size( numerics )> source_inputs;
			for ( std::size_t index = 0; index < std::size( numerics ); ++index )
			{
				source_inputs[ index ]
				    = inputs( numerics[ index ].kind, numerics[ index ].bits );
			}
			for ( const auto destination : numerics )
			{
				for ( std::size_t index = 0; index < std::size( numerics );
				    ++index )
				{
					const auto source = numerics[ index ];
					if ( destination.kind != 'f' && source.kind != 'f' )
					{
						continue;
					}
					const bool single
					    = ( destination.kind == 'f' && destination.bits == 32 )
					    || ( source.kind == 'f' && source.bits == 32 );
					for ( const auto& spelling :
					    roundings_for( destination, source ) )
					{
						for ( const bool flush : { false, true } )
						{
							if ( flush && !single )
							{
								continue;
							}
							for ( const bool clamp : { false, true } )
							{
								std::string name = "cvt";
								if ( !spelling.name.empty() )
								{
									name += "."
									    + std::string(
									        spelling.name );
								}
								name += flush ? ".ftz" : "";
								name += clamp ? ".sat" : "";
								name += "."
								    + type_spelling( destination )
								    + "." + type_spelling( source );
								// ptxas rejects some widened floating-point destinations.
								const bool wide_half
								    = destination == half_float
								    && flush && !clamp
								    && ( spelling.mode
								            == rounding::down
								        || spelling.mode
								            == rounding::up );
								auto& item = result.emplace_back(
								    make_form( std::move( name ),
								        make_scalar( source.kind,
								            source.bits ),
								        "%d, %raw_a",
								        destination.kind == 'f'
								                && !wide_half
								            ? destination.bits
								            : 64 ) );
								item.boundaries
								    = source_inputs[ index ];
								item.reference = lane_reference(
								    [ parameters
								        = conversion{ destination,
								            source, spelling.mode,
								            spelling.integral,
								            flush, clamp } ](
								        const form&,
								        const input& values,
								        std::size_t )
								    {
									    return convert_float(
									        parameters,
									        values.a );
								    } );
							}
						}
					}
				}
			}
		}

		void append_brain_sweep_forms( std::vector<form>& result )
		{
			const auto sweep
			    = [ & ]( std::string modifiers, numeric destination, numeric source,
			          conversion parameters, unsigned target )
			{
				auto& item = result.emplace_back( sweep_form(
				    conversion_name( modifiers, destination, source ), "%h, %a",
				    false, destination.bits, [ parameters ]( std::uint64_t value )
				    { return convert_float( parameters, value ); } ) );
				item.target = target;
			};
			sweep( "", single_float, brain_float, { single_float, brain_float }, 80 );
			sweep( ".ftz", single_float, brain_float,
			    { single_float, brain_float, rounding::nearest, false, true }, 90 );
			sweep( "", double_float, brain_float, { double_float, brain_float }, 90 );
			// ptxas treats f16 <-> bf16 without a rounding modifier as .rn.
			for ( const auto& spelling : optional_roundings )
			{
				const conversion half_from_brain{
				    half_float, brain_float, spelling.mode };
				sweep( rounding_modifier( spelling ), half_float, brain_float,
				    half_from_brain, 90 );
				const conversion brain_from_half{
				    brain_float, half_float, spelling.mode };
				sweep( rounding_modifier( spelling ), brain_float, half_float,
				    brain_from_half, 90 );
			}
			for ( const auto& spelling : same_size_roundings )
			{
				sweep( rounding_modifier( spelling ), brain_float, brain_float,
				    { brain_float, brain_float, spelling.mode, spelling.integral },
				    90 );
			}
			for ( const auto destination : numerics )
			{
				if ( is_floating( destination ) )
				{
					continue;
				}
				for ( const auto& spelling : integral_roundings )
				{
					sweep( rounding_modifier( spelling ), destination,
					    brain_float,
					    { destination, brain_float, spelling.mode, true }, 90 );
				}
			}
		}

		void append_narrowing_forms( std::vector<form>& result )
		{
			const auto add
			    = [ & ]( std::string modifiers, numeric destination, numeric source,
			          conversion parameters, unsigned target )
			{
				auto& item = result.emplace_back(
				    make_form( conversion_name( modifiers, destination, source ),
				        make_scalar(
				            source.kind == 'f' ? 'b' : source.kind, source.bits ),
				        source.bits == 8 ? "%d, %narrow" : "%d, %a", 16 ) );
				// bf16 conversions take exact-size registers.
				if ( source.bits == 8 )
				{
					item.declarations = "\t.reg .b8 %narrow;\n";
					item.body = []( const form& written, std::ostream& out )
					{
						out << "\tcvt.u8.u64 %narrow, %raw_a;\n";
						write_standard_body( written, out );
					};
				}
				item.boundaries = inputs( source.kind, source.bits );
				item.target = target;
				item.reference = lane_reference(
				    [ parameters ]( const form&, const input& values, std::size_t )
				    { return convert_float( parameters, values.a ); } );
			};
			for ( const auto& spelling : floating_roundings )
			{
				for ( const bool flush : { false, true } )
				{
					add(
					    rounding_modifier( spelling ) + ( flush ? ".ftz" : "" ),
					    brain_float, single_float,
					    { brain_float, single_float, spelling.mode, false,
					        flush },
					    80 );
				}
				add( rounding_modifier( spelling ), brain_float, double_float,
				    { brain_float, double_float, spelling.mode }, 90 );
				for ( const auto source : numerics )
				{
					if ( !is_floating( source ) )
					{
						add( rounding_modifier( spelling ), brain_float,
						    source, { brain_float, source, spelling.mode },
						    90 );
					}
				}
			}
			for ( const auto destination : { half_float, brain_float } )
			{
				for ( const auto& spelling : narrowing_roundings )
				{
					for ( const auto& [ relu, finite ] :
					    { std::pair{ true, false }, std::pair{ false, true },
					        std::pair{ true, true } } )
					{
						conversion parameters{
						    destination, single_float, spelling.mode };
						parameters.relu = relu;
						parameters.saturate_finite = finite;
						add( rounding_modifier( spelling )
						        + ( relu ? ".relu" : "" )
						        + ( finite ? ".satfinite" : "" ),
						    destination, single_float, parameters, 80 );
					}
				}
			}
		}

		// cvt.frnd2{.relu}{.satfinite}.{f16x2,bf16x2}.f32 d, a, b: a fills the high lane.
		void append_pair_forms( std::vector<form>& result )
		{
			const auto values = float_values( single_float );
			std::vector<input> pairs;
			for ( std::size_t index = 0; index < values.size(); ++index )
			{
				pairs.push_back( { values[ index ],
				    values[ ( index * 97 + 31 ) % values.size() ], 0, index % 2 } );
			}
			for ( const auto lane : { half_float, brain_float } )
			{
				for ( const auto& spelling : narrowing_roundings )
				{
					for ( const auto& [ relu, finite ] :
					    { std::pair{ false, false }, std::pair{ true, false },
					        std::pair{ false, true },
					        std::pair{ true, true } } )
					{
						conversion parameters{
						    lane, single_float, spelling.mode };
						parameters.relu = relu;
						parameters.saturate_finite = finite;
						auto& item = result.emplace_back( make_form( "cvt"
						        + rounding_modifier( spelling )
						        + ( relu ? ".relu" : "" )
						        + ( finite ? ".satfinite" : "" ) + "."
						        + type_spelling( lane ) + "x2.f32",
						    make_scalar( 'b', 32 ), "%d, %a, %b", 32 ) );
						item.boundaries = pairs;
						item.reference = lane_reference(
						    [ parameters ]( const form&,
						        const input& values, std::size_t )
						    {
							    return ( convert_float(
							                 parameters, values.a )
							               << 16 )
							        | convert_float(
							            parameters, values.b );
						    } );
					}
				}
			}
		}

		// Narrow formats of PTX ISA 9.7.10.24: a sign bit, exponent and fraction; 'e' (e4m3)
		// has no infinity and NaN 0x7f/0xff, 'i' (e5m2) IEEE infinities and NaNs, 'f' (fp6,
		// fp4) only finite values.
		struct narrow_spec
		{
			std::string_view name;
			unsigned exponent_bits{};
			unsigned fraction_bits{};
			int bias{};
			char kind{};
			unsigned lane_bits{};
			std::uint64_t max_code{};
			std::string_view family;
		};

		constexpr narrow_spec narrow_specs[]{
		    { "e4m3x2", 4, 3, 7, 'e', 8, 0x7e, "fp8" },
		    { "e5m2x2", 5, 2, 15, 'i', 8, 0x7b, "fp8" },
		    { "e2m3x2", 2, 3, 1, 'f', 8, 0x1f, "fp6" },
		    { "e3m2x2", 3, 2, 3, 'f', 8, 0x1f, "fp6" },
		    { "e2m1x2", 2, 1, 1, 'f', 4, 0x7, "fp4" },
		};

		// .rn.satfinite: round to nearest even and clamp to the largest finite magnitude
		// (infinities included); NaN becomes 0x7f for fp8 and the positive largest value for
		// fp6/fp4 (measured on sm_120, where the ISA leaves the fp8 NaN encoding open). .relu
		// then turns negative results, -0 included, into +0.
		std::uint64_t encode_narrow(
		    const narrow_spec& spec, const number& value, bool relu )
		{
			if ( value.nan )
			{
				return spec.kind == 'f' ? spec.max_code : 0x7f;
			}
			const auto width = spec.exponent_bits + spec.fraction_bits;
			std::uint64_t code = spec.max_code;
			if ( !value.infinite && value.significand == 0 )
			{
				code = 0;
			}
			else if ( !value.infinite )
			{
				const int fraction = static_cast<int>( spec.fraction_bits );
				const int top
				    = value.exponent + 63 - std::countl_zero( value.significand );
				const int max_top = static_cast<int>( mask( spec.exponent_bits ) )
				    - spec.bias - ( spec.kind == 'i' ? 1 : 0 );
				if ( top <= max_top )
				{
					int quantum = std::max( top, 1 - spec.bias ) - fraction;
					auto kept = quantum <= value.exponent
					    ? value.significand << ( value.exponent - quantum )
					    : round_shift( value.significand,
					          quantum - value.exponent, value.negative,
					          rounding::nearest );
					if ( kept == std::uint64_t{ 2 } << spec.fraction_bits )
					{
						kept >>= 1;
						++quantum;
					}
					code = kept < ( std::uint64_t{ 1 } << spec.fraction_bits )
					    ? kept
					    : ( static_cast<std::uint64_t>(
					            quantum + fraction + spec.bias )
					          << spec.fraction_bits )
					        | ( kept & mask( spec.fraction_bits ) );
					code = std::min( code, spec.max_code );
				}
			}
			if ( value.negative && relu )
			{
				return 0;
			}
			return ( std::uint64_t{ value.negative } << width ) | code;
		}

		// Bits 6-7 of an fp6 byte are ignored (sm_120); the ISA requires them to be zero.
		number decode_narrow( const narrow_spec& spec, std::uint64_t code )
		{
			const auto width = spec.exponent_bits + spec.fraction_bits;
			const auto magnitude = code & mask( width );
			const auto biased = magnitude >> spec.fraction_bits;
			const auto fraction = magnitude & mask( spec.fraction_bits );
			number result;
			result.negative = ( ( code >> width ) & 1 ) != 0;
			if ( spec.kind == 'e' && magnitude == 0x7f )
			{
				result.nan = true;
				return result;
			}
			if ( spec.kind == 'i' && biased == mask( spec.exponent_bits ) )
			{
				result.nan = fraction != 0;
				result.infinite = fraction == 0;
				return result;
			}
			result.significand = biased == 0
			    ? fraction
			    : fraction | ( std::uint64_t{ 1 } << spec.fraction_bits );
			result.exponent = std::max( static_cast<int>( biased ), 1 ) - spec.bias
			    - static_cast<int>( spec.fraction_bits );
			return result;
		}

		// Exact widening to binary16/bfloat16; NaN becomes 0x7fff. bf16x2 .satfinite turns
		// infinities into the largest finite value; .relu negative values into +0.
		std::uint64_t widen_narrow(
		    const number& value, numeric lane, bool finite, bool relu )
		{
			if ( value.nan )
			{
				return 0x7fff;
			}
			auto result = encode_float( value, lane, rounding::nearest );
			const auto infinity = lane == brain_float ? 0x7f80u : 0x7c00u;
			if ( finite && ( result & 0x7fff ) == infinity )
			{
				result = ( result & 0x8000 ) | ( infinity - 1 );
			}
			return relu && ( result & 0x8000 ) != 0 ? 0 : result;
		}

		// ue8m0 (2^(code - 127), 0xff NaN) rounds the magnitude, sign ignored (measured on
		// sm_120; the ISA defines no negative inputs): zero becomes 0, overflow and infinity
		// 0xff, or 0xfe with .satfinite, and values below 2^-127 become 0.
		std::uint64_t encode_exponent( const number& value, bool up, bool finite )
		{
			if ( value.nan )
			{
				return 0xff;
			}
			if ( value.infinite )
			{
				return finite ? 0xfe : 0xff;
			}
			if ( value.significand == 0 )
			{
				return 0;
			}
			const bool exact = ( value.significand & ( value.significand - 1 ) ) == 0;
			const int code = value.exponent + 63 - std::countl_zero( value.significand )
			    + 127 + ( up && !exact ? 1 : 0 );
			if ( code > 254 )
			{
				return finite ? 0xfe : 0xff;
			}
			return static_cast<std::uint64_t>( std::max( code, 0 ) );
		}

		std::uint64_t widen_exponent( std::uint64_t code )
		{
			if ( code == 0xff )
			{
				return 0x7fff;
			}
			number value;
			value.significand = 1;
			value.exponent = static_cast<int>( code ) - 127;
			return encode_float( value, brain_float, rounding::nearest );
		}

		// s2f6 is a two's complement byte with 6 fraction bits.
		number decode_fixed( std::uint64_t code )
		{
			const auto value = static_cast<std::int8_t>( code & 0xff );
			number result;
			result.negative = value < 0;
			result.significand
			    = static_cast<std::uint64_t>( value < 0 ? -value : value );
			result.exponent = -6;
			return result;
		}

		// Measured on sm_120a: value / 2^(scale - 127) rounds (to nearest even or toward zero)
		// to a multiple of 2^-6 and saturates to [-2, 127/64], infinities included; a NaN
		// operand or the NaN scale 0xff gives 0x7f, and .relu turns negative results into 0.
		std::uint64_t encode_fixed(
		    const number& value, std::uint64_t scale, rounding mode, bool relu )
		{
			if ( value.nan || scale == 0xff )
			{
				return 0x7f;
			}
			std::int64_t code = value.negative ? -128 : 127;
			if ( !value.infinite )
			{
				const int shift
				    = value.exponent + 6 + 127 - static_cast<int>( scale );
				const int width = 64 - std::countl_zero( value.significand );
				std::uint64_t magnitude = 0;
				if ( shift >= 0 )
				{
					magnitude = width + shift > 9 ? 0x100
					                              : value.significand << shift;
				}
				else
				{
					magnitude = round_shift(
					    value.significand, -shift, value.negative, mode );
				}
				const auto signed_magnitude = static_cast<std::int64_t>(
				    std::min<std::uint64_t>( magnitude, 0x100 ) );
				code = std::clamp<std::int64_t>(
				    value.negative ? -signed_magnitude : signed_magnitude, -128,
				    127 );
			}
			return static_cast<std::uint64_t>( relu && code < 0 ? 0 : code ) & 0xff;
		}

		// Measured on sm_120f/sm_120a: the exact value times 2^(scale - 127) rounds to nearest
		// even in bfloat16 (subnormals kept); the NaN scale 0xff gives 0x7fff like a NaN
		// operand. .satfinite and .relu then act as without a scale factor.
		std::uint64_t widen_scaled(
		    number value, std::uint64_t scale, bool finite, bool relu )
		{
			if ( scale == 0xff )
			{
				return 0x7fff;
			}
			value.exponent += static_cast<int>( scale ) - 127;
			return widen_narrow( value, brain_float, finite, relu );
		}

		// cvt.{rna,rn,rz}.tf32.f32 keeps 10 fraction bits in a .b32 with the low 13 bits
		// clear. Measured on sm_120: NaN becomes 0x7fffe000, except that .rna truncates it
		// (rounding magnitudes up could carry into the sign) and .rna.satfinite then lowers
		// every all-ones exponent by one unit in the last place, NaN included.
		std::uint64_t convert_tf32( std::uint64_t input, char mode, bool finite, bool relu )
		{
			const auto bits = static_cast<std::uint32_t>( input );
			const auto magnitude = bits & 0x7fffffffu;
			const auto sign = bits & 0x80000000u;
			if ( mode == 'a' )
			{
				const auto result = magnitude > 0x7f800000u
				    ? bits & 0xffffe000u
				    : ( ( magnitude + 0x1000u ) & 0xffffe000u ) | sign;
				return finite && ( result & 0x7f800000u ) == 0x7f800000u
				    ? result - 0x2000u
				    : result;
			}
			if ( magnitude > 0x7f800000u )
			{
				return 0x7fffe000u;
			}
			if ( relu && sign != 0 )
			{
				return 0;
			}
			// binary32 encodings order like their magnitudes, so rounding the encoding at bit
			// 13 rounds the value, carrying into the exponent (and up to infinity) as needed.
			std::uint64_t result
			    = round_shift( magnitude, 13, false,
			          mode == 'n' ? rounding::nearest : rounding::zero )
			    << 13;
			if ( finite && result >= 0x7f800000u )
			{
				result = 0x7f7fe000u;
			}
			return result | sign;
		}

		enum class narrow_operands : std::uint8_t
		{
			pair,
			single,
			packed,
			half_word,
			byte,
		};

		// Arguments: a, b, packed scale factors (unit scales without .scaled).
		using narrow_compute
		    = std::function<std::uint64_t( std::uint64_t, std::uint64_t, std::uint64_t )>;

		constexpr std::uint64_t unit_scales = 0x7f7f;

		struct narrow_case
		{
			std::string spelling;
			narrow_operands operands{};
			unsigned result_bits{};
			unsigned target{};
			char variant{};
			narrow_compute compute;
			bool scaled{};
		};

		constexpr std::uint64_t narrow_sweep_length = 171;
		static_assert( thread_count * narrow_sweep_length >= 0x10000 );
		constexpr std::uint64_t narrow_hash_prime = 0x100000001b3ull;

		std::uint64_t scale_pair( std::uint64_t index )
		{
			constexpr std::uint64_t codes[]{
			    127, 126, 128, 0, 1, 2, 100, 120, 133, 140, 200, 253, 254, 255 };
			constexpr auto count = std::size( codes );
			return ( codes[ index % count ] << 8 ) | codes[ ( index * 5 + 3 ) % count ];
		}

		// Vary bits 15-12 and a sticky bit at each sign and exponent to probe rounding.
		std::uint64_t sweep_single( std::uint64_t value )
		{
			return ( value << 16 ) | ( ( value & 15 ) << 12 ) | ( ( value >> 4 ) & 1 );
		}

		std::pair<std::uint64_t, std::uint64_t> sweep_operands(
		    narrow_operands operands, std::uint64_t value )
		{
			switch ( operands )
			{
			case narrow_operands::pair:
				return {
				    sweep_single( value ), sweep_single( value ) ^ 0x80001000u };
			case narrow_operands::single:
				return { sweep_single( value ), 0 };
			case narrow_operands::packed:
				return { value | ( ( value ^ 0x8000 ) << 16 ), 0 };
			case narrow_operands::half_word:
				return { value, 0 };
			case narrow_operands::byte:
				return { value & 0xff, 0 };
			}
			return {};
		}

		constexpr std::string_view sweep_preparation[]{
		    "\tcvt.u32.u16 %w, %sweep;\n\tshl.b32 %x, %w, 16;\n\tand.b32 %y, %w, 15;\n"
		    "\tshl.b32 %y, %y, 12;\n\tor.b32 %x, %x, %y;\n\tshr.u32 %y, %w, 4;\n"
		    "\tand.b32 %y, %y, 1;\n\tor.b32 %x, %x, %y;\n\txor.b32 %y, %x, 0x80001000;\n",
		    "\tcvt.u32.u16 %w, %sweep;\n\tshl.b32 %x, %w, 16;\n\tand.b32 %y, %w, 15;\n"
		    "\tshl.b32 %y, %y, 12;\n\tor.b32 %x, %x, %y;\n\tshr.u32 %y, %w, 4;\n"
		    "\tand.b32 %y, %y, 1;\n\tor.b32 %x, %x, %y;\n",
		    "\tcvt.u32.u16 %w, %sweep;\n\txor.b32 %y, %w, 32768;\n\tshl.b32 %y, %y, 16;\n"
		    "\tor.b32 %x, %w, %y;\n",
		    "",
		    "\tcvt.u8.u16 %n8, %sweep;\n",
		};

		constexpr std::string_view sweep_sources[]{ "%x, %y", "%x", "%x", "%sweep", "%n8" };

		form narrow_sweep_form( const narrow_case& item )
		{
			const auto index = std::to_underlying( item.operands );
			auto result
			    = make_form( std::string( item.spelling ), make_scalar( 'b', 32 ),
			        "%h, " + std::string( sweep_sources[ index ] )
			            + ( item.scaled ? ", %scale" : "" ),
			        64 );
			result.target = item.target;
			result.target_variant = item.variant;
			result.declarations
			    = "\t.reg .b32 %count, %w, %x, %y;\n\t.reg .b16 %sweep;\n"
			      "\t.reg .b8 %n8;\n\t.reg .b"
			    + std::to_string( item.result_bits ) + " %h;\n"
			    + ( item.scaled ? "\t.reg .b16 %scale;\n" : "" );
			result.body
			    = [ preparation = sweep_preparation[ index ], bits = item.result_bits,
			          scaled = item.scaled ]( const form& written, std::ostream& out )
			{
				out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra "
				       "positive;\n"
				    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra "
				       "negative;\n"
				    << "\tbra sweep;\npositive:\n\t@!%guard bra done;\n\tbra "
				       "sweep;\n"
				    << "negative:\n\t@%guard bra done;\nsweep:\n\tcvt.u16.u64 "
				       "%sweep, "
				       "%raw_a;\n"
				    << ( scaled ? "\tcvt.u16.u64 %scale, %raw_b;\n" : "" )
				    << "\tmov.u64 %d, 0;\n\tmov.u32 %count, 0;\nnext:\n"
				    << preparation << '\t' << written.instruction << '\n'
				    << "\tcvt.u64.u" << bits << " %value, %h;\n"
				    << "\tmul.lo.u64 %d, %d, " << narrow_hash_prime
				    << ";\n\txor.b64 %d, %d, %value;\n"
				    << "\tadd.u16 %sweep, %sweep, 1;\n\tadd.u32 %count, %count, "
				       "1;\n"
				    << "\tsetp.lt.u32 %dispatch, %count, " << narrow_sweep_length
				    << ";\n\t@%dispatch bra next;\n";
				write_result( out, written );
			};
			for ( std::uint64_t thread = 0; thread < thread_count; ++thread )
			{
				result.boundaries.push_back( { thread * narrow_sweep_length,
				    item.scaled ? scale_pair( thread ) : 0, 0, thread % 2 } );
			}
			result.reference = lane_reference(
			    [ operands = item.operands, bits = item.result_bits,
			        compute = item.compute, scaled = item.scaled ](
			        const form&, const input& values, std::size_t )
			    {
				    const auto scale = scaled ? values.b & 0xffff : unit_scales;
				    std::uint64_t hash = 0;
				    for ( std::uint64_t step = 0; step < narrow_sweep_length;
				        ++step )
				    {
					    const auto [ a, b ] = sweep_operands(
					        operands, ( values.a + step ) & 0xffff );
					    hash = ( hash * narrow_hash_prime )
					        ^ ( compute( a, b, scale ) & mask( bits ) );
				    }
				    return hash;
			    } );
			return result;
		}

		// Byte results and sources share %n8 because PTX has no 8-bit mov.
		form narrow_boundary_form( const narrow_case& item )
		{
			const bool narrow_source = item.operands == narrow_operands::half_word
			    || item.operands == narrow_operands::byte;
			const bool byte_result = item.result_bits == 8;
			std::string operands = byte_result ? "%n8r, " : "%d, ";
			operands += item.operands == narrow_operands::pair ? "%a, %b"
			    : item.operands == narrow_operands::byte       ? "%n8"
			                                                   : "%a";
			operands += item.scaled ? ", %scale" : "";
			auto result = make_form( std::string( item.spelling ),
			    make_scalar( 'b', narrow_source ? 16 : 32 ), operands,
			    byte_result ? 16 : item.result_bits );
			result.target = item.target;
			result.target_variant = item.variant;
			result.declarations = std::string( "\t.reg .b8 %n8, %n8r;\n" )
			    + ( item.scaled ? "\t.reg .b16 %scale;\n" : "" );
			result.body
			    = [ byte_source = item.operands == narrow_operands::byte, byte_result,
			          scaled = item.scaled ]( const form& written, std::ostream& out )
			{
				if ( scaled )
				{
					out << "\tcvt.u16.u64 %scale, %raw_c;\n";
				}
				if ( byte_source )
				{
					out << "\tcvt.u8.u16 %n8, %a;\n";
				}
				if ( byte_result )
				{
					out << "\tcvt.u8.u16 %n8r, %d;\n";
				}
				write_dispatch( out, written.instruction );
				out << "done:\n";
				if ( byte_result )
				{
					out << "\tcvt.u16.u8 %d, %n8r;\n";
				}
				write_value( out, written );
				out << "\tst.global.u64 [%out], %value;\n";
			};
			std::vector<std::uint64_t> values;
			switch ( item.operands )
			{
			case narrow_operands::pair:
			case narrow_operands::single:
				values = { 0x7f7fefffu, 0x7f7ff000u, 0x7f7fffffu, 0x7f800001u,
				    0x7f801fffu, 0x7f802000u, 0xff800fffu, 0xffffffffu, 0x3f801000u,
				    0x3f803000u, 0x3f800fffu, 0xbf801001u, 0x00001000u,
				    0x80003000u };
				for ( const auto value : float_values( single_float ) )
				{
					append_unique( values, value );
				}
				break;
			case narrow_operands::packed:
			{
				const auto lanes = float_values( item.spelling.ends_with( "bf16x2" )
				        ? brain_float
				        : half_float );
				for ( std::size_t index = 0; index < lanes.size(); ++index )
				{
					values.push_back( lanes[ index ]
					    | ( lanes[ ( index * 97 + 31 ) % lanes.size() ]
					        << 16 ) );
				}
				break;
			}
			case narrow_operands::half_word:
			case narrow_operands::byte:
				for ( std::uint64_t index = 0; index < thread_count; ++index )
				{
					values.push_back(
					    ( index * 0x9e37 + ( index >> 3 ) ) & 0xffff );
				}
				break;
			}
			for ( std::size_t index = 0; index < values.size(); ++index )
			{
				result.boundaries.push_back( { values[ index ],
				    values[ ( index * 97 + 31 ) % values.size() ],
				    item.scaled ? scale_pair( index ) : 0, index % 2 } );
			}
			const auto source_bits = item.operands == narrow_operands::byte ? 8u
			    : narrow_source                                             ? 16u
			                                                                : 32u;
			result.reference
			    = [ source_bits, byte_result, compute = item.compute,
			          scaled = item.scaled ]( const form& written,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				const auto bits = byte_result ? 8u : written.destination_bits;
				if ( !is_active( values, guard_mode ) )
				{
					return output_sentinel & mask( bits );
				}
				return compute( values.a & mask( source_bits ),
				           values.b & mask( 32 ),
				           scaled ? values.c & 0xffff : unit_scales )
				    & mask( bits );
			};
			return result;
		}

		// PTX ISA 9.7.10.24: tf32, fp8 (sm_89), fp6/fp4/ue8m0 (sm_100a/sm_120a, PTX 8.6) and
		// their bf16x2 forms (sm_100f/sm_120f family, PTX 9.1/9.2) conversions.
		void append_narrow_formats( std::vector<form>& result )
		{
			std::vector<narrow_case> cases;
			const auto single_lane = []( std::uint64_t bits )
			{ return decode_float( bits & 0xffffffffu, single_float ); };
			for ( const auto& [ name, mode, target ] : { std::tuple{ "rna", 'a', 80u },
			          std::tuple{ "rn", 'n', 90u }, std::tuple{ "rz", 'z', 90u } } )
			{
				for ( const bool finite : { false, true } )
				{
					for ( const bool relu : { false, true } )
					{
						if ( relu && mode == 'a' )
						{
							continue;
						}
						cases.push_back( { "cvt." + std::string( name )
						        + ( finite ? ".satfinite" : "" )
						        + ( relu ? ".relu" : "" ) + ".tf32.f32",
						    narrow_operands::single, 32,
						    finite && mode != 'a' ? 100u : target, 0,
						    [ mode, finite, relu ]( std::uint64_t a,
						        std::uint64_t, std::uint64_t )
						    {
							    return convert_tf32(
							        a, mode, finite, relu );
						    } } );
					}
				}
			}
			for ( const auto& spec : narrow_specs )
			{
				const bool fp8 = spec.family == "fp8";
				const auto lane_bits = spec.lane_bits;
				const unsigned bits = lane_bits == 4 ? 8 : 16;
				for ( const bool relu : { false, true } )
				{
					const auto prefix = std::string( "cvt.rn.satfinite" )
					    + ( relu ? ".relu." : "." ) + std::string( spec.name )
					    + ".";
					cases.push_back( { prefix + "f32", narrow_operands::pair,
					    bits, fp8 ? 89u : 120u, fp8 ? '\0' : 'a',
					    [ &spec, relu, lane_bits, single_lane ](
					        std::uint64_t a, std::uint64_t b, std::uint64_t )
					    {
						    return ( encode_narrow(
						                 spec, single_lane( a ), relu )
						               << lane_bits )
						        | encode_narrow(
						            spec, single_lane( b ), relu );
					    } } );
					for ( const auto lane : { half_float, brain_float } )
					{
						const bool brain = lane == brain_float;
						cases.push_back( { prefix
						        + ( brain ? "bf16x2" : "f16x2" ),
						    narrow_operands::packed, bits,
						    fp8 && !brain ? 89u : 120u,
						    fp8 && !brain ? '\0' : 'f',
						    [ &spec, relu, lane_bits, lane ](
						        std::uint64_t a, std::uint64_t,
						        std::uint64_t )
						    {
							    return ( encode_narrow( spec,
							                 decode_float(
							                     ( a >> 16 ) & 0xffff,
							                     lane ),
							                 relu )
							               << lane_bits )
							        | encode_narrow( spec,
							            decode_float(
							                a & 0xffff, lane ),
							            relu );
						    } } );
					}
				}
				const auto operands = lane_bits == 4 ? narrow_operands::byte
				                                     : narrow_operands::half_word;
				for ( const auto lane : { half_float, brain_float } )
				{
					const bool brain = lane == brain_float;
					for ( const bool finite : { false, true } )
					{
						for ( const bool relu : { false, true } )
						{
							if ( finite && !brain )
							{
								continue;
							}
							cases.push_back( { std::string( "cvt.rn" )
							        + ( finite ? ".satfinite" : "" )
							        + ( relu ? ".relu" : "" )
							        + ( brain ? ".bf16x2." : ".f16x2." )
							        + std::string( spec.name ),
							    operands, 32,
							    fp8 && !brain ? 89u : 120u,
							    fp8 && !brain ? '\0'
							        : brain   ? 'f'
							                  : 'a',
							    [ &spec, lane, finite, relu,
							        lane_bits ]( std::uint64_t a,
							        std::uint64_t, std::uint64_t )
							    {
								    const auto widen =
								        [ & ]( std::uint64_t code )
								    {
									    return widen_narrow(
									        decode_narrow( spec,
									            code
									                & mask(
									                    lane_bits ) ),
									        lane, finite,
									        relu );
								    };
								    return ( widen( a >> lane_bits )
								               << 16 )
								        | widen( a );
							    } } );
						}
					}
				}
			}
			for ( const bool up : { false, true } )
			{
				for ( const bool finite : { false, true } )
				{
					const auto prefix = std::string( up ? "cvt.rp" : "cvt.rz" )
					    + ( finite ? ".satfinite" : "" ) + ".ue8m0x2.";
					cases.push_back(
					    { prefix + "f32", narrow_operands::pair, 16, 120, 'a',
					        [ up, finite, single_lane ]( std::uint64_t a,
					            std::uint64_t b, std::uint64_t )
					        {
						        return ( encode_exponent(
						                     single_lane( a ), up, finite )
						                   << 8 )
						            | encode_exponent(
						                single_lane( b ), up, finite );
					        } } );
					cases.push_back( { prefix + "bf16x2",
					    narrow_operands::packed, 16, 120, 'a',
					    [ up, finite ](
					        std::uint64_t a, std::uint64_t, std::uint64_t )
					    {
						    return ( encode_exponent(
						                 decode_float( ( a >> 16 ) & 0xffff,
						                     brain_float ),
						                 up, finite )
						               << 8 )
						        | encode_exponent(
						            decode_float( a & 0xffff, brain_float ),
						            up, finite );
					    } } );
				}
			}
			cases.push_back( { "cvt.rn.bf16x2.ue8m0x2", narrow_operands::half_word, 32,
			    120, 'a', []( std::uint64_t a, std::uint64_t, std::uint64_t )
			    {
				    return ( widen_exponent( ( a >> 8 ) & 0xff ) << 16 )
				        | widen_exponent( a & 0xff );
			    } } );
			// s2f6x2 (sm_120a, PTX 9.1) and .scaled::n2::ue8m0 bf16x2 results (sm_120f, PTX
			// 9.2), measured on sm_120a/sm_120f.
			for ( const bool relu : { false, true } )
			{
				for ( const bool scaled : { false, true } )
				{
					const auto scale = scaled ? ".scaled::n2::ue8m0" : "";
					const auto prefix = std::string( "cvt.rn.satfinite" )
					    + ( relu ? ".relu" : "" ) + scale + ".s2f6x2.";
					cases.push_back(
					    { prefix + "f32", narrow_operands::pair, 16, 120, 'a',
					        [ relu, single_lane ]( std::uint64_t a,
					            std::uint64_t b, std::uint64_t factors )
					        {
						        return ( encode_fixed( single_lane( a ),
						                     factors >> 8,
						                     rounding::nearest, relu )
						                   << 8 )
						            | encode_fixed( single_lane( b ),
						                factors & 0xff, rounding::nearest,
						                relu );
					        },
					        scaled } );
					cases.push_back( { prefix + "bf16x2",
					    narrow_operands::packed, 16, 120, 'a',
					    [ relu ]( std::uint64_t a, std::uint64_t,
					        std::uint64_t factors )
					    {
						    return ( encode_fixed(
						                 decode_float( ( a >> 16 ) & 0xffff,
						                     brain_float ),
						                 factors >> 8, rounding::nearest,
						                 relu )
						               << 8 )
						        | encode_fixed(
						            decode_float( a & 0xffff, brain_float ),
						            factors & 0xff, rounding::nearest,
						            relu );
					    },
					    scaled } );
					for ( const bool finite : { false, true } )
					{
						const auto modifiers = std::string( "cvt.rn" )
						    + ( finite ? ".satfinite" : "" )
						    + ( relu ? ".relu" : "" ) + scale;
						cases.push_back( { modifiers + ".bf16x2.s2f6x2",
						    narrow_operands::half_word, 32, 120, 'a',
						    [ finite, relu ]( std::uint64_t a,
						        std::uint64_t, std::uint64_t factors )
						    {
							    return ( widen_scaled(
							                 decode_fixed( a >> 8 ),
							                 factors >> 8, finite,
							                 relu )
							               << 16 )
							        | widen_scaled( decode_fixed( a ),
							            factors & 0xff, finite, relu );
						    },
						    scaled } );
						// The scale-free fp8/fp6/fp4 unpacks are covered above.
						for ( const auto& spec : scaled
						        ? std::span<const narrow_spec>(
						              narrow_specs )
						        : std::span<const narrow_spec>() )
						{
							const auto lane_bits = spec.lane_bits;
							cases.push_back( { modifiers + ".bf16x2."
							        + std::string( spec.name ),
							    lane_bits == 4
							        ? narrow_operands::byte
							        : narrow_operands::half_word,
							    32, 120, 'f',
							    [ &spec, finite, relu, lane_bits ](
							        std::uint64_t a, std::uint64_t,
							        std::uint64_t factors )
							    {
								    const auto widen
								        = [ & ]( std::uint64_t code,
								              std::uint64_t factor )
								    {
									    return widen_scaled(
									        decode_narrow( spec,
									            code
									                & mask(
									                    lane_bits ) ),
									        factor, finite,
									        relu );
								    };
								    return ( widen( a >> lane_bits,
								                 factors >> 8 )
								               << 16 )
								        | widen(
								            a, factors & 0xff );
							    },
							    true } );
						}
					}
				}
			}
			for ( const auto& item : cases )
			{
				result.push_back( narrow_sweep_form( item ) );
				result.push_back( narrow_boundary_form( item ) );
				// Alternate suffix order from the ISA 9.7.10.24 example.
				if ( item.spelling
				    == "cvt.rn.satfinite.relu.scaled::n2::ue8m0.bf16x2.e5m2x2" )
				{
					auto alternate = item;
					alternate.spelling = "cvt.bf16x2.e5m2x2.rn.relu.scaled::n2:"
					                     ":ue8m0.satfinite";
					result.push_back( narrow_boundary_form( alternate ) );
				}
			}
		}

		// Compile-only operands: %a and %b have source_bits each, %n8 and %n8r
		// are byte input and output, %n8s and %s16 hold scale factors.
		form doc_form( std::string spelling, unsigned source_bits,
		    std::string_view operands, unsigned result_bits, unsigned target, char variant )
		{
			const bool byte_result = result_bits == 8;
			auto item
			    = make_form( std::move( spelling ), make_scalar( 'b', source_bits ),
			        ( byte_result ? "%n8r, " : "%d, " ) + std::string( operands ),
			        byte_result ? 16 : result_bits );
			item.target = target;
			item.target_variant = variant;
			item.doc_derived = true;
			item.declarations = "\t.reg .b8 %n8, %n8r, %n8s;\n\t.reg .b16 %s16;\n";
			item.body = [ byte_result ]( const form& written, std::ostream& out )
			{
				out << "\tcvt.u8.u64 %n8, %raw_a;\n\tcvt.u8.u64 %n8s, %raw_c;\n"
				       "\tcvt.u16.u64 %s16, %raw_c;\n";
				if ( byte_result )
				{
					out << "\tcvt.u8.u16 %n8r, %d;\n";
				}
				write_dispatch( out, written.instruction );
				out << "done:\n";
				if ( byte_result )
				{
					out << "\tcvt.u16.u8 %d, %n8r;\n";
				}
				write_value( out, written );
				out << "\tst.global.u64 [%out], %value;\n";
			};
			return item;
		}

		std::string modified( std::string_view rounding, bool finite, bool relu,
		    bool positive_zero, std::string_view scale )
		{
			return "cvt." + std::string( rounding ) + ( finite ? ".satfinite" : "" )
			    + ( relu ? ".relu" : "" ) + ( positive_zero ? ".pzo" : "" )
			    + ( scale.empty() ? ""
			                      : ".scaled::" + std::string( scale ) + "::ue8m0" );
		}

		// PTX ISA 9.7.10.24 spellings the RTX 5070 cannot run: .rs and x4 results (sm_100a,
		// PTX 8.7); .pzo, .rz on fp8/fp6/fp4 results, .scaled::n1::ue8m0 and ue5m3x2 (sm_107f,
		// PTX 9.4); .rz.s2f6x2 (sm_107a, the only target ptxas accepts it for).
		void append_doc_derived_forms( std::vector<form>& result )
		{
			for ( const bool relu : { false, true } )
			{
				for ( const bool finite : { false, true } )
				{
					for ( const std::string_view pair : { "f16x2", "bf16x2" } )
					{
						result.push_back( doc_form(
						    modified( "rs", finite, relu, false, {} ) + "."
						        + std::string( pair ) + ".f32",
						    32, "%a, %b, %b", 32, 100, 'a' ) );
					}
				}
				for ( const std::string_view quad :
				    { "e4m3x4", "e5m2x4", "e2m3x4", "e3m2x4", "e2m1x4" } )
				{
					result.push_back(
					    doc_form( modified( "rs", true, relu, false, {} ) + "."
					            + std::string( quad ) + ".f32",
					        32, "{%a, %b, %a, %b}, %b",
					        quad == "e2m1x4" ? 16 : 32, 100, 'a' ) );
				}
			}
			for ( const std::string_view rounding : { "rn", "rz" } )
			{
				for ( const bool finite : { false, true } )
				{
					for ( const bool relu : { false, true } )
					{
						const auto prefix
						    = modified( rounding, finite, relu, true, {} );
						for ( const std::string_view half :
						    { "f16", "bf16", "tf32" } )
						{
							result.push_back( doc_form( prefix + "."
							        + std::string( half ) + ".f32",
							    32, "%a", half == "tf32" ? 32 : 16, 107,
							    'f' ) );
						}
						for ( const std::string_view pair :
						    { "f16x2", "bf16x2" } )
						{
							result.push_back( doc_form( prefix + "."
							        + std::string( pair ) + ".f32",
							    32, "%a, %b", 32, 107, 'f' ) );
						}
					}
				}
			}
			for ( const auto& spec : narrow_specs )
			{
				for ( const std::string_view source : { "f32", "f16x2", "bf16x2" } )
				{
					for ( const std::string_view rounding : { "rn", "rz" } )
					{
						for ( const bool relu : { false, true } )
						{
							for ( const bool positive_zero :
							    { false, true } )
							{
								for ( const bool scaled :
								    { false, true } )
								{
									if ( rounding == "rn"
									    && !positive_zero
									    && !scaled )
									{
										continue;
									}
									result.push_back( doc_form(
									    modified( rounding,
									        true, relu,
									        positive_zero,
									        scaled ? "n1" : "" )
									        + "."
									        + std::string(
									            spec.name )
									        + "."
									        + std::string(
									            source ),
									    32,
									    std::string(
									        source == "f32"
									            ? "%a, %b"
									            : "%a" )
									        + ( scaled
									                ? ", %n8s"
									                : "" ),
									    spec.lane_bits == 4
									        ? 8
									        : 16,
									    107, 'f' ) );
								}
							}
						}
					}
				}
			}
			for ( const std::string_view source : { "f32", "f16x2", "bf16x2" } )
			{
				for ( const std::string_view rounding : { "rn", "rz", "rp" } )
				{
					for ( const bool finite : { false, true } )
					{
						for ( const bool scaled : { false, true } )
						{
							if ( scaled && rounding == "rp" )
							{
								continue;
							}
							result.push_back( doc_form(
							    modified( rounding, finite, false,
							        false, scaled ? "n1" : "" )
							        + ".ue5m3x2."
							        + std::string( source ),
							    32,
							    std::string(
							        source == "f32" ? "%a, %b" : "%a" )
							        + ( scaled ? ", %n8s" : "" ),
							    16, 107, 'f' ) );
						}
					}
				}
			}
			result.push_back(
			    doc_form( "cvt.rn.f16x2.ue5m3x2", 16, "%a", 32, 107, 'f' ) );
			for ( const bool finite : { false, true } )
			{
				for ( const bool scaled : { false, true } )
				{
					result.push_back( doc_form( modified( "rn", finite, false,
					                                false, scaled ? "n2" : "" )
					        + ".bf16x2.ue5m3x2",
					    16, scaled ? "%a, %s16" : "%a", 32, 107, 'f' ) );
				}
			}
			for ( const bool relu : { false, true } )
			{
				for ( const bool scaled : { false, true } )
				{
					for ( const std::string_view source : { "f32", "bf16x2" } )
					{
						result.push_back( doc_form(
						    modified( "rz", true, relu, false,
						        scaled ? "n2" : "" )
						        + ".s2f6x2." + std::string( source ),
						    32,
						    std::string( source == "f32" ? "%a, %b" : "%a" )
						        + ( scaled ? ", %s16" : "" ),
						    16, 107, 'a' ) );
					}
				}
			}
		}
	}

	std::vector<form> convert_forms()
	{
		std::vector<form> result;
		for ( const char destination_kind : { 'u', 's' } )
		{
			for ( const unsigned destination_bits : { 8u, 16u, 32u, 64u } )
			{
				for ( const char source_kind : { 'u', 's' } )
				{
					for ( const unsigned source_bits : { 8u, 16u, 32u, 64u } )
					{
						const auto destination = make_scalar(
						    destination_kind, destination_bits );
						const auto source
						    = make_scalar( source_kind, source_bits );
						auto& item = result.emplace_back( make_form(
						    "cvt." + destination.name + "." + source.name,
						    destination, "%d, %raw_a", 64 ) );
						const auto source_values = boundary_values(
						    source_bits, destination_bits );
						item.boundaries = boundary_inputs(
						    source_values, source_values );
						// ISA 6.5.1 Table 15: source extension, destination chop, relaxed destination extension.
						item.reference = lane_reference(
						    [ source_bits,
						        source_signed = source.is_signed ](
						        const form& converted, const input& values,
						        std::size_t ) -> std::uint64_t
						    {
							    return extend(
							        extend( values.a, source_bits,
							            source_signed ),
							        converted.type.bits,
							        converted.type.is_signed );
						    } );
					}
				}
			}
		}
		append_float_forms( result );
		auto& trailing = result.emplace_back(
		    make_form( "cvt.f32.f64.rn.ftz.sat", make_scalar( 'b', 64 ), "%d, %a", 32 ) );
		trailing.boundaries = inputs( 'f', 64 );
		trailing.reference = lane_reference(
		    []( const form&, const input& values, std::size_t )
		    {
			    return convert_float( { single_float, double_float, rounding::nearest,
			                              false, true, true },
			        values.a );
		    } );
		append_brain_sweep_forms( result );
		append_narrowing_forms( result );
		append_pair_forms( result );
		append_narrow_formats( result );
		append_doc_derived_forms( result );
		return result;
	}
}
