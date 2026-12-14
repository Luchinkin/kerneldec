#include "half.hh"

#include <array>
#include <bit>
#include <cmath>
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
		constexpr std::uint64_t sweep_length = 171;
		static_assert( thread_count * sweep_length >= 0x10000 );
		constexpr std::uint64_t hash_prime = 0x100000001b3ull;

		// Precision includes the implicit bit.
		struct half_format
		{
			unsigned precision{};
			unsigned exponent_bits{};
			int minimum_exponent{};
			int maximum_exponent{};
			std::uint16_t one{};
		};

		constexpr half_format binary16{ 11, 5, -14, 15, 0x3c00 };
		constexpr half_format bfloat16{ 8, 8, -126, 127, 0x3f80 };
		constexpr std::uint16_t sign_bit = 0x8000;
		constexpr std::uint16_t canonical_nan = 0x7fff;

		std::uint16_t exponent_mask( const half_format& format )
		{
			return static_cast<std::uint16_t>(
			    ( ( 1u << format.exponent_bits ) - 1 ) << ( format.precision - 1 ) );
		}

		std::uint16_t fraction_mask( const half_format& format )
		{
			return static_cast<std::uint16_t>( ( 1u << ( format.precision - 1 ) ) - 1 );
		}

		bool is_nan( const half_format& format, std::uint16_t value )
		{
			return ( value & exponent_mask( format ) ) == exponent_mask( format )
			    && ( value & fraction_mask( format ) ) != 0;
		}

		std::uint16_t flush( const half_format& format, std::uint16_t value )
		{
			return ( value & exponent_mask( format ) ) == 0
			    ? static_cast<std::uint16_t>( value & sign_bit )
			    : value;
		}

		double decode( const half_format& format, std::uint16_t value )
		{
			const auto exponent = static_cast<int>(
			    ( value & exponent_mask( format ) ) >> ( format.precision - 1 ) );
			const auto fraction = static_cast<int>( value & fraction_mask( format ) );
			const auto fraction_bits = static_cast<int>( format.precision - 1 );
			double magnitude;
			if ( exponent == ( 1 << format.exponent_bits ) - 1 )
			{
				magnitude = fraction != 0 ? NAN : INFINITY;
			}
			else if ( exponent == 0 )
			{
				magnitude = std::ldexp(
				    fraction, format.minimum_exponent - fraction_bits );
			}
			else
			{
				magnitude = std::ldexp( fraction + ( 1 << fraction_bits ),
				    exponent - format.maximum_exponent - fraction_bits );
			}
			return ( value & sign_bit ) != 0 ? -magnitude : magnitude;
		}

		// The spacing of representable values at a finite magnitude.
		double quantum( const half_format& format, double magnitude )
		{
			auto exponent = std::ilogb( magnitude );
			if ( magnitude == 0 || exponent < format.minimum_exponent )
			{
				exponent = format.minimum_exponent;
			}
			return std::ldexp(
			    1.0, exponent - static_cast<int>( format.precision - 1 ) );
		}

		// Encodes a representable finite magnitude below the overflow threshold.
		std::uint16_t encode_magnitude( const half_format& format, double magnitude )
		{
			if ( magnitude == 0 )
			{
				return 0;
			}
			const auto fraction_bits = static_cast<int>( format.precision - 1 );
			const auto exponent = std::ilogb( magnitude );
			if ( exponent < format.minimum_exponent )
			{
				return static_cast<std::uint16_t>( magnitude
				    / std::ldexp( 1.0, format.minimum_exponent - fraction_bits ) );
			}
			const auto significand = static_cast<std::uint32_t>(
			    magnitude / std::ldexp( 1.0, exponent - fraction_bits ) );
			return static_cast<std::uint16_t>(
			    ( static_cast<unsigned>( exponent + format.maximum_exponent )
			        << fraction_bits )
			    | ( significand & fraction_mask( format ) ) );
		}

		// Rounds the exact value sum + error to nearest even, where sum is that value
		// rounded to double.
		std::uint16_t round_nearest( const half_format& format, double sum, double error )
		{
			const bool negative = std::signbit( sum );
			const auto sign = static_cast<std::uint16_t>( negative ? sign_bit : 0 );
			const auto magnitude = std::fabs( sum );
			if ( std::isinf( magnitude ) )
			{
				return sign | exponent_mask( format );
			}
			// Positive when the exact magnitude exceeds |sum|.
			const auto excess = negative ? -error : error;
			const auto smallest_normal = std::ldexp( 1.0, format.minimum_exponent );
			const auto spacing = [ & ]( double value )
			{ return quantum( format, value == 0 ? smallest_normal : value ); };
			const auto step = quantum( format, magnitude );
			const auto scaled = magnitude / step;
			// low: the representable magnitude just below the exact one, if it is inexact.
			double low = magnitude;
			bool inexact = excess > 0;
			if ( scaled != std::floor( scaled ) )
			{
				low = std::floor( scaled ) * step;
				inexact = true;
			}
			else if ( excess < 0 )
			{
				const bool binade_start = magnitude > smallest_normal
				    && std::ilogb( magnitude )
				        != std::ilogb( magnitude - step / 2 );
				low = magnitude - ( binade_start ? step / 2 : step );
				inexact = true;
			}
			auto result = low;
			if ( inexact )
			{
				const auto high = low + spacing( low );
				const auto middle = ( low + high ) / 2;
				const auto order = magnitude != middle
				    ? ( magnitude < middle ? -1 : 1 )
				    : excess == 0 ? 0
				    : excess < 0  ? -1
				                  : 1;
				if ( order > 0
				    || ( order == 0
				        && std::fmod( low / spacing( low ), 2.0 ) != 0 ) )
				{
					result = high;
				}
			}
			const auto largest = std::ldexp(
			    2.0 - std::ldexp( 1.0, 1 - static_cast<int>( format.precision ) ),
			    format.maximum_exponent );
			if ( result > largest )
			{
				return sign | exponent_mask( format );
			}
			return sign | encode_magnitude( format, result );
		}

		// sum + error == a + b exactly.
		void two_sum( double a, double b, double& sum, double& error )
		{
			sum = a + b;
			const auto moved = sum - a;
			error = std::isinf( sum ) ? 0 : ( a - ( sum - moved ) ) + ( b - moved );
		}

		enum class operation : std::uint8_t
		{
			add,
			subtract,
			multiply,
			fused,
			negate,
			absolute,
			minimum,
			maximum,
		};

		struct operation_spec
		{
			operation kind{};
			const half_format* format{};
			bool flush{};
			bool saturate{};
			bool relu{};
			bool propagate_nan{};
			bool xor_sign{};
		};

		// PTX ISA 9.7.4.1-4 with the sm_120 behavior the ISA leaves open: every NaN result
		// is 0x7fff, and .ftz flushes results whose exponent-unbounded rounding is below the
		// smallest normal.
		std::uint16_t arithmetic(
		    const operation_spec& spec, std::uint16_t a, std::uint16_t b, std::uint16_t c )
		{
			const auto& format = *spec.format;
			if ( spec.flush )
			{
				a = flush( format, a );
				b = flush( format, b );
				c = flush( format, c );
			}
			const bool fused = spec.kind == operation::fused;
			std::uint16_t result = canonical_nan;
			if ( !is_nan( format, a ) && !is_nan( format, b )
			    && !( fused && is_nan( format, c ) ) )
			{
				const auto x = decode( format, a );
				const auto y = decode( format, b );
				double sum = 0;
				double error = 0;
				switch ( spec.kind )
				{
				case operation::add:
					two_sum( x, y, sum, error );
					break;
				case operation::subtract:
					two_sum( x, -y, sum, error );
					break;
				case operation::multiply:
					sum = x * y;
					break;
				default:
					two_sum( x * y, decode( format, c ), sum, error );
					break;
				}
				if ( !std::isnan( sum ) )
				{
					result = round_nearest( format, sum, error );
					const auto threshold
					    = std::ldexp( 1.0, format.minimum_exponent )
					    - std::ldexp( 1.0,
					        format.minimum_exponent
					            - static_cast<int>( format.precision ) - 1 );
					const auto magnitude = std::fabs( sum );
					const auto excess = std::signbit( sum ) ? -error : error;
					if ( spec.flush && sum != 0
					    && ( magnitude < threshold
					        || ( magnitude == threshold && excess < 0 ) ) )
					{
						result = std::signbit( sum ) ? sign_bit : 0;
					}
				}
			}
			if ( spec.flush )
			{
				result = flush( format, result );
			}
			if ( spec.saturate )
			{
				if ( is_nan( format, result ) || ( result & sign_bit ) != 0 )
				{
					result = 0;
				}
				else if ( decode( format, result ) > 1.0 )
				{
					result = format.one;
				}
			}
			if ( spec.relu && !is_nan( format, result ) && ( result & sign_bit ) != 0 )
			{
				result = 0;
			}
			return result;
		}

		// PTX ISA 9.7.4.7-8: -0.0 orders below +0.0, a single NaN operand yields the other
		// operand unless .NaN is given, and .xorsign.abs compares magnitudes and gives the
		// result the XOR of the operand signs.
		std::uint16_t extremum(
		    const operation_spec& spec, std::uint16_t a, std::uint16_t b )
		{
			const auto& format = *spec.format;
			if ( spec.flush )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			const auto sign = static_cast<std::uint16_t>( ( a ^ b ) & sign_bit );
			if ( spec.xor_sign )
			{
				a &= ~sign_bit;
				b &= ~sign_bit;
			}
			const bool a_nan = is_nan( format, a );
			const bool b_nan = is_nan( format, b );
			const bool maximum = spec.kind == operation::maximum;
			std::uint16_t result;
			if ( ( a_nan && b_nan ) || ( spec.propagate_nan && ( a_nan || b_nan ) ) )
			{
				result = canonical_nan;
			}
			else if ( a_nan || b_nan )
			{
				result = a_nan ? b : a;
			}
			else
			{
				const auto x = decode( format, a );
				const auto y = decode( format, b );
				const bool a_negative = ( a & sign_bit ) != 0;
				const bool pick_a
				    = x == y ? a_negative != maximum : ( x < y ) != maximum;
				result = pick_a ? a : b;
			}
			if ( spec.xor_sign && !is_nan( format, result ) )
			{
				result
				    = static_cast<std::uint16_t>( ( result & ~sign_bit ) | sign );
			}
			return spec.flush ? flush( format, result ) : result;
		}

		std::uint16_t sign_operation( const operation_spec& spec, std::uint16_t a )
		{
			const auto& format = *spec.format;
			if ( spec.flush )
			{
				a = flush( format, a );
			}
			if ( is_nan( format, a ) )
			{
				return canonical_nan;
			}
			return spec.kind == operation::negate ? a ^ sign_bit : a & ~sign_bit;
		}

		// PTX ISA 9.7.4.9 tanh.approx corner cases; other results have no exact specification.
		std::uint16_t tangent_corner( const half_format& format, std::uint16_t a )
		{
			if ( is_nan( format, a ) )
			{
				return canonical_nan;
			}
			const auto sign = static_cast<std::uint16_t>( a & sign_bit );
			return ( a & ~sign_bit ) == exponent_mask( format ) ? sign | format.one : a;
		}

		// PTX ISA 9.7.7.2: ordered relations are false and unordered ones true when either
		// operand is NaN; num and nan test for the absence or presence of NaN.
		bool float_holds( std::string_view name, double a, double b )
		{
			const bool unordered = std::isnan( a ) || std::isnan( b );
			if ( name == "num" || name == "nan" )
			{
				return unordered == ( name == "nan" );
			}
			if ( unordered )
			{
				return name.ends_with( 'u' );
			}
			const auto base = name.substr( 0, 2 );
			return base == "eq" ? a == b
			    : base == "ne"  ? a != b
			    : base == "lt"  ? a < b
			    : base == "le"  ? a <= b
			    : base == "gt"  ? a > b
			                    : a >= b;
		}

		bool half_holds( const half_format& format, std::string_view name,
		    bool flush_values, std::uint16_t a, std::uint16_t b )
		{
			if ( flush_values )
			{
				a = flush( format, a );
				b = flush( format, b );
			}
			return float_holds( name, decode( format, a ), decode( format, b ) );
		}

		std::uint16_t lane( std::uint64_t value, unsigned index )
		{
			return static_cast<std::uint16_t>( value >> ( 16 * index ) );
		}

		template <typename Operation>
		std::uint64_t per_lane( bool packed, const input& values, Operation apply )
		{
			std::uint64_t result = 0;
			for ( unsigned index = 0; index < ( packed ? 2u : 1u ); ++index )
			{
				result |= std::uint64_t{ apply( lane( values.a, index ),
				              lane( values.b, index ), lane( values.c, index ) ) }
				    << ( 16 * index );
			}
			return result;
		}

		struct half_type
		{
			std::string_view name;
			const half_format* format{};
			bool packed{};
		};

		constexpr std::array half_types{ half_type{ "f16", &binary16, false },
		    half_type{ "f16x2", &binary16, true }, half_type{ "bf16", &bfloat16, false },
		    half_type{ "bf16x2", &bfloat16, true } };

		bool is_brain( const half_type& type )
		{
			return type.format == &bfloat16;
		}

		unsigned bits_of( const half_type& type )
		{
			return type.packed ? 32 : 16;
		}

		std::uint64_t next_random( std::uint64_t& state )
		{
			state += 0x9e3779b97f4a7c15ull;
			auto value = state;
			value = ( value ^ ( value >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
			value = ( value ^ ( value >> 27 ) ) * 0x94d049bb133111ebull;
			return value ^ ( value >> 31 );
		}

		std::uint64_t seed_of( std::string_view text )
		{
			std::uint64_t hash = 0xcbf29ce484222325ull;
			for ( const char character : text )
			{
				hash = ( hash ^ static_cast<unsigned char>( character ) )
				    * hash_prime;
			}
			return hash;
		}

		std::vector<std::uint16_t> special_values( const half_format& format )
		{
			const unsigned infinity = exponent_mask( format );
			const unsigned fraction = fraction_mask( format );
			const unsigned normal = fraction + 1;
			const unsigned one = format.one;
			std::vector<std::uint16_t> result;
			for ( const unsigned magnitude :
			    { 0u, 1u, 2u, 3u, fraction - 1, fraction, normal, normal + 1,
			        2 * normal, one - 1, one, one + 1, one + normal, one - normal,
			        infinity - 1, infinity - 2, infinity - normal, infinity,
			        infinity + 1, infinity | ( fraction >> 1 ), infinity | fraction,
			        infinity | ( ( fraction >> 1 ) + 1 ), 0x3800u, 0x4000u, 0x3555u,
			        0x0555u, 0x1234u, 0x2aaau, 0x7000u } )
			{
				result.push_back( static_cast<std::uint16_t>( magnitude ) );
				result.push_back(
				    static_cast<std::uint16_t>( magnitude | sign_bit ) );
			}
			return result;
		}

		struct lane_triple
		{
			std::uint16_t a{};
			std::uint16_t b{};
			std::uint16_t c{};
		};

		// Rounding ties, tininess after rounding, overflow, signed zeros and NaN operands.
		std::vector<lane_triple> fixed_triples( const half_format& format )
		{
			const auto normal
			    = static_cast<std::uint16_t>( fraction_mask( format ) + 1 );
			const auto one = format.one;
			const auto below_one = static_cast<std::uint16_t>( one - 1 );
			const auto half = static_cast<std::uint16_t>( one - normal );
			const auto two = static_cast<std::uint16_t>( one + normal );
			const auto infinity = exponent_mask( format );
			const auto largest = static_cast<std::uint16_t>( infinity - 1 );
			const auto quiet = static_cast<std::uint16_t>(
			    infinity | ( ( fraction_mask( format ) >> 1 ) + 1 ) );
			const auto negative = []( std::uint16_t value )
			{ return static_cast<std::uint16_t>( value | sign_bit ); };
			return { { normal, below_one, 0 },
			    { negative( normal ), below_one, sign_bit },
			    { static_cast<std::uint16_t>( normal + 1 ), below_one, 0 },
			    { normal, one, 0 }, { 1, half, 0 }, { 3, half, 0 }, { 1, 1, sign_bit },
			    { largest, largest, negative( largest ) }, { largest, one, 1 },
			    { largest, two, 0 }, { one, one, negative( one ) },
			    { one, negative( one ), 0 }, { 0, sign_bit, sign_bit },
			    { sign_bit, 0, 0 }, { infinity, negative( infinity ), 0 },
			    { infinity, 0, one }, { quiet, one, 0 }, { one, quiet, 0 },
			    { quiet, negative( quiet ), quiet },
			    { static_cast<std::uint16_t>( negative( infinity ) | 1 ), one, 0 },
			    { 1, negative( 1 ), 0 } };
		}

		std::vector<input> half_inputs(
		    const half_format& format, bool packed, std::string_view seed )
		{
			const auto specials = special_values( format );
			const auto fixed = fixed_triples( format );
			auto state = seed_of( seed );
			const auto random_lane = [ & ]() -> lane_triple
			{
				const auto pick = [ & ]
				{ return specials[ next_random( state ) % specials.size() ]; };
				switch ( next_random( state ) % 3 )
				{
				case 0:
					return { pick(), pick(), pick() };
				case 1:
				{
					const auto value = next_random( state );
					return { static_cast<std::uint16_t>( value ),
					    static_cast<std::uint16_t>( value >> 16 ),
					    static_cast<std::uint16_t>( value >> 32 ) };
				}
				default:
				{
					const auto value = next_random( state );
					const auto a = static_cast<std::uint16_t>( value );
					const auto b = static_cast<std::uint16_t>(
					    ( a ^ ( ( value >> 16 ) & sign_bit ) )
					    + ( value >> 32 ) % 7 - 3 );
					return { a, b,
					    static_cast<std::uint16_t>(
					        ( value >> 40 ) & 0x80ff ) };
				}
				}
			};
			std::vector<input> result;
			result.reserve( thread_count );
			while ( result.size() < thread_count )
			{
				const auto index = result.size();
				input item{ 0, 0, 0, index % 2 };
				for ( unsigned position = 0; position < ( packed ? 2u : 1u );
				    ++position )
				{
					const auto triple = index + position < fixed.size()
					    ? fixed[ index + position ]
					    : random_lane();
					const auto shift = 16 * position;
					item.a |= std::uint64_t{ triple.a } << shift;
					item.b |= std::uint64_t{ triple.b } << shift;
					item.c |= std::uint64_t{ triple.c } << shift;
				}
				result.push_back( item );
			}
			return result;
		}

		std::string join( std::string_view base,
		    std::initializer_list<std::pair<bool, std::string_view>> modifiers,
		    std::string_view type )
		{
			std::string result( base );
			for ( const auto& [ present, modifier ] : modifiers )
			{
				if ( present )
				{
					result += modifier;
				}
			}
			return result + "." + std::string( type );
		}

		template <typename Operation>
		form half_form( std::string spelling, const half_type& type,
		    std::string_view operands, Operation apply )
		{
			auto item
			    = make_form( spelling, make_scalar( 'b', bits_of( type ) ), operands );
			item.boundaries = half_inputs( *type.format, type.packed, spelling );
			item.reference = lane_reference(
			    [ packed = type.packed, apply ]( const form&, const input& values,
			        std::size_t ) { return per_lane( packed, values, apply ); } );
			return item;
		}

		void append_arithmetic_forms( std::vector<form>& result )
		{
			constexpr std::array<std::pair<std::string_view, operation>, 3> operations{
			    std::pair{ "add", operation::add },
			    std::pair{ "sub", operation::subtract },
			    std::pair{ "mul", operation::multiply } };
			for ( const auto& type : half_types )
			{
				const bool brain = is_brain( type );
				for ( const auto& [ name, kind ] : operations )
				{
					for ( const bool rounding : { false, true } )
					{
						for ( const bool flush_values : { false, true } )
						{
							for ( const bool saturate :
							    { false, true } )
							{
								if ( brain
								    && ( flush_values
								        || saturate ) )
								{
									continue;
								}
								const operation_spec spec{ kind,
								    type.format, flush_values,
								    saturate };
								auto& item = result.emplace_back(
								    half_form(
								        join( name,
								            { { rounding, ".rn" },
								                { flush_values,
								                    ".ftz" },
								                { saturate,
								                    ".sat" } },
								            type.name ),
								        type, "%d, %a, %b",
								        [ spec ]( std::uint16_t a,
								            std::uint16_t b,
								            std::uint16_t )
								        {
									        return arithmetic(
									            spec, a, b, 0 );
								        } ) );
								item.target = brain ? 90 : 80;
							}
						}
					}
				}
			}
		}

		void append_fused_forms( std::vector<form>& result )
		{
			for ( const auto& type : half_types )
			{
				const bool brain = is_brain( type );
				for ( const bool flush_values : { false, true } )
				{
					// {.sat} or .relu, never both.
					for ( const auto& [ saturate, relu ] :
					    { std::pair{ false, false }, std::pair{ true, false },
					        std::pair{ false, true } } )
					{
						if ( brain && ( flush_values || saturate ) )
						{
							continue;
						}
						const operation_spec spec{ operation::fused,
						    type.format, flush_values, saturate, relu };
						result.push_back(
						    half_form( join( "fma.rn",
						                   { { flush_values, ".ftz" },
						                       { saturate, ".sat" },
						                       { relu, ".relu" } },
						                   type.name ),
						        type, "%d, %a, %b, %c",
						        [ spec ]( std::uint16_t a, std::uint16_t b,
						            std::uint16_t c )
						        { return arithmetic( spec, a, b, c ); } ) );
					}
				}
				// fma.rn.oob{.relu} (PTX 8.1, sm_90): on sm_120 an OOB-NaN
				// (0x7ff7 up to sign) in either multiplicand forces +0 in that lane.
				// An OOB-NaN addend alone follows normal FMA rules.
				for ( const bool relu : { false, true } )
				{
					const operation_spec spec{
					    operation::fused, type.format, false, false, relu };
					auto& item = result.emplace_back( half_form(
					    join( "fma.rn.oob", { { relu, ".relu" } }, type.name ),
					    type, "%d, %a, %b, %c",
					    [ spec ](
					        std::uint16_t a, std::uint16_t b, std::uint16_t c )
					    {
						    const auto out_of_bounds
						        = []( std::uint16_t value )
						    { return ( value & 0x7fffu ) == 0x7ff7u; };
						    return out_of_bounds( a ) || out_of_bounds( b )
						        ? std::uint16_t{ 0 }
						        : arithmetic( spec, a, b, c );
					    } ) );
					item.target = 90;
					for ( std::size_t index = 0; index < item.boundaries.size();
					    ++index )
					{
						const auto pattern = index / 2 % 9;
						if ( pattern >= 6 )
						{
							continue;
						}
						auto& values = item.boundaries[ index ];
						auto& operand = pattern % 3 == 0 ? values.a
						    : pattern % 3 == 1           ? values.b
						                                 : values.c;
						operand = ( operand & ~std::uint64_t{ 0xffff } )
						    | ( pattern < 3 ? 0x7ff7u : 0xfff7u );
					}
				}
			}
		}

		void append_sign_forms( std::vector<form>& result )
		{
			for ( const auto& type : half_types )
			{
				for ( const auto& [ name, kind ] :
				    { std::pair{ "neg", operation::negate },
				        std::pair{ "abs", operation::absolute } } )
				{
					for ( const bool flush_values : { false, true } )
					{
						if ( is_brain( type ) && flush_values )
						{
							continue;
						}
						const operation_spec spec{
						    kind, type.format, flush_values };
						result.push_back( sweep_form(
						    join( name, { { flush_values, ".ftz" } },
						        type.name ),
						    "%h, %a", type.packed, bits_of( type ),
						    [ spec, packed = type.packed ](
						        std::uint64_t source )
						    {
							    return per_lane( packed,
							        { source, 0, 0, 0 },
							        [ & ]( std::uint16_t a,
							            std::uint16_t, std::uint16_t )
							        {
								        return sign_operation(
								            spec, a );
							        } );
						    } ) );
					}
				}
			}
		}

		void append_extremum_forms( std::vector<form>& result )
		{
			for ( const auto& type : half_types )
			{
				for ( const auto& [ name, kind ] :
				    { std::pair{ "min", operation::minimum },
				        std::pair{ "max", operation::maximum } } )
				{
					for ( const bool flush_values : { false, true } )
					{
						for ( const bool propagate_nan : { false, true } )
						{
							for ( const bool xor_sign :
							    { false, true } )
							{
								if ( is_brain( type )
								    && flush_values )
								{
									continue;
								}
								operation_spec spec{ kind,
								    type.format, flush_values };
								spec.propagate_nan = propagate_nan;
								spec.xor_sign = xor_sign;
								auto& item = result.emplace_back(
								    half_form(
								        join( name,
								            { { flush_values,
								                  ".ftz" },
								                { propagate_nan,
								                    ".NaN" },
								                { xor_sign,
								                    ".xorsign."
								                    "abs" } },
								            type.name ),
								        type, "%d, %a, %b",
								        [ spec ]( std::uint16_t a,
								            std::uint16_t b,
								            std::uint16_t )
								        {
									        return extremum(
									            spec, a, b );
								        } ) );
								// PTX ISA 9.7.4.7-8: .xorsign.abs needs sm_86.
								item.target = xor_sign ? 86 : 80;
							}
						}
					}
				}
			}
		}

		void append_tangent_forms( std::vector<form>& result )
		{
			for ( const auto& type : half_types )
			{
				const auto& format = *type.format;
				const auto infinity = exponent_mask( format );
				const auto quiet = static_cast<std::uint16_t>(
				    infinity | ( ( fraction_mask( format ) >> 1 ) + 1 ) );
				const std::array<std::uint16_t, 8> corners{ 0, sign_bit, infinity,
				    static_cast<std::uint16_t>( infinity | sign_bit ), quiet,
				    static_cast<std::uint16_t>( quiet | sign_bit ),
				    static_cast<std::uint16_t>( infinity | 1 ), canonical_nan };
				auto item = make_form( "tanh.approx." + std::string( type.name ),
				    make_scalar( 'b', bits_of( type ) ), "%d, %a" );
				for ( std::size_t index = 0;
				    index < corners.size() * corners.size(); ++index )
				{
					const auto low = corners[ index % corners.size() ];
					const auto high = corners[ index / corners.size() ];
					if ( !type.packed && index >= corners.size() )
					{
						break;
					}
					for ( const std::uint64_t guard : { 0u, 1u } )
					{
						item.boundaries.push_back( { low
						        | ( type.packed
						                ? std::uint64_t{ high } << 16
						                : 0 ),
						    0, 0, guard } );
					}
				}
				item.reference = lane_reference(
				    [ &format, packed = type.packed ](
				        const form&, const input& values, std::size_t )
				    {
					    return per_lane( packed, values,
					        [ & ](
					            std::uint16_t a, std::uint16_t, std::uint16_t )
					        { return tangent_corner( format, a ); } );
				    } );
				// PTX ISA 9.7.4.9: .bf16 needs sm_90.
				item.target = is_brain( type ) ? 90 : 80;
				result.push_back( std::move( item ) );
			}
		}

		constexpr std::array<std::string_view, 14> relations{ "eq", "ne", "lt", "le", "gt",
		    "ge", "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan" };

		struct combination
		{
			std::string_view operation;
			bool negated{};
		};

		bool combine( combination with, bool value, const input& values )
		{
			const bool predicate = ( ( values.c & 1 ) != 0 ) != with.negated;
			if ( with.operation == "and" )
			{
				return value && predicate;
			}
			if ( with.operation == "or" )
			{
				return value || predicate;
			}
			return with.operation == "xor" ? value != predicate : value;
		}

		std::string compare_spelling( std::string_view base, std::string_view relation,
		    combination with, bool flush_values, std::string_view types )
		{
			std::string result = std::string( base ) + "." + std::string( relation );
			if ( !with.operation.empty() )
			{
				result += "." + std::string( with.operation );
			}
			return result + ( flush_values ? ".ftz." : "." ) + std::string( types );
		}

		std::string combination_operand( combination with )
		{
			if ( with.operation.empty() )
			{
				return {};
			}
			return with.negated ? ", !%condition" : ", %condition";
		}

		// Offset the high lane so ordered, unordered and flushed results can differ by lane.
		std::vector<input> comparison_inputs( const half_type& type, bool combined )
		{
			const auto& format = *type.format;
			const std::uint64_t one = format.one;
			const std::uint64_t infinity = exponent_mask( format );
			const std::uint64_t fraction = fraction_mask( format );
			const std::uint64_t quiet = infinity | ( ( fraction + 1 ) >> 1 );
			const std::uint64_t signaling = sign_bit | infinity | 1;
			constexpr std::size_t count = 12;
			const std::array<std::pair<std::uint64_t, std::uint64_t>, count> pairs{
			    { { 0, sign_bit }, { one, one | sign_bit }, { one, one }, { 1, 0 },
			        { 0, sign_bit | fraction }, { sign_bit | 1, 1 },
			        { fraction, fraction + 1 }, { infinity, infinity | sign_bit },
			        { quiet, one }, { one | sign_bit, one }, { one, signaling },
			        { signaling, quiet } } };
			std::vector<input> result;
			result.reserve( count * ( combined ? 4u : 2u ) );
			for ( std::size_t index = 0; index < count; ++index )
			{
				auto [ a, b ] = pairs[ index ];
				if ( type.packed )
				{
					const auto& [ high_a, high_b ]
					    = pairs[ ( index + 1 ) % count ];
					a |= high_a << 16;
					b |= high_b << 16;
				}
				for ( unsigned c = 0; c <= static_cast<unsigned>( combined ); ++c )
				{
					result.push_back( { a, b, c, 0 } );
					result.push_back( { a, b, c, 1 } );
				}
			}
			return result;
		}

		// A packed setp with a single destination writes the low-lane relation.
		form setp_form( const half_type& type, std::string_view relation, bool flush_values,
		    combination with, bool both_lanes = true )
		{
			const auto spelling
			    = compare_spelling( "setp", relation, with, flush_values, type.name );
			const auto& format = *type.format;
			const bool pair = type.packed && both_lanes;
			const auto operands = std::string( pair ? "%d|%q, %a, %b" : "%d, %a, %b" )
			    + combination_operand( with );
			auto item = make_form(
			    spelling, make_scalar( 'b', bits_of( type ) ), operands, 1 );
			const bool full = !both_lanes || with.operation.empty()
			    || ( with.operation == "and" && relation == "lt" && !flush_values )
			    || ( with.operation == "or" && relation == "geu"
			        && flush_values == !is_brain( type ) )
			    || ( with.operation == "xor" && relation == "nan" && !flush_values );
			item.boundaries = full ? half_inputs( format, type.packed, spelling )
			                       : comparison_inputs( type, true );
			item.target = is_brain( type ) ? 90 : 80;
			const auto holds = [ &format, relation, flush_values ](
			                       const input& values, unsigned index )
			{
				return half_holds( format, relation, flush_values,
				    lane( values.a, index ), lane( values.b, index ) );
			};
			if ( !pair )
			{
				item.reference = lane_reference(
				    [ holds, with ]( const form&, const input& values,
				        std::size_t ) -> std::uint64_t
				    {
					    return combine( with, holds( values, 0 ), values ) ? 1
					                                                       : 0;
				    } );
				return item;
			}
			// PTX ISA 9.7.8.2: p takes the low lane, q the high lane.
			item.declarations = "\t.reg .pred %q;\n\t.reg .b64 %flag;\n";
			item.body = []( const form& written, std::ostream& out )
			{
				out << "\tmov.pred %q, 1;\n";
				write_dispatch( out, written.instruction );
				out << "done:\n\tselp.u64 %value, 1, 0, %d;\n\tselp.u64 %flag, 2, "
				       "0, %q;\n"
				    << "\tor.b64 %value, %value, %flag;\n\tst.global.u64 [%out], "
				       "%value;\n";
			};
			item.reference
			    = [ holds, with ]( const form&, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				if ( !is_active( values, guard_mode ) )
				{
					return 2;
				}
				return ( combine( with, holds( values, 0 ), values ) ? 1u : 0u )
				    | ( combine( with, holds( values, 1 ), values ) ? 2u : 0u );
			};
			return item;
		}

		void append_setp_forms( std::vector<form>& result )
		{
			for ( const auto& type : half_types )
			{
				for ( const bool flush_values : { false, true } )
				{
					if ( is_brain( type ) && flush_values )
					{
						continue;
					}
					for ( const auto relation : relations )
					{
						for ( const std::string_view op :
						    { "", "and", "or", "xor" } )
						{
							result.push_back( setp_form( type, relation,
							    flush_values,
							    { op, relation.ends_with( 'u' ) } ) );
						}
					}
				}
				if ( type.packed )
				{
					result.push_back(
					    setp_form( type, "gtu", false, {}, false ) );
					result.push_back( setp_form(
					    type, "le", false, { "and", true }, false ) );
				}
			}
		}

		// ptxas 13.5 rewrites the destination of a disabled half-precision set, so set forms
		// branch around the unguarded instruction.
		void write_branch_guarded_body( const form& item, std::ostream& out )
		{
			out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n"
			    << "\tbra execute;\npositive:\n\t@!%guard bra done;\n\tbra execute;\n"
			    << "negative:\n\t@%guard bra done;\nexecute:\n\t" << item.instruction
			    << '\n';
			write_result( out, item );
		}

		// PTX ISA 9.7.8.1: a true lane writes all ones to an integer destination
		// and 1.0 to a floating-point one; packed sources write each 16-bit lane.
		std::uint64_t true_value( std::string_view destination, bool packed )
		{
			if ( destination.starts_with( "bf16" ) )
			{
				return bfloat16.one;
			}
			if ( destination.starts_with( "f16" ) )
			{
				return binary16.one;
			}
			return packed || destination.ends_with( "16" ) ? 0xffffu : 0xffffffffu;
		}

		form set_form( const half_type& source, std::string_view destination,
		    std::string_view relation, combination with, bool flush_values, bool full )
		{
			const auto spelling = compare_spelling( "set", relation, with, flush_values,
			    std::string( destination ) + "." + std::string( source.name ) );
			const bool wide = destination.ends_with( "32" ) || source.packed;
			auto item = make_form( spelling, make_scalar( 'b', bits_of( source ) ),
			    "%d, %a, %b" + combination_operand( with ), wide ? 32 : 16 );
			item.body = write_branch_guarded_body;
			item.target
			    = destination.starts_with( "bf16" ) || is_brain( source ) ? 90 : 80;
			const auto when_true = true_value( destination, source.packed );
			item.boundaries = full
			    ? half_inputs( *source.format, source.packed, spelling )
			    : comparison_inputs( source, !with.operation.empty() );
			item.reference = lane_reference(
			    [ source, relation, with, flush_values, when_true ](
			        const form&, const input& values, std::size_t )
			    {
				    std::uint64_t result = 0;
				    for ( unsigned index = 0; index < ( source.packed ? 2u : 1u );
				        ++index )
				    {
					    const bool holds = half_holds( *source.format, relation,
					        flush_values, lane( values.a, index ),
					        lane( values.b, index ) );
					    if ( combine( with, holds, values ) )
					    {
						    result |= when_true << ( 16 * index );
					    }
				    }
				    return result;
			    } );
			return item;
		}

		void append_set_forms( std::vector<form>& result )
		{
			// Each column selects one relation and boolean operation for the extended corpus.
			struct column
			{
				const half_type& source;
				bool flush{};
				std::string_view destination;
				std::string_view full_relation;
				std::string_view full_operation{};
			};
			const auto& [ f16, f16x2, bf16, bf16x2 ] = half_types;
			const column columns[]{ { f16, false, "f16", "lt" },
			    { f16, false, "u32", "geu" }, { f16, false, "s32", "ne", "and" },
			    { f16, false, "u16", "nan" }, { f16, false, "s16", "le" },
			    { f16, false, "bf16", "gtu" }, { f16, true, "f16", "eq" },
			    { f16, true, "u32", "ltu", "or" }, { f16, true, "s32", "ge" },
			    { f16, true, "u16", "num" }, { f16, true, "s16", "neu" },
			    { f16x2, false, "f16x2", "lt" }, { f16x2, false, "u32", "equ", "xor" },
			    { f16x2, false, "s32", "gt" }, { f16x2, true, "f16x2", "leu" },
			    { f16x2, true, "u32", "ne" }, { f16x2, true, "s32", "nan", "and" },
			    { bf16, false, "u32", "lt" }, { bf16, false, "s32", "geu" },
			    { bf16, false, "u16", "eq", "or" }, { bf16, false, "s16", "num" },
			    { bf16, false, "bf16", "gt" }, { bf16x2, false, "u32", "ltu" },
			    { bf16x2, false, "s32", "ne" },
			    { bf16x2, false, "bf16x2", "le", "xor" } };
			for ( const auto& entry : columns )
			{
				for ( const auto relation : relations )
				{
					const bool negate = relation == "ltu" || relation == "nan"
					    || relation == "le";
					for ( const std::string_view op :
					    { "", "and", "or", "xor" } )
					{
						const bool full = relation == entry.full_relation
						    && op == entry.full_operation;
						result.push_back( set_form( entry.source,
						    entry.destination, relation, { op, negate },
						    entry.flush, full ) );
					}
				}
			}
		}
	}

	form sweep_form( std::string spelling, std::string_view operands, bool packed,
	    unsigned result_bits, sweep_function compute )
	{
		auto item = make_form(
		    std::move( spelling ), make_scalar( 'b', packed ? 32 : 16 ), operands, 64 );
		item.declarations = "\t.reg .b32 %count;\n\t.reg .b16 %sweep, %high;\n\t.reg .b"
		    + std::to_string( result_bits ) + " %h;\n";
		item.body = [ packed, result_bits ]( const form& written, std::ostream& out )
		{
			out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n"
			    << "\tbra sweep;\npositive:\n\t@!%guard bra done;\n\tbra sweep;\n"
			    << "negative:\n\t@%guard bra done;\nsweep:\n\tcvt.u16.u64 %sweep, "
			       "%raw_a;\n"
			    << "\tmov.u64 %d, 0;\n\tmov.u32 %count, 0;\nnext:\n";
			if ( packed )
			{
				out << "\txor.b16 %high, %sweep, 32768;\n\tmov.b32 %a, {%sweep, "
				       "%high};\n";
			}
			else
			{
				out << "\tmov.b16 %a, %sweep;\n";
			}
			out << '\t' << written.instruction << '\n';
			if ( result_bits == 64 )
			{
				out << "\tmov.b64 %value, %h;\n";
			}
			else
			{
				out << "\tcvt.u64.u" << result_bits << " %value, %h;\n";
			}
			out << "\tmul.lo.u64 %d, %d, " << hash_prime
			    << ";\n\txor.b64 %d, %d, %value;\n"
			    << "\tadd.u16 %sweep, %sweep, 1;\n\tadd.u32 %count, %count, 1;\n"
			    << "\tsetp.lt.u32 %dispatch, %count, " << sweep_length
			    << ";\n\t@%dispatch bra next;\n";
			write_result( out, written );
		};
		for ( std::uint64_t thread = 0; thread < thread_count; ++thread )
		{
			item.boundaries.push_back( { thread * sweep_length, 0, 0, thread % 2 } );
		}
		item.reference = lane_reference(
		    [ packed, result_bits, compute = std::move( compute ) ](
		        const form&, const input& values, std::size_t )
		    {
			    std::uint64_t hash = 0;
			    for ( std::uint64_t step = 0; step < sweep_length; ++step )
			    {
				    const auto value = ( values.a + step ) & 0xffff;
				    const auto source
				        = packed ? value | ( ( value ^ sign_bit ) << 16 ) : value;
				    hash = ( hash * hash_prime )
				        ^ ( compute( source ) & mask( result_bits ) );
			    }
			    return hash;
		    } );
		return item;
	}

	std::vector<form> half_forms()
	{
		std::vector<form> result;
		append_arithmetic_forms( result );
		append_fused_forms( result );
		append_sign_forms( result );
		append_extremum_forms( result );
		append_tangent_forms( result );
		append_setp_forms( result );
		append_set_forms( result );
		return result;
	}
}
