#include "families.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
		// Every thread updates only its own output word, so old values and final memory
		// are deterministic. 32-bit forms report (old << 32) | final memory; 64-bit forms
		// report one of the two per probe form.
		enum class report : std::uint8_t
		{
			packed,
			memory,
			old_value,
		};

		struct atomic_spelling
		{
			std::string_view operation;
			std::string_view type;
			unsigned bits{};
			bool is_signed{};
			// Half precision adds need `.noftz`; bf16 needs sm_90.
			bool half{};
			unsigned target = 80;
			// `.add.noftz.f32` (PTX 9.4, sm_90) keeps subnormals in every space.
			bool unflushed{};

			[[nodiscard]] bool no_flush() const
			{
				return half || unflushed;
			}

			[[nodiscard]] scalar value_type() const
			{
				return { std::string( type ), bits, is_signed };
			}

			[[nodiscard]] bool counter() const
			{
				return operation == "inc" || operation == "dec";
			}

			[[nodiscard]] bool returns_only() const
			{
				return operation == "exch" || operation == "cas";
			}
		};

		constexpr atomic_spelling spellings[]{
		    { "and", "b32", 32 },
		    { "and", "b64", 64 },
		    { "or", "b32", 32 },
		    { "or", "b64", 64 },
		    { "xor", "b32", 32 },
		    { "xor", "b64", 64 },
		    { "exch", "b32", 32 },
		    { "exch", "b64", 64 },
		    { "cas", "b32", 32 },
		    { "cas", "b64", 64 },
		    { "cas", "b16", 16 },
		    { "add", "u32", 32 },
		    { "add", "s32", 32, true },
		    { "add", "u64", 64 },
		    { "add", "f32", 32 },
		    { "add", "f64", 64 },
		    { "add", "f16", 16, false, true },
		    { "add", "f16x2", 32, false, true },
		    { "add", "bf16", 16, false, true, 90 },
		    { "add", "bf16x2", 32, false, true, 90 },
		    { "inc", "u32", 32 },
		    { "dec", "u32", 32 },
		    { "min", "u32", 32 },
		    { "min", "s32", 32, true },
		    { "min", "u64", 64 },
		    { "min", "s64", 64, true },
		    { "max", "u32", 32 },
		    { "max", "s32", 32, true },
		    { "max", "u64", 64 },
		    { "max", "s64", 64, true },
		    { "add", "f32", 32, false, false, 90, true },
		};

		// Include normal operands with a subnormal difference to isolate result flushing.
		constexpr std::array<std::uint64_t, 13> float32_values{ 0x00000000, 0x80000000,
		    0x00000001, 0x807fffff, 0x00800000, 0x80800000, 0x00800001, 0x3f800000,
		    0x33800000, 0x3f800001, 0x7f7fffff, 0x7f800000, 0xff800000 };
		constexpr std::array<std::uint64_t, 13> float64_values{ 0x0000000000000000ull,
		    0x8000000000000000ull, 0x0000000000000001ull, 0x800fffffffffffffull,
		    0x0010000000000000ull, 0x8010000000000000ull, 0x0010000000000001ull,
		    0x3ff0000000000000ull, 0x3ca0000000000000ull, 0x3ff0000000000001ull,
		    0x7fefffffffffffffull, 0x7ff0000000000000ull, 0xfff0000000000000ull };

		// PTX ISA 9.7.15.5: atom/red.add.f32 without .noftz flushes subnormal inputs and
		// results to sign-preserving zero on global memory, keeps them on shared memory, and
		// rounds to nearest even.
		std::uint32_t flush( std::uint32_t value )
		{
			return ( value & 0x7f800000u ) == 0 ? value & 0x80000000u : value;
		}

		std::uint64_t add_float32( std::uint64_t left, std::uint64_t right, bool flushing )
		{
			const auto prepare = [ flushing ]( std::uint64_t value )
			{
				const auto bits = static_cast<std::uint32_t>( value );
				return flushing ? flush( bits ) : bits;
			};
			const auto sum = std::bit_cast<float>( prepare( left ) )
			    + std::bit_cast<float>( prepare( right ) );
			return prepare( std::bit_cast<std::uint32_t>( sum ) );
		}

		std::uint64_t add_float64( std::uint64_t left, std::uint64_t right )
		{
			return std::bit_cast<std::uint64_t>(
			    std::bit_cast<double>( left ) + std::bit_cast<double>( right ) );
		}

		struct small_format
		{
			int exponent_bits{};
			int fraction_bits{};
		};

		constexpr small_format binary16{ 5, 10 };
		constexpr small_format bfloat16{ 8, 7 };

		double decode_small( std::uint64_t bits, small_format format )
		{
			const auto fraction
			    = bits & mask( static_cast<unsigned>( format.fraction_bits ) );
			const auto exponent = static_cast<int>( ( bits >> format.fraction_bits )
			    & mask( static_cast<unsigned>( format.exponent_bits ) ) );
			const int bias = ( 1 << ( format.exponent_bits - 1 ) ) - 1;
			const bool negative
			    = ( bits >> ( format.exponent_bits + format.fraction_bits ) ) & 1u;
			double magnitude = 0;
			if ( exponent == ( 1 << format.exponent_bits ) - 1 )
			{
				magnitude = fraction == 0
				    ? std::numeric_limits<double>::infinity()
				    : std::numeric_limits<double>::quiet_NaN();
			}
			else if ( exponent == 0 )
			{
				magnitude = std::ldexp( static_cast<double>( fraction ),
				    1 - bias - format.fraction_bits );
			}
			else
			{
				magnitude = std::ldexp(
				    static_cast<double>(
				        fraction | ( std::uint64_t{ 1 } << format.fraction_bits ) ),
				    exponent - bias - format.fraction_bits );
			}
			return negative ? -magnitude : magnitude;
		}

		// Round to nearest even with gradual underflow and overflow to infinity. The sum of two
		// binary16 or bfloat16 values rounded to binary64 rounds to the same result (53 >= 2p + 2).
		std::uint64_t encode_small( double value, small_format format )
		{
			const auto sign = std::signbit( value )
			    ? std::uint64_t{ 1 } << ( format.exponent_bits + format.fraction_bits )
			    : 0;
			const int bias = ( 1 << ( format.exponent_bits - 1 ) ) - 1;
			const auto infinity = mask( static_cast<unsigned>( format.exponent_bits ) )
			    << format.fraction_bits;
			const double magnitude = std::fabs( value );
			if ( std::isnan( magnitude ) )
			{
				return infinity | 1;
			}
			if ( std::isinf( magnitude ) )
			{
				return sign | infinity;
			}
			const int exponent = magnitude == 0
			    ? 1 - bias
			    : std::max( std::ilogb( magnitude ), 1 - bias );
			const double quantum = std::ldexp( 1.0, exponent - format.fraction_bits );
			const auto units
			    = static_cast<std::uint64_t>( std::nearbyint( magnitude / quantum ) );
			const double rounded = static_cast<double>( units ) * quantum;
			if ( rounded >= std::ldexp( 2.0, bias ) )
			{
				return sign | infinity;
			}
			if ( rounded < std::ldexp( 1.0, 1 - bias ) )
			{
				return sign | units;
			}
			const int rounded_exponent = std::ilogb( rounded );
			const auto fraction = static_cast<std::uint64_t>( std::ldexp( rounded,
			                          format.fraction_bits - rounded_exponent ) )
			    - ( std::uint64_t{ 1 } << format.fraction_bits );
			return sign
			    | ( static_cast<std::uint64_t>( rounded_exponent + bias )
			        << format.fraction_bits )
			    | fraction;
		}

		std::uint64_t add_small(
		    std::uint64_t left, std::uint64_t right, small_format format )
		{
			return encode_small(
			    decode_small( left, format ) + decode_small( right, format ), format );
		}

		bool is_small_nan( std::uint64_t bits, small_format format )
		{
			return std::isnan( decode_small( bits, format ) );
		}

		// PTX ISA 9.7.15.5: packed adds are atomic per element and round each element.
		std::uint64_t add_pair(
		    std::uint64_t left, std::uint64_t right, small_format format )
		{
			return add_small( left & 0xffffu, right & 0xffffu, format )
			    | add_small(
			          ( left >> 16 ) & 0xffffu, ( right >> 16 ) & 0xffffu, format )
			    << 16;
		}

		small_format half_format( std::string_view type )
		{
			return type.starts_with( "bf" ) ? bfloat16 : binary16;
		}

		// Ties at 1.0 and its odd neighbour exercise both rounding directions.
		constexpr std::array<std::uint64_t, 13> binary16_values{ 0x0000, 0x8000, 0x0001,
		    0x83ff, 0x0400, 0x8400, 0x0401, 0x3c00, 0x1000, 0x3c01, 0x7bff, 0x7c00,
		    0xfc00 };
		constexpr std::array<std::uint64_t, 13> bfloat16_values{ 0x0000, 0x8000, 0x0001,
		    0x807f, 0x0080, 0x8080, 0x0081, 0x3f80, 0x3b80, 0x3f81, 0x7f7f, 0x7f80,
		    0xff80 };

		// NaN sums are skipped: their payload is not specified.
		std::vector<input> half_boundaries( const atomic_spelling& shape )
		{
			const auto format = half_format( shape.type );
			const auto& values
			    = format.exponent_bits == 8 ? bfloat16_values : binary16_values;
			const bool pair = shape.bits == 32;
			std::vector<input> result;
			for ( std::size_t left = 0; left < values.size(); ++left )
			{
				for ( std::size_t right = 0; right < values.size(); ++right )
				{
					auto a = values[ left ];
					auto b = values[ right ];
					if ( pair )
					{
						a |= values[ ( left + 5 ) % values.size() ] << 16;
						b |= values[ ( right + 7 ) % values.size() ] << 16;
					}
					const auto sum = pair ? add_pair( a, b, format )
					                      : add_small( a, b, format );
					if ( is_small_nan( sum & 0xffffu, format )
					    || ( pair && is_small_nan( sum >> 16, format ) ) )
					{
						continue;
					}
					result.push_back( { a, b, 0, 0 } );
					result.push_back( { a, b, 0, 1 } );
				}
			}
			return result;
		}

		bool is_nan( std::uint64_t value, unsigned bits )
		{
			const auto exponent = bits == 64 ? 0x7ff0000000000000ull : 0x7f800000ull;
			return ( value & exponent ) == exponent
			    && ( value & ~exponent & mask( bits - 1 ) ) != 0;
		}

		std::vector<input> float_boundaries( unsigned bits )
		{
			const std::span<const std::uint64_t> values = bits == 64
			    ? std::span( float64_values )
			    : std::span( float32_values );
			std::vector<input> result;
			result.reserve( values.size() * values.size() * 2 );
			for ( const auto a : values )
			{
				for ( const auto b : values )
				{
					const auto sum = bits == 64 ? add_float64( a, b )
					                            : add_float32( a, b, false );
					if ( is_nan( sum, bits ) )
					{
						continue;
					}
					result.push_back( { a, b, 0, 0 } );
					result.push_back( { a, b, 0, 1 } );
				}
			}
			return result;
		}

		// PTX ISA 9.7.15.5 "Semantics" for atom and 9.7.15.6 for red.
		std::uint64_t apply( std::string_view operation, const scalar& type,
		    std::uint64_t r, std::uint64_t s, std::uint64_t t, bool flushing )
		{
			const auto bits = type.bits;
			if ( operation == "and" )
			{
				return r & s;
			}
			if ( operation == "or" )
			{
				return r | s;
			}
			if ( operation == "xor" )
			{
				return r ^ s;
			}
			if ( operation == "exch" )
			{
				return s;
			}
			if ( operation == "cas" )
			{
				return r == s ? t : r;
			}
			if ( operation == "add" )
			{
				if ( type.name == "f32" )
				{
					return add_float32( r, s, flushing );
				}
				if ( type.name == "f64" )
				{
					return add_float64( r, s );
				}
				if ( type.name == "f16" || type.name == "bf16" )
				{
					return add_small( r, s, half_format( type.name ) );
				}
				if ( type.name == "f16x2" || type.name == "bf16x2" )
				{
					return add_pair( r, s, half_format( type.name ) );
				}
				return ( r + s ) & mask( bits );
			}
			if ( operation == "inc" )
			{
				return r >= s ? 0 : r + 1;
			}
			if ( operation == "dec" )
			{
				return r == 0 || r > s ? s : r - 1;
			}
			const bool minimum = operation == "min";
			if ( type.is_signed )
			{
				const auto left
				    = static_cast<std::int64_t>( extend( r, bits, true ) );
				const auto right
				    = static_cast<std::int64_t>( extend( s, bits, true ) );
				return ( minimum ? left <= right : left >= right ) ? r : s;
			}
			return ( minimum ? r <= s : r >= s ) ? r : s;
		}

		// Global and generic forms update the thread's output word; shared forms update
		// an 8-byte slot of the block's window, addressed by a 32-bit register for .shared
		// and a 64-bit register for .shared::cta.
		struct atomic_space
		{
			std::string_view text;
			bool shared{};
			bool narrow{};

			[[nodiscard]] std::string_view base() const
			{
				return !shared ? "%out" : narrow ? "%window" : "%memory";
			}
		};

		constexpr atomic_space atomic_spaces[]{ { ".global" }, { "" },
		    { ".shared", true, true }, { ".shared::cta", true, false } };

		constexpr std::string_view policy_declaration = "\t.reg .b64 %policy;\n";
		constexpr std::string_view policy_setup
		    = "\tcreatepolicy.fractional.L2::evict_last.b64 %policy, 0.25;\n";

		// Load packed halves as a word: ptxas 13.5 on sm_120 drops the high element
		// of a shared .f16x2/.bf16x2 atom operand produced by cvt.u32.u64.
		body_generator atomic_body(
		    report kind, unsigned bits, atomic_space space, bool packed_half, bool hinted )
		{
			return [ kind, bits, space, packed_half, hinted ](
			           const form& item, std::ostream& out )
			{
				if ( packed_half )
				{
					out << "\tld.global.u32 %b, [%in+8];\n";
				}
				if ( hinted )
				{
					out << policy_setup;
				}
				const auto storage = space.shared ? "shared" : "global";
				const auto base = space.base();
				const auto width = std::to_string( bits );
				if ( space.narrow )
				{
					out << "\tmov.u32 %window, atomic_window;\n\tand.b32 "
					       "%temp, %index, "
					       "31;\n\tmul.lo.u32 %temp, %temp, 8;\n\tadd.u32 "
					       "%window, "
					       "%window, %temp;\n";
				}
				else if ( space.shared )
				{
					out << "\tmov.u64 %memory, atomic_window;\n\tand.b32 "
					       "%temp, %index, "
					       "31;\n\tmul.wide.u32 %offset, %temp, 8;\n\tadd.u64 "
					       "%memory, "
					       "%memory, %offset;\n";
				}
				out << "\tst." << storage << ".u" << width << " [" << base
				    << "], %a;\n";
				write_dispatch( out, item.instruction );
				out << "done:\n";
				if ( kind == report::old_value )
				{
					out << "\tst.global.u" << width << " [%out], %d;\n";
					return;
				}
				if ( space.shared )
				{
					const auto* copy = bits == 64 ? "%value"
					    : bits == 16              ? "%half"
					                              : "%temp";
					out << "\tld.shared.u" << width << ' ' << copy << ", ["
					    << base << "];\n\tst.global.u" << width << " [%out], "
					    << copy << ";\n";
				}
				if ( kind == report::packed )
				{
					out << "\tst.global.u32 [%out+4], %d;\n";
				}
			};
		}

		reference_function atomic_reference(
		    std::string_view operation, report kind, bool flushing )
		{
			return [ operation, kind, flushing ]( const form& item,
			           std::span<const input> launch_inputs, std::size_t thread,
			           unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				const auto bits = item.type.bits;
				const auto initial = values.a & mask( bits );
				const bool active = is_active( values, guard_mode );
				const auto memory = active
				    ? apply( operation, item.type, initial, values.b & mask( bits ),
				          values.c & mask( bits ), flushing )
				    : initial;
				const auto old = active ? initial : output_sentinel & mask( bits );
				switch ( kind )
				{
				case report::packed:
					return ( old << 32 ) | memory;
				case report::memory:
					return bits == 64
					    ? memory
					    : ( output_sentinel & ~mask( 32 ) ) | memory;
				case report::old_value:
					return old;
				}
				std::unreachable();
			};
		}

		constexpr std::uint64_t wide_salt = 0x5bd1e9955bd1e995ull;

		constexpr std::uint64_t rotate_left( std::uint64_t value )
		{
			return ( value << 1 ) | ( value >> 63 );
		}

		// Only even threads execute: each owns both output words of its pair.
		// CAS matches (c, c ^ salt) when b is even. Each word reports
		// final ^ rotl(old, 1) to check both memory and the returned value.
		void wide_atomic( std::vector<form>& result, std::string spelling, bool exchange,
		    bool returning, bool shared, bool hinted, const std::vector<input>& boundaries )
		{
			auto& item = result.emplace_back( make_form( std::move( spelling ),
			    make_scalar( 'b', 64 ),
			    std::string( returning ? "%w, " : "_, " ) + "[%memory], "
			        + ( exchange ? "%n" : "%e, %n" ) + ( hinted ? ", %policy" : "" ),
			    64 ) );
			item.target = 90;
			item.declarations
			    = "\t.reg .b128 %w, %e, %n;\n\t.reg .b64 %m<2>, %o<2>, %t<2>, "
			      "%salted, %flip;\n\t.reg .pred %odd;\n";
			if ( shared )
			{
				item.declarations += "\t.shared .align 16 .b8 atomic_slots[512];\n";
			}
			if ( hinted )
			{
				item.declarations += policy_declaration;
			}
			item.boundaries = boundaries;
			const auto storage = shared ? "shared" : "global";
			item.body
			    = [ shared, storage, hinted ]( const form& updated, std::ostream& out )
			{
				if ( hinted )
				{
					out << policy_setup;
				}
				out << "\tand.b32 %temp, %index, 1;\n\tsetp.ne.u32 %odd, %temp, "
				       "0;\n";
				if ( shared )
				{
					out << "\tmov.u64 %memory, atomic_slots;\n\tand.b32 %temp, "
					       "%index, "
					       "31;\n\tmul.wide.u32 %offset, %temp, 16;\n\tadd.u64 "
					       "%memory, "
					       "%memory, %offset;\n";
				}
				else
				{
					out << "\t@%odd bra done;\n\tmov.u64 %memory, %out;\n";
				}
				out << "\txor.b64 %salted, %raw_c, " << wide_salt << ";\n\tst."
				    << storage << ".v2.u64 [%memory], {%raw_c, %salted};\n"
				    << "\tmov.b128 %n, {%raw_a, %raw_b};\n\tand.b64 %flip, %raw_b, "
				       "1;\n"
				    << "\txor.b64 %flip, %raw_c, %flip;\n\tmov.b128 %e, {%flip, "
				       "%salted};\n"
				    << "\tmov.b64 %o0, " << output_sentinel << ";\n\tmov.b64 %o1, "
				    << ~output_sentinel << ";\n\tmov.b128 %w, {%o0, %o1};\n";
				write_dispatch( out, updated.instruction );
				out << "done:\n";
				if ( !shared )
				{
					out << "\t@%odd bra finished;\n";
				}
				out << "\tld." << storage << ".v2.u64 {%m0, %m1}, [%memory];\n"
				    << "\tmov.b128 {%o0, %o1}, %w;\n";
				for ( const char word : { '0', '1' } )
				{
					out << "\tshl.b64 %t0, %o" << word
					    << ", 1;\n\tshr.b64 %t1, %o" << word
					    << ", 63;\n\tor.b64 %t0, %t0, %t1;\n\txor.b64 %m"
					    << word << ", %m" << word << ", %t0;\n";
				}
				if ( shared )
				{
					out << "\tselp.b64 %value, %m1, %m0, "
					       "%odd;\n\tst.global.u64 [%out], "
					       "%value;\n";
				}
				else
				{
					out << "\tst.global.v2.u64 [%out], {%m0, "
					       "%m1};\nfinished:\n";
				}
			};
			item.reference = [ exchange, returning, shared ]( const form&,
			                     std::span<const input> inputs, std::size_t thread,
			                     unsigned mode ) -> std::uint64_t
			{
				const bool odd = thread % 2 == 1;
				const auto& values = inputs[ shared || !odd ? thread : thread - 1 ];
				const std::array<std::uint64_t, 2> initial{
				    values.c, values.c ^ wide_salt };
				auto memory = initial;
				std::array<std::uint64_t, 2> old{
				    output_sentinel, ~output_sentinel };
				if ( is_active( values, mode ) )
				{
					if ( returning )
					{
						old = initial;
					}
					if ( exchange || ( values.b & 1 ) == 0 )
					{
						memory = { values.a, values.b };
					}
				}
				const auto word = odd ? 1 : 0;
				return memory[ word ] ^ rotate_left( old[ word ] );
			};
		}

		constexpr std::string_view atomic_orders[]{
		    "", ".relaxed", ".acquire", ".release", ".acq_rel" };
		constexpr std::string_view atomic_scopes[]{
		    "", ".cta", ".cluster", ".gpu", ".sys" };

		// The upper word distinguishes -1 from a 128-bit all-ones operand.
		void wide_literals( std::vector<form>& result )
		{
			for ( const auto name :
			    { "st.global.b128", "atom.global.exch.b128", "atom.global.cas.b128" } )
			{
				const std::string_view opcode = name;
				const bool compare = opcode.ends_with( "cas.b128" );
				auto& item
				    = result.emplace_back( make_form( name, make_scalar( 'b', 64 ),
				        compare                            ? "_, [%out], -1, %new"
				            : opcode.starts_with( "atom" ) ? "_, [%out], -1"
				                                           : "[%out], -1" ) );
				item.target = 90;
				item.declarations = "\t.reg .b128 %new;\n\t.reg .pred %odd;\n";
				// Only even threads issue transactions, so keep each guard pair
				// on two successive even lanes.
				for ( const auto& values : standard_boundaries( 64 ) )
				{
					item.boundaries.insert( item.boundaries.end(), 2, values );
				}
				item.body = [ compare ]( const form& probe, std::ostream& out )
				{
					out << "\tand.b32 %temp, %index, 1;\n\tsetp.ne.u32 %odd, "
					       "%temp, 0;\n"
					       "\t@%odd bra done;\n";
					if ( compare )
					{
						out << "\tand.b64 %value, %raw_b, 1;\n"
						       "\tst.global.v2.b64 [%out], {-1, %value};\n"
						       "\tmov.b128 %new, {%raw_a, %raw_c};\n";
					}
					write_dispatch( out, probe.instruction );
					out << "done:\n";
				};
				item.reference
				    = [ compare ]( const form&, std::span<const input> inputs,
				          std::size_t thread, unsigned mode ) -> std::uint64_t
				{
					const auto& values = inputs[ thread - thread % 2 ];
					const bool odd = thread % 2 != 0;
					const bool active = is_active( values, mode );
					if ( !compare )
					{
						return active ? ( odd ? 0 : ~std::uint64_t{} )
						              : output_sentinel;
					}
					const auto high = values.b & 1;
					if ( active && high == 0 )
					{
						return odd ? values.c : values.a;
					}
					return odd ? high : ~std::uint64_t{};
				};
			}
		}

		void wide_atomics( std::vector<form>& result )
		{
			const auto boundaries = standard_boundaries( 64 );
			for ( const auto order : atomic_orders )
			{
				for ( const auto scope : atomic_scopes )
				{
					const auto prefix
					    = "atom" + std::string( order ) + std::string( scope );
					for ( const auto& space : atomic_spaces )
					{
						const auto base
						    = prefix + std::string( space.text );
						const auto append
						    = [ & ]( bool exchange, bool hinted )
						{
							const auto spelling = base
							    + ( exchange ? ".exch" : ".cas" )
							    + ( hinted ? ".L2::cache_hint" : "" )
							    + ".b128";
							wide_atomic( result, spelling, exchange,
							    true, space.shared, hinted,
							    boundaries );
							if ( ( order.empty() && scope.empty() )
							    || ( hinted && space.text.empty()
							        && order == ".acquire"
							        && scope == ".sys" ) )
							{
								wide_atomic( result, spelling,
								    exchange, false, space.shared,
								    hinted, boundaries );
							}
						};
						append( false, false );
						append( true, false );
						if ( !space.shared )
						{
							append( true, true );
						}
					}
				}
			}
		}

		// Vector atom/red (PTX ISA 9.7.15.5/9.7.15.6, vector table): `count` elements of
		// `element_bits` (f32, f16/bf16 or their packed pairs), each updated on its own.
		struct vector_shape
		{
			std::string_view operation;
			std::string_view type;
			unsigned element_bits{};
			unsigned count{};
			bool no_flush{};

			[[nodiscard]] bool single() const
			{
				return type == "f32";
			}
		};

		// PTX ISA 9.7.4.7: half min/max return the non-NaN operand of one NaN and compare
		// otherwise; the inputs below contain no NaN. Measured on sm_120, the vector atomics
		// order -0 below +0 (the ISA's `(a < b) ? a : b` would keep the second zero).
		std::uint64_t half_extremum(
		    std::uint64_t left, std::uint64_t right, small_format format, bool minimum )
		{
			const double a = decode_small( left, format );
			const double b = decode_small( right, format );
			if ( a == 0 && b == 0 )
			{
				return ( std::signbit( a ) == minimum ) ? left : right;
			}
			return ( minimum ? a < b : a > b ) ? left : right;
		}

		std::uint64_t vector_element( const vector_shape& shape, std::uint64_t memory,
		    std::uint64_t operand, bool flushing )
		{
			if ( shape.single() )
			{
				return add_float32( memory, operand, flushing );
			}
			const auto format = half_format( shape.type );
			std::uint64_t result = 0;
			for ( unsigned lane = 0; lane < shape.element_bits; lane += 16 )
			{
				const auto left = ( memory >> lane ) & 0xffffu;
				const auto right = ( operand >> lane ) & 0xffffu;
				const auto value = shape.operation == "add"
				    ? add_small( left, right, format )
				    : half_extremum(
				          left, right, format, shape.operation == "min" );
				result |= value << lane;
			}
			return result;
		}

		std::uint64_t field(
		    const std::array<std::uint64_t, 2>& words, unsigned bits, unsigned index )
		{
			const auto offset = index * bits;
			return ( words[ offset / 64 ] >> ( offset % 64 ) ) & mask( bits );
		}

		void set_field( std::array<std::uint64_t, 2>& words, unsigned bits, unsigned index,
		    std::uint64_t value )
		{
			const auto offset = index * bits;
			auto& word = words[ offset / 64 ];
			word = ( word & ~( mask( bits ) << ( offset % 64 ) ) )
			    | ( value << ( offset % 64 ) );
		}

		// Pairs of launch inputs: the even thread's (a, b) is the operand and its c the low
		// memory word, the odd thread's c the high memory word. Element values come from the
		// boundary lists, rotated so every element meets every value, without NaN results.
		std::vector<input> vector_boundaries( const vector_shape& shape )
		{
			const auto format = half_format( shape.type );
			const std::span<const std::uint64_t> values = shape.single()
			    ? std::span( float32_values )
			    : format.exponent_bits == 8 ? std::span( bfloat16_values )
			                                : std::span( binary16_values );
			const unsigned bits = shape.single() ? 32 : 16;
			const unsigned lanes = 128 / bits;
			std::vector<input> result;
			for ( std::size_t round = 0; result.size() < 160 && round < 400; ++round )
			{
				std::array<std::uint64_t, 2> memory{};
				std::array<std::uint64_t, 2> operand{};
				bool valid = true;
				for ( unsigned lane = 0; lane < lanes; ++lane )
				{
					const auto left
					    = values[ ( round + 3 * lane ) % values.size() ];
					const auto right
					    = values[ ( round / values.size() + 5 * lane + 1 )
					        % values.size() ];
					set_field( memory, bits, lane, left );
					set_field( operand, bits, lane, right );
					const auto sum = shape.single()
					    ? add_float32( left, right, !shape.no_flush )
					    : add_small( left, right, format );
					valid = valid
					    && !( shape.single() ? is_nan( sum, 32 )
					                         : is_small_nan( sum, format ) );
				}
				if ( !valid )
				{
					continue;
				}
				const std::uint64_t guard = ( result.size() / 2 ) % 2;
				result.push_back(
				    { operand[ 0 ], operand[ 1 ], memory[ 0 ], guard } );
				result.push_back( { 0, 0, memory[ 1 ], 0 } );
			}
			return result;
		}

		// Only the even thread updates the pair. Each word reports final ^ rotl(old, 1);
		// unwritten elements of old (sinks, red) retain the sentinel.
		void vector_atomic( std::vector<form>& result, const vector_shape& shape,
		    std::string_view qualifier, bool generic, bool reduction, bool sink,
		    bool hinted, const std::vector<input>& boundaries )
		{
			const unsigned bits = shape.element_bits;
			const unsigned lanes = 64 / bits;
			const auto element = [ & ]( char prefix, unsigned index )
			{ return std::string( "%" ) + prefix + std::to_string( index ); };
			const auto list = [ & ]( char prefix, bool sinks )
			{
				std::string text = "{";
				for ( unsigned index = 0; index < shape.count; ++index )
				{
					text += index == 0 ? "" : ", ";
					text += sinks && index % 2 == 1 ? "_"
					                                : element( prefix, index );
				}
				return text + "}";
			};
			std::string operands = reduction ? "" : list( 'o', sink ) + ", ";
			operands += "[%memory], " + list( 'v', false );
			if ( hinted )
			{
				operands += ", %policy";
			}
			const auto spelling = std::string( reduction ? "red" : "atom" )
			    + std::string( qualifier ) + ( generic ? "" : ".global" ) + "."
			    + std::string( shape.operation ) + ( shape.no_flush ? ".noftz" : "" )
			    + ( hinted ? ".L2::cache_hint" : "" ) + ".v"
			    + std::to_string( shape.count ) + "." + std::string( shape.type );
			auto& item = result.emplace_back(
			    make_form( spelling, make_scalar( 'b', 64 ), operands, 64 ) );
			item.target = 90;
			item.declarations = "\t.reg .b" + std::to_string( bits )
			    + " %v<8>, %o<8>;\n"
			    + "\t.reg .b64 %m<2>, %t<2>, %neighbour;\n\t.reg .pred %odd;\n";
			if ( hinted )
			{
				item.declarations += policy_declaration;
			}
			item.boundaries = boundaries;
			item.body
			    = [ hinted, lanes, element ]( const form& updated, std::ostream& out )
			{
				const auto unpack
				    = [ & ]( char prefix, unsigned word, std::string_view source )
				{
					out << "\tmov.b64 {";
					for ( unsigned lane = 0; lane < lanes; ++lane )
					{
						out << ( lane == 0 ? "" : ", " )
						    << element( prefix, word * lanes + lane );
					}
					out << "}, " << source << ";\n";
				};
				const auto pack = [ & ]( unsigned word, std::string_view target )
				{
					out << "\tmov.b64 " << target << ", {";
					for ( unsigned lane = 0; lane < lanes; ++lane )
					{
						out << ( lane == 0 ? "" : ", " )
						    << element( 'o', word * lanes + lane );
					}
					out << "};\n";
				};
				if ( hinted )
				{
					out << policy_setup;
				}
				out << "\tand.b32 %temp, %index, 1;\n\tsetp.ne.u32 %odd, %temp, "
				       "0;\n"
				    << "\t@%odd bra done;\n\tmov.u64 %memory, %out;\n"
				    << "\tld.global.u64 %neighbour, [%in+48];\n"
				    << "\tst.global.v2.u64 [%memory], {%raw_c, %neighbour};\n";
				unpack( 'v', 0, "%raw_a" );
				unpack( 'v', 1, "%raw_b" );
				out << "\tmov.b64 %t0, " << output_sentinel << ";\n\tmov.b64 %t1, "
				    << ~output_sentinel << ";\n";
				unpack( 'o', 0, "%t0" );
				unpack( 'o', 1, "%t1" );
				write_dispatch( out, updated.instruction );
				out << "done:\n\t@%odd bra finished;\n"
				    << "\tld.global.v2.u64 {%m0, %m1}, [%memory];\n";
				pack( 0, "%t0" );
				pack( 1, "%t1" );
				out << "\tshl.b64 %value, %t0, 1;\n\tshr.b64 %t0, %t0, "
				       "63;\n\tor.b64 %t0, "
				       "%value, %t0;\n\txor.b64 %m0, %m0, %t0;\n"
				    << "\tshl.b64 %value, %t1, 1;\n\tshr.b64 %t1, %t1, "
				       "63;\n\tor.b64 %t1, "
				       "%value, %t1;\n\txor.b64 %m1, %m1, %t1;\n"
				    << "\tst.global.v2.u64 [%out], {%m0, %m1};\nfinished:\n";
			};
			item.reference = [ shape, reduction, sink ]( const form&,
			                     std::span<const input> inputs, std::size_t thread,
			                     unsigned mode ) -> std::uint64_t
			{
				const auto even = thread - thread % 2;
				const auto& values = inputs[ even ];
				const std::array<std::uint64_t, 2> initial{
				    values.c, inputs[ even + 1 ].c };
				const std::array<std::uint64_t, 2> operand{ values.a, values.b };
				auto memory = initial;
				std::array<std::uint64_t, 2> old{
				    output_sentinel, ~output_sentinel };
				if ( is_active( values, mode ) )
				{
					for ( unsigned index = 0; index < shape.count; ++index )
					{
						const auto before
						    = field( initial, shape.element_bits, index );
						set_field( memory, shape.element_bits, index,
						    vector_element( shape, before,
						        field( operand, shape.element_bits, index ),
						        !shape.no_flush ) );
						if ( !reduction && !( sink && index % 2 == 1 ) )
						{
							set_field( old, shape.element_bits, index,
							    before );
						}
					}
				}
				const auto word = thread % 2;
				return memory[ word ] ^ rotate_left( old[ word ] );
			};
		}

		void vector_atomics( std::vector<form>& result )
		{
			const auto append = [ &result ]( const vector_shape& shape )
			{
				const auto boundaries = vector_boundaries( shape );
				for ( const auto order : atomic_orders )
				{
					const bool can_reduce = order.empty() || order == ".relaxed"
					    || order == ".release";
					for ( const auto scope : atomic_scopes )
					{
						const auto qualifier
						    = std::string( order ) + std::string( scope );
						for ( const bool generic : { false, true } )
						{
							const bool sink = scope == ".gpu"
							    || ( generic && scope == ".cta" );
							for ( const bool hinted : { false, true } )
							{
								vector_atomic( result, shape,
								    qualifier, generic, false, sink,
								    hinted, boundaries );
								if ( can_reduce )
								{
									vector_atomic( result,
									    shape, qualifier,
									    generic, true, false,
									    hinted, boundaries );
								}
							}
						}
					}
				}
			};

			for ( const unsigned count : { 2u, 4u, 8u } )
			{
				if ( count != 8 )
				{
					append( { "add", "f32", 32, count } );
					append( { "add", "f32", 32, count, true } );
				}
				for ( const auto operation : { "add", "min", "max" } )
				{
					append( { operation, "f16", 16, count, true } );
					append( { operation, "bf16", 16, count, true } );
					if ( count != 8 )
					{
						append( { operation, "f16x2", 32, count, true } );
						append( { operation, "bf16x2", 32, count, true } );
					}
				}
			}
		}
	}

	std::vector<form> atomic_forms()
	{
		std::vector<form> result;
		const auto append
		    = [ &result ]( const atomic_space& space, std::string spelling,
		          const atomic_spelling& shape, std::string_view operands, report kind,
		          bool hinted, unsigned target, const std::vector<input>& boundaries )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), shape.value_type(), operands ) );
			item.target = target;
			if ( space.shared )
			{
				item.declarations = "\t.shared .align 8 .b8 atomic_window[256];\n";
			}
			if ( space.narrow )
			{
				item.declarations += "\t.reg .b32 %window;\n";
			}
			if ( shape.bits == 16 )
			{
				item.declarations += "\t.reg .b16 %half;\n";
			}
			if ( hinted )
			{
				item.declarations += policy_declaration;
			}
			item.boundaries = boundaries;
			item.body = atomic_body(
			    kind, shape.bits, space, shape.half && shape.bits == 32, hinted );
			item.reference = atomic_reference(
			    shape.operation, kind, !space.shared && !shape.unflushed );
		};
		constexpr std::string_view semantics[]{
		    "", ".relaxed", ".acquire", ".release", ".acq_rel" };
		constexpr std::string_view scopes[]{ "", ".cta", ".gpu", ".sys", ".cluster" };
		for ( std::size_t index = 0; index < std::size( spellings ); ++index )
		{
			const auto& shape = spellings[ index ];
			const bool cas = shape.operation == "cas";
			const auto full = shape.half        ? half_boundaries( shape )
			    : shape.type.starts_with( 'f' ) ? float_boundaries( shape.bits )
			                                    : standard_boundaries( shape.bits );
			// Exercise the full arithmetic grid at default ordering and scope. Other
			// qualifiers reuse one warp of boundary pairs, retaining both guard values
			// and a successful CAS whose replacement differs from the comparand.
			std::vector<input> sample;
			sample.reserve( 32 );
			if ( cas )
			{
				sample.push_back( { 1, 1, 2, 0 } );
				sample.push_back( { 1, 1, 2, 1 } );
			}
			const auto pairs = ( 32 - sample.size() ) / 2;
			for ( std::size_t pair = 0; pair < pairs; ++pair )
			{
				const auto start
				    = 2 * ( pair * ( full.size() / 2 - 1 ) / ( pairs - 1 ) );
				sample.push_back( full[ start ] );
				sample.push_back( full[ start + 1 ] );
			}
			for ( const auto& space : atomic_spaces )
			{
				for ( const bool hinted : { false, true } )
				{
					if ( hinted && ( space.shared || cas ) )
					{
						continue;
					}
					const auto suffix = std::string( space.text ) + "."
					    + std::string( shape.operation )
					    + ( shape.no_flush() ? ".noftz" : "" )
					    + ( hinted ? ".L2::cache_hint." : "." )
					    + std::string( shape.type );
					const auto sources = "[" + std::string( space.base() )
					    + ( cas ? "], %b, %c" : "], %b" )
					    + ( hinted ? ", %policy" : "" );
					const auto returning = "%d, " + sources;
					for ( std::size_t order = 0; order < std::size( semantics );
					    ++order )
					{
						const auto sem = semantics[ order ];
						const bool reduce = !shape.returns_only()
						    && ( sem.empty() || sem == ".relaxed"
						        || sem == ".release" );
						for ( const auto scope : scopes )
						{
							const auto target = scope == ".cluster"
							    ? std::max( 90u, shape.target )
							    : shape.target;
							const auto spelling = std::string( sem )
							    + std::string( scope ) + suffix;
							const bool implicit = !hinted && sem.empty()
							    && scope.empty();
							const bool defaults = !hinted
							    && ( sem.empty() || sem == ".relaxed" )
							    && ( scope.empty() || scope == ".gpu" );
							const auto& boundaries
							    = defaults ? full : sample;
							const bool both = implicit
							    || ( defaults && !shape.no_flush()
							        && shape.type != "b16" );
							const bool old = hinted
							    ? ( order
							              == index
							                  % std::size( semantics )
							          || ( index + order ) % 2 == 0 )
							    : ( scope == ".cluster"
							          || ( index + order ) % 2 == 0 );
							const auto kind = shape.bits == 32
							    ? report::packed
							    : both || old ? report::old_value
							                  : report::memory;
							append( space, "atom" + spelling, shape,
							    returning, kind, hinted, target,
							    boundaries );
							if ( both && shape.bits != 32 )
							{
								append( space, "atom" + spelling,
								    shape, returning,
								    report::memory, hinted, target,
								    boundaries );
							}
							if ( implicit )
							{
								append( space, "atom" + spelling,
								    shape, "_, " + sources,
								    report::memory, hinted, target,
								    boundaries );
							}
							if ( reduce )
							{
								append( space, "red" + spelling,
								    shape, sources, report::memory,
								    hinted, target, boundaries );
							}
						}
					}
				}
			}
		}
		wide_atomics( result );
		wide_literals( result );
		vector_atomics( result );
		return result;
	}
}
