#include "families.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// Tensor instructions require uniform guards across the 8x2x2 warp.
		// Lane L combines records L and (L + 1) % 32 (a, b, c as 32-bit words,
		// low half first). Pool A takes words 0-2 of each, pool B words 3-5.
		constexpr std::size_t warp_size = 32;
		constexpr std::size_t warp_count = thread_count / warp_size;
		constexpr std::array<std::uint64_t, warp_count> warp_guards{
		    1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1 };

		enum class element : std::uint8_t
		{
			f16,
			bf16,
			tf32,
			f32,
			f64,
			e4m3,
			e5m2,
			e3m2,
			e2m3,
			e2m1,
			s8,
			u8,
			s4,
			u4,
			b1,
			s32,
			// .e2m1 packed eight per register (.kind::mxf4/.kind::mxf4nvf4, no padding).
			fp4,
		};

		unsigned element_bits( element type )
		{
			switch ( type )
			{
			case element::f16:
			case element::bf16:
				return 16;
			case element::tf32:
			case element::f32:
			case element::s32:
				return 32;
			case element::f64:
				return 64;
			case element::s4:
			case element::u4:
			case element::fp4:
				return 4;
			case element::b1:
				return 1;
			default:
				return 8;
			}
		}

		std::string_view element_name( element type )
		{
			constexpr std::string_view names[]{ ".f16", ".bf16", ".tf32", ".f32",
			    ".f64", ".e4m3", ".e5m2", ".e3m2", ".e2m3", ".e2m1", ".s8", ".u8",
			    ".s4", ".u4", ".b1", ".s32", ".e2m1" };
			return names[ static_cast<std::size_t>( type ) ];
		}

		bool is_integer( element type )
		{
			return type == element::s8 || type == element::u8 || type == element::s4
			    || type == element::u4 || type == element::b1;
		}

		std::uint64_t mix( std::uint64_t value )
		{
			value += 0x9e3779b97f4a7c15ull;
			value = ( value ^ ( value >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
			value = ( value ^ ( value >> 27 ) ) * 0x94d049bb133111ebull;
			return value ^ ( value >> 31 );
		}

		double minifloat(
		    std::uint32_t code, unsigned exponent_bits, unsigned mantissa_bits, int bias )
		{
			const auto mantissa = code & ( ( 1u << mantissa_bits ) - 1 );
			const auto exponent
			    = ( code >> mantissa_bits ) & ( ( 1u << exponent_bits ) - 1 );
			const bool negative
			    = ( ( code >> ( mantissa_bits + exponent_bits ) ) & 1 ) != 0;
			const auto scale = std::ldexp( 1.0, -static_cast<int>( mantissa_bits ) );
			const auto value = exponent == 0
			    ? std::ldexp( mantissa * scale, 1 - bias )
			    : std::ldexp(
			          1.0 + mantissa * scale, static_cast<int>( exponent ) - bias );
			return negative ? -value : value;
		}

		// Narrow formats occupy 8-bit containers.
		double element_value( element type, std::uint32_t code )
		{
			switch ( type )
			{
			case element::f16:
				return minifloat( code, 5, 10, 15 );
			case element::bf16:
				return std::bit_cast<float>( code << 16 );
			case element::tf32:
			case element::f32:
				return std::bit_cast<float>( code );
			case element::e4m3:
				return minifloat( code, 4, 3, 7 );
			case element::e5m2:
				return minifloat( code, 5, 2, 15 );
			case element::e3m2:
				return minifloat( code & 63, 3, 2, 3 );
			case element::e2m3:
				return minifloat( code & 63, 2, 3, 1 );
			case element::e2m1:
				return minifloat( ( code >> 2 ) & 15, 2, 1, 1 );
			case element::fp4:
				return minifloat( code & 15, 2, 1, 1 );
			case element::s8:
				return static_cast<std::int8_t>( code );
			case element::u8:
				return code & 0xff;
			case element::s4:
				return static_cast<double>(
				    static_cast<std::int64_t>( extend( code, 4, true ) ) );
			case element::u4:
				return code & 15;
			case element::b1:
				return code & 1;
			case element::s32:
				return static_cast<std::int32_t>( code );
			case element::f64:
				break;
			}
			return 0;
		}

		std::uint32_t half_bits( double value )
		{
			const std::uint32_t sign = std::signbit( value ) ? 0x8000u : 0u;
			const auto magnitude = std::fabs( value );
			if ( magnitude == 0 )
			{
				return sign;
			}
			int exponent = 0;
			std::frexp( magnitude, &exponent );
			exponent -= 1;
			if ( exponent < -14 )
			{
				const auto units = static_cast<std::uint32_t>(
				    std::nearbyint( std::ldexp( magnitude, 24 ) ) );
				return sign | units;
			}
			auto units = static_cast<std::uint32_t>(
			    std::nearbyint( std::ldexp( magnitude, 10 - exponent ) ) );
			if ( units == 2048 )
			{
				units = 1024;
				++exponent;
			}
			return sign | ( static_cast<std::uint32_t>( exponent + 15 ) << 10 )
			    | ( units - 1024 );
		}

		// Codes whose products and sums stay exact in every accumulator: small integers for
		// .f16/.bf16/.tf32 and {0, +-0.5, +-1, +-1.5, +-2} for the 8/6/4-bit formats.
		std::vector<std::uint32_t> element_codes( element type )
		{
			std::vector<std::uint32_t> result;
			switch ( type )
			{
			case element::f16:
				for ( int value = -3; value <= 3; ++value )
				{
					result.push_back( half_bits( value ) );
				}
				return result;
			case element::bf16:
			case element::tf32:
				for ( int value = -7; value <= 7; ++value )
				{
					const auto bits = std::bit_cast<std::uint32_t>(
					    static_cast<float>( value ) );
					result.push_back(
					    type == element::bf16 ? bits >> 16 : bits );
				}
				return result;
			default:
				break;
			}
			for ( std::uint32_t code = 0; code < ( type == element::fp4 ? 16u : 256u );
			    ++code )
			{
				if ( ( type == element::e3m2 || type == element::e2m3 )
				    && code >= 64 )
				{
					continue;
				}
				if ( type == element::e2m1 && ( code & 0xc3 ) != 0 )
				{
					continue;
				}
				const auto value = element_value( type, code );
				if ( std::fabs( value ) <= 2 && std::fmod( value * 2, 1.0 ) == 0
				    && !( value == 0 && code != 0 ) )
				{
					result.push_back( code );
				}
			}
			return result;
		}

		std::uint32_t packed_word( element type, std::uint64_t seed )
		{
			if ( is_integer( type ) )
			{
				return static_cast<std::uint32_t>( mix( seed ) );
			}
			const auto codes = element_codes( type );
			const auto bits = element_bits( type );
			std::uint32_t result = 0;
			for ( unsigned offset = 0; offset < 32; offset += bits )
			{
				result |= codes[ mix( seed + offset ) % codes.size() ] << offset;
			}
			return result;
		}

		std::uint32_t element_code( std::uint32_t word, element type, unsigned index )
		{
			const auto bits = element_bits( type );
			return bits == 32 ? word
			                  : ( word >> ( bits * index ) ) & ( ( 1u << bits ) - 1 );
		}

		std::int32_t field( std::uint32_t word, unsigned position, unsigned width = 5 )
		{
			return static_cast<std::int32_t>(
			    extend( word >> position, width, true ) & 0xffffffffu );
		}

		std::uint64_t fold( std::uint64_t accumulator, std::uint64_t value )
		{
			return std::rotl( accumulator, 13 ) ^ value;
		}

		void write_fold( std::ostream& out, std::string_view value )
		{
			out << "\tshl.b64 %kstep, %kacc, 13;\n\tshr.b64 %kacc, %kacc, 51;\n"
			    << "\tor.b64 %kacc, %kacc, %kstep;\n\txor.b64 %kacc, %kacc, " << value
			    << ";\n";
		}

		std::uint32_t initial32( std::size_t index )
		{
			return static_cast<std::uint32_t>( 0x9e3779b9u * ( index + 1 ) );
		}

		std::uint64_t initial64( std::size_t index )
		{
			return mix( index + 77 );
		}

		constexpr std::string_view lane_declarations
		    = "\t.reg .b32 %kl, %kt, %ku, %kv, %kmeta, %kq, %kstride, %kwin32, %kaddr32;\n"
		      "\t.reg .b32 %ka<6>, %kb<6>, %kfc<8>, %kfd<8>, %kwa<8>, %kwb<8>, %kwc<8>, "
		      "%kwd<8>;\n"
		      "\t.reg .b64 %kna, %knb, %knc, %kacc, %kbits, %kstep, %ktable, %kwbase, "
		      "%kwin, %kgen, %kaddr;\n"
		      "\t.reg .b64 %kga<8>, %kgb<4>, %kgc<4>, %kgd<4>;\n"
		      "\t.reg .f32 %ks;\n\t.reg .f16 %kh0, %kh1;\n\t.reg .f64 %ke;\n"
		      "\t.reg .b32 %ksa, %ksb;\n\t.reg .b16 %ksel<4>;\n"
		      "\t.reg .pred %klast, %kp;\n";

		void write_lane_words( std::ostream& out )
		{
			out << "\tand.b32 %kl, %index, 31;\n\tsetp.eq.u32 %klast, %kl, 31;\n"
			    << "\tselp.s64 %kstep, -992, 32, %klast;\n\tadd.s64 %kbits, %in, "
			       "%kstep;\n"
			    << "\tld.global.u64 %kna, [%kbits];\n\tld.global.u64 %knb, "
			       "[%kbits+8];\n"
			    << "\tld.global.u64 %knc, [%kbits+16];\n"
			    << "\tmov.b64 {%ka0, %ka1}, %raw_a;\n\tmov.b64 {%ka2, %kb0}, %raw_b;\n"
			    << "\tmov.b64 {%kb1, %kb2}, %raw_c;\n\tmov.b64 {%ka3, %ka4}, %kna;\n"
			    << "\tmov.b64 {%ka5, %kb3}, %knb;\n\tmov.b64 {%kb4, %kb5}, %knc;\n";
		}

		struct lane_pools
		{
			std::array<std::uint32_t, 6> a{};
			std::array<std::uint32_t, 6> b{};
		};

		std::array<std::uint32_t, 6> record_words( const input& values )
		{
			return { static_cast<std::uint32_t>( values.a ),
			    static_cast<std::uint32_t>( values.a >> 32 ),
			    static_cast<std::uint32_t>( values.b ),
			    static_cast<std::uint32_t>( values.b >> 32 ),
			    static_cast<std::uint32_t>( values.c ),
			    static_cast<std::uint32_t>( values.c >> 32 ) };
		}

		lane_pools pools( std::span<const input> warp, std::size_t lane )
		{
			const auto own = record_words( warp[ lane ] );
			const auto next = record_words( warp[ ( lane + 1 ) % warp_size ] );
			return { { own[ 0 ], own[ 1 ], own[ 2 ], next[ 0 ], next[ 1 ], next[ 2 ] },
			    { own[ 3 ], own[ 4 ], own[ 5 ], next[ 3 ], next[ 4 ], next[ 5 ] } };
		}

		input make_record( const std::array<std::uint32_t, 6>& words, std::size_t thread )
		{
			const auto pack = []( std::uint32_t low, std::uint32_t high )
			{ return low | ( std::uint64_t{ high } << 32 ); };
			return { pack( words[ 0 ], words[ 1 ] ), pack( words[ 2 ], words[ 3 ] ),
			    pack( words[ 4 ], words[ 5 ] ), warp_guards[ thread / warp_size ] };
		}

		bool warp_active( std::size_t warp, unsigned guard_mode )
		{
			return guard_mode == 0
			    || ( guard_mode == 1 ? warp_guards[ warp ] != 0
			                         : warp_guards[ warp ] == 0 );
		}

		using warp_function = std::function<std::array<std::uint64_t, warp_size>(
		    std::span<const input> warp, bool active )>;

		reference_function warp_reference( warp_function compute )
		{
			return [ compute = std::move( compute ) ]( const form&,
			           std::span<const input> inputs, std::size_t thread,
			           unsigned guard_mode ) -> std::uint64_t
			{
				const auto warp = thread / warp_size;
				const auto results
				    = compute( inputs.subspan( warp * warp_size, warp_size ),
				        warp_active( warp, guard_mode ) );
				return results[ thread % warp_size ];
			};
		}

		form& add_form( std::vector<form>& result, std::string spelling,
		    std::string_view operands, unsigned target, char variant )
		{
			auto& item = result.emplace_back( make_form(
			    std::move( spelling ), make_scalar( 'u', 64 ), operands, 64 ) );
			item.declarations = std::string( lane_declarations );
			item.target = std::max( 80u, target );
			item.target_variant = variant;
			return item;
		}

		std::string register_list( std::string_view name, std::size_t count )
		{
			std::string result = "{";
			for ( std::size_t index = 0; index < count; ++index )
			{
				result += index == 0 ? "" : ", ";
				result += name;
				result += std::to_string( index );
			}
			return result + "}";
		}

		// mma: PTX ISA 9.7.16.5 fragments (dense) and 9.7.16.6 (sparse).
		struct mma_spec
		{
			std::string spelling;
			unsigned m{};
			unsigned n{};
			unsigned k{};
			element a{};
			element b{};
			element c{};
			element d{};
			unsigned a_registers{};
			unsigned b_registers{};
			unsigned c_registers{};
			unsigned d_registers{};
			bool quad{};
			bool a_row{ true };
			bool b_row{};
			bool satfinite{};
			unsigned bit_operation{};
			unsigned rounding{};
			unsigned sparsity{};
			unsigned selector{};
			// PTX ISA 9.7.16.3: scale_vector counts K chunks (0 without .block_scale).
			// Selector order: byte-id-a, thread-id-a, byte-id-b, thread-id-b.
			unsigned scale_vector{};
			bool ue4m3_scales{};
			std::array<unsigned, 4> scale_selectors{};
			bool selector_registers{};
			unsigned target{ 80 };
			char variant{};
		};

		struct position
		{
			unsigned row{};
			unsigned column{};
		};

		// Dense fragments: `per` elements per register; register r and element j.
		position dense_a( unsigned lane, unsigned r, unsigned j, unsigned per )
		{
			const auto group = lane >> 2;
			const auto thread = lane & 3;
			return { group + 8 * ( r % 2 ), per * thread + j + 4 * per * ( r / 2 ) };
		}

		position dense_b( unsigned lane, unsigned r, unsigned j, unsigned per )
		{
			return { per * ( lane & 3 ) + j + 4 * per * r, lane >> 2 };
		}

		position dense_c( unsigned lane, unsigned index )
		{
			return {
			    ( lane >> 2 ) + 8 * ( index / 2 ), 2 * ( lane & 3 ) + ( index & 1 ) };
		}

		// m8n8k4 .f16 computes four products; quad q holds lanes 4q..4q+3 and 16+4q..16+4q+3.
		position quad_a( unsigned lane, unsigned index, bool row_major )
		{
			const auto high = lane >= 16 ? 4u : 0u;
			return row_major ? position{ lane % 4 + high, index }
			                 : position{ index % 4 + high, lane % 4 };
		}

		position quad_b( unsigned lane, unsigned index, bool row_major )
		{
			const auto high = lane >= 16 ? 4u : 0u;
			return row_major ? position{ lane % 4, index + high }
			                 : position{ index, lane % 4 + high };
		}

		position quad_c( unsigned lane, unsigned index, bool half )
		{
			const auto high = lane >= 16 ? 4u : 0u;
			if ( half )
			{
				return { lane % 4 + high, index };
			}
			return { ( lane & 1 ) + ( index & 2 ) + high,
			    ( index & 4 ) + ( lane & 2 ) + ( index & 1 ) };
		}

		unsigned c_position( unsigned index )
		{
			return ( 5 * index ) % 27;
		}

		std::uint32_t c_source( const lane_pools& pool, unsigned index )
		{
			return pool.a[ index % 6 ] ^ pool.b[ ( index + 1 ) % 6 ];
		}

		std::uint32_t integer_accumulator( std::uint32_t source, unsigned index )
		{
			switch ( index % 4 )
			{
			case 1:
				return ( source & 0xfffffu ) | 0x7ff00000u;
			case 3:
				return ( source & 0xfffffu ) | 0x80000000u;
			default:
				return source;
			}
		}

		// The C register value: .f32 and .f16 halves are small integers plus 0.5, .s32 lies
		// near the saturation bounds for odd registers.
		std::uint32_t c_register( element type, const lane_pools& pool, unsigned index )
		{
			const auto source = c_source( pool, index );
			const auto position = c_position( index );
			switch ( type )
			{
			case element::f32:
				return std::bit_cast<std::uint32_t>(
				    static_cast<float>( field( source, position ) + 0.5 ) );
			case element::f16:
				return half_bits( field( source, position ) + 0.5 )
				    | ( half_bits( field( source, ( position + 13 ) % 27 ) + 0.5 )
				        << 16 );
			default:
				return integer_accumulator( source, index );
			}
		}

		void write_c_register( std::ostream& out, element type, unsigned index )
		{
			const auto position = c_position( index );
			out << "\txor.b32 %kt, %ka" << index % 6 << ", %kb" << ( index + 1 ) % 6
			    << ";\n";
			switch ( type )
			{
			case element::f32:
				out << "\tbfe.s32 %ku, %kt, " << position
				    << ", 5;\n\tcvt.rn.f32.s32 %ks, %ku;\n"
				    << "\tadd.rn.f32 %ks, %ks, 0f3F000000;\n\tmov.b32 %kfc" << index
				    << ", %ks;\n";
				return;
			case element::f16:
				for ( const auto& [ offset, half ] :
				    { std::pair{ position, "%kh0" },
				        std::pair{ ( position + 13 ) % 27, "%kh1" } } )
				{
					out << "\tbfe.s32 %ku, %kt, " << offset
					    << ", 5;\n\tcvt.rn.f32.s32 %ks, %ku;\n"
					    << "\tadd.rn.f32 %ks, %ks, "
					       "0f3F000000;\n\tcvt.rn.f16.f32 "
					    << half << ", %ks;\n";
				}
				out << "\tmov.b32 %kfc" << index << ", {%kh0, %kh1};\n";
				return;
			default:
				break;
			}
			switch ( index % 4 )
			{
			case 1:
				out << "\tand.b32 %kt, %kt, 1048575;\n\tor.b32 %kt, %kt, "
				       "2146435072;\n";
				break;
			case 3:
				out << "\tand.b32 %kt, %kt, 1048575;\n\tor.b32 %kt, %kt, "
				       "2147483648;\n";
				break;
			default:
				break;
			}
			out << "\tmov.b32 %kfc" << index << ", %kt;\n";
		}

		// PTX ISA 9.7.16.6.1: the first six nibbles encode ordered pairs, the rest
		// swapped pairs for .sp. Avoid swapped pairs for .bf16/.e4m3/.e5m2:
		// sm_120 places them differently from the ISA. .tf32 uses 0b0100 and 0b1110.
		constexpr std::array<std::uint32_t, 12> metadata_nibbles{
		    0x4, 0x8, 0x9, 0xc, 0xd, 0xe, 0x1, 0x2, 0x6, 0x3, 0x7, 0xb };

		std::uint64_t metadata_table()
		{
			std::uint64_t result = 0;
			for ( std::size_t index = 0; index < metadata_nibbles.size(); ++index )
			{
				result |= std::uint64_t{ metadata_nibbles[ index ] }
				    << ( 4 * index );
			}
			return result;
		}

		unsigned metadata_choices( const mma_spec& spec )
		{
			const bool swapped = spec.sparsity == 1 && spec.a != element::bf16
			    && spec.a != element::e4m3 && spec.a != element::e5m2;
			return swapped ? 12u : 6u;
		}

		std::uint32_t metadata( const mma_spec& spec, const lane_pools& pool )
		{
			const auto source = pool.a[ 0 ] ^ pool.b[ 1 ];
			std::uint32_t result = 0;
			for ( unsigned nibble = 0; nibble < 8; ++nibble )
			{
				std::uint32_t value = 0;
				if ( spec.a == element::tf32 )
				{
					value = ( ( source >> nibble ) & 1 ) != 0 ? 0xe : 0x4;
				}
				else
				{
					value = metadata_nibbles[ ( ( source >> ( 4 * nibble ) )
					                              & 15 )
					    % metadata_choices( spec ) ];
				}
				result |= value << ( 4 * nibble );
			}
			return result;
		}

		void write_metadata( std::ostream& out, const mma_spec& spec )
		{
			out << "\txor.b32 %kt, %ka0, %kb1;\n\tmov.b32 %kmeta, 0;\n"
			    << "\tmov.b64 %ktable, " << metadata_table() << ";\n";
			for ( unsigned nibble = 0; nibble < 8; ++nibble )
			{
				if ( spec.a == element::tf32 )
				{
					out << "\tbfe.u32 %ku, %kt, " << nibble
					    << ", 1;\n\tsetp.ne.u32 %kp, %ku, 0;\n"
					    << "\tselp.b32 %ku, 14, 4, %kp;\n";
				}
				else
				{
					out << "\tbfe.u32 %ku, %kt, " << 4 * nibble
					    << ", 4;\n\trem.u32 %ku, %ku, "
					    << metadata_choices( spec )
					    << ";\n\tshl.b32 %ku, %ku, 2;\n\tshr.b64 %kbits, "
					       "%ktable, %ku;\n"
					    << "\tcvt.u32.u64 %ku, %kbits;\n\tand.b32 %ku, %ku, "
					       "15;\n";
				}
				out << "\tshl.b32 %ku, %ku, " << 4 * nibble
				    << ";\n\tor.b32 %kmeta, %kmeta, %ku;\n";
			}
		}

		// Lane and bit offset from the PTX ISA 9.7.16.6.2 metadata diagrams.
		std::pair<unsigned, unsigned> metadata_location(
		    const mma_spec& spec, unsigned row, unsigned chunk, unsigned chunks )
		{
			const auto group = row % 8;
			const auto half = row / 8;
			const auto selector = spec.selector;
			if ( chunks == 4 )
			{
				return { 4 * group + selector, 16 * half + 4 * chunk };
			}
			if ( chunks == 16 )
			{
				return { 4 * group + 2 * ( chunk / 8 ) + half, 4 * ( chunk % 8 ) };
			}
			if ( is_integer( spec.a ) )
			{
				return { 4 * group + 2 * selector + half, 4 * chunk };
			}
			return {
			    4 * group + 2 * selector + chunk / 4, 16 * half + 4 * ( chunk % 4 ) };
		}

		// Block-scale data (PTX ISA 9.7.16.3): scale-a-data is %ka1 ^ %kb2 and scale-b-data
		// %ka2 ^ %kb0; byte j holds the power of two 2^(v - 3), v = byte % 7, as .ue8m0
		// (124 + v) or .ue4m3 ((4 + v) << 3), so every scaled product and sum stays exact.
		std::uint32_t scale_source( const lane_pools& pool, unsigned side )
		{
			return side == 0 ? pool.a[ 1 ] ^ pool.b[ 2 ] : pool.a[ 2 ] ^ pool.b[ 0 ];
		}

		double scale_value( std::uint32_t source, unsigned byte )
		{
			const auto v = static_cast<int>( ( ( source >> ( 8 * byte ) ) & 255 ) % 7 );
			return std::ldexp( 1.0, v - 3 );
		}

		void write_scales( std::ostream& out, const mma_spec& spec )
		{
			for ( unsigned side = 0; side < 2; ++side )
			{
				const auto* target = side == 0 ? "%ksa" : "%ksb";
				out << "\txor.b32 %kt, %ka" << ( side == 0 ? 1 : 2 ) << ", %kb"
				    << ( side == 0 ? 2 : 0 ) << ";\n\tmov.b32 " << target
				    << ", 0;\n";
				for ( unsigned byte = 0; byte < 4; ++byte )
				{
					out << "\tbfe.u32 %ku, %kt, " << 8 * byte
					    << ", 8;\n\trem.u32 %ku, %ku, 7;\n\tadd.u32 %ku, %ku, "
					    << ( spec.ue4m3_scales ? 4 : 124 )
					    << ";\n\tshl.b32 %ku, %ku, "
					    << 8 * byte + ( spec.ue4m3_scales ? 3 : 0 )
					    << ";\n\tor.b32 " << target << ", " << target
					    << ", %ku;\n";
				}
			}
			if ( spec.selector_registers )
			{
				for ( unsigned index = 0; index < 4; ++index )
				{
					out << "\tmov.b16 %ksel" << index << ", "
					    << spec.scale_selectors[ index ] << ";\n";
				}
			}
		}

		std::string scale_operands( const mma_spec& spec )
		{
			const auto selector = [ & ]( unsigned index )
			{
				return spec.selector_registers
				    ? "%ksel" + std::to_string( index )
				    : std::to_string( spec.scale_selectors[ index ] );
			};
			return ", %ksa, {" + selector( 0 ) + ", " + selector( 1 ) + "}, %ksb, {"
			    + selector( 2 ) + ", " + selector( 3 ) + "}";
		}

		struct matrices
		{
			unsigned m{};
			unsigned n{};
			unsigned k{};
			std::vector<double> a{};
			std::vector<double> b{};
			std::vector<double> c{};
			std::vector<std::int64_t> exact_c{};
			std::vector<std::int64_t> exact_a{};
			std::vector<std::int64_t> exact_b{};
			// SF_A per row and SF_B per column for each of the scale_vector K chunks.
			std::vector<double> scale_a{};
			std::vector<double> scale_b{};
		};

		std::uint32_t round_to( element type, double value )
		{
			if ( type == element::f16 )
			{
				return half_bits( value );
			}
			return std::bit_cast<std::uint32_t>( static_cast<float>( value ) );
		}

		std::uint32_t integer_result( std::int64_t value, bool satfinite )
		{
			if ( satfinite )
			{
				value = std::clamp<std::int64_t>( value,
				    std::numeric_limits<std::int32_t>::min(),
				    std::numeric_limits<std::int32_t>::max() );
			}
			return static_cast<std::uint32_t>( value );
		}

		// Round quarters / 4 to binary64; rounding 0 selects the default .rn.
		std::uint64_t round_quarters( std::int64_t quarters, unsigned rounding )
		{
			const bool negative = quarters < 0;
			auto magnitude
			    = static_cast<std::uint64_t>( negative ? -quarters : quarters );
			const auto length = static_cast<int>( std::bit_width( magnitude ) );
			if ( length > 53 )
			{
				const auto shift = length - 53;
				const auto low
				    = magnitude & ( ( std::uint64_t{ 1 } << shift ) - 1 );
				auto kept = magnitude >> shift;
				const auto half = std::uint64_t{ 1 } << ( shift - 1 );
				bool up = false;
				switch ( rounding )
				{
				case 0:
				case 1:
					up = low > half || ( low == half && ( kept & 1 ) != 0 );
					break;
				case 2:
					break;
				case 3:
					up = negative && low != 0;
					break;
				case 4:
					up = !negative && low != 0;
					break;
				}
				kept += up ? 1 : 0;
				magnitude = kept << shift;
			}
			const auto value = static_cast<double>( magnitude ) * 0.25;
			return std::bit_cast<std::uint64_t>( negative ? -value : value );
		}

		// The value of D[i][j] = sum (A[i][k] SF_A[i][k / chunk]) (B[k][j] SF_B[j][k / chunk])
		// + C[i][j] in the D element encoding (SF_A = SF_B = 1 without block scaling).
		std::uint64_t product_element(
		    const mma_spec& spec, const matrices& values, unsigned row, unsigned column )
		{
			if ( spec.d == element::f64 )
			{
				auto quarters = values.exact_c[ row * values.n + column ];
				for ( unsigned index = 0; index < values.k; ++index )
				{
					quarters += values.exact_a[ row * values.k + index ]
					    * values.exact_b[ index * values.n + column ];
				}
				return round_quarters( quarters, spec.rounding );
			}
			if ( spec.bit_operation != 0 )
			{
				std::int64_t sum = static_cast<std::int64_t>(
				    values.c[ row * values.n + column ] );
				for ( unsigned index = 0; index < values.k; ++index )
				{
					const auto left = values.a[ row * values.k + index ] != 0;
					const auto right
					    = values.b[ index * values.n + column ] != 0;
					sum += spec.bit_operation == 1 ? ( left != right )
					                               : ( left && right );
				}
				return integer_result( sum, false );
			}
			double sum = values.c[ row * values.n + column ];
			for ( unsigned index = 0; index < values.k; ++index )
			{
				auto product = values.a[ row * values.k + index ]
				    * values.b[ index * values.n + column ];
				if ( spec.scale_vector != 0 )
				{
					const auto chunk = index / ( values.k / spec.scale_vector );
					product *= values.scale_a[ row * spec.scale_vector + chunk ]
					    * values.scale_b[ column * spec.scale_vector + chunk ];
				}
				sum += product;
			}
			if ( spec.d == element::s32 )
			{
				return integer_result(
				    static_cast<std::int64_t>( sum ), spec.satfinite );
			}
			return round_to( spec.d, sum );
		}

		unsigned per_register( element type )
		{
			return std::max( 1u, 32 / element_bits( type ) );
		}

		// f64 multiplicands and accumulators come from 5-bit fields of the lane's own words:
		// A register j from A word j % 3 at bit 5 (j / 3) (value / 4), B register j from B
		// word j % 3, C register j from A word j % 3 at bit 15 + 5 (j / 3) as (2v + 1) 2^52.
		std::int32_t double_a( const lane_pools& pool, unsigned index )
		{
			return field( pool.a[ index % 3 ], 5 * ( index / 3 ) );
		}

		std::int32_t double_b( const lane_pools& pool, unsigned index )
		{
			return field( pool.b[ index % 3 ], 5 * ( index / 3 ) );
		}

		std::int32_t double_c( const lane_pools& pool, unsigned index )
		{
			return 2 * field( pool.a[ index % 3 ], 15 + 5 * ( index / 3 ) ) + 1;
		}

		matrices mma_matrices(
		    const mma_spec& spec, std::span<const input> warp, unsigned quad_index )
		{
			matrices values{ spec.m, spec.n, spec.k };
			const auto area_a = spec.m * spec.k;
			values.a.assign( area_a, 0 );
			values.b.assign( spec.k * spec.n, 0 );
			values.c.assign( spec.m * spec.n, 0 );
			values.exact_a.assign( area_a, 0 );
			values.exact_b.assign( spec.k * spec.n, 0 );
			values.exact_c.assign( spec.m * spec.n, 0 );
			// SF_A of row i: lane 4 (i % 8) + 2 thread-id-a + i / 8; SF_B of column j: lane
			// 4 j + thread-id-b; chunk c reads byte byte-id + c (PTX ISA 9.7.16.3, measured on
			// sm_120a).
			const auto& selectors = spec.scale_selectors;
			for ( unsigned row = 0; row < spec.m && spec.scale_vector != 0; ++row )
			{
				const auto source = scale_source(
				    pools( warp, 4 * ( row % 8 ) + 2 * selectors[ 1 ] + row / 8 ),
				    0 );
				for ( unsigned chunk = 0; chunk < spec.scale_vector; ++chunk )
				{
					values.scale_a.push_back(
					    scale_value( source, selectors[ 0 ] + chunk ) );
				}
			}
			for ( unsigned column = 0; column < spec.n && spec.scale_vector != 0;
			    ++column )
			{
				const auto source
				    = scale_source( pools( warp, 4 * column + selectors[ 3 ] ), 1 );
				for ( unsigned chunk = 0; chunk < spec.scale_vector; ++chunk )
				{
					values.scale_b.push_back(
					    scale_value( source, selectors[ 2 ] + chunk ) );
				}
			}
			const auto sparse_k = spec.sparsity != 0 ? spec.k / 2 : spec.k;
			std::vector<double> packed( spec.m * sparse_k, 0 );
			for ( unsigned lane = 0; lane < warp_size; ++lane )
			{
				if ( spec.quad && ( lane % 16 ) / 4 != quad_index )
				{
					continue;
				}
				const auto pool = pools( warp, lane );
				if ( spec.d == element::f64 )
				{
					for ( unsigned r = 0; r < spec.a_registers; ++r )
					{
						const auto at = dense_a( lane, r, 0, 1 );
						values.exact_a[ at.row * spec.k + at.column ]
						    = double_a( pool, r );
					}
					for ( unsigned r = 0; r < spec.b_registers; ++r )
					{
						const auto at = dense_b( lane, r, 0, 1 );
						values.exact_b[ at.row * spec.n + at.column ]
						    = double_b( pool, r );
					}
					for ( unsigned r = 0; r < spec.c_registers; ++r )
					{
						const auto at = dense_c( lane, r );
						values.exact_c[ at.row * spec.n + at.column ]
						    = std::int64_t{ double_c( pool, r ) } << 54;
					}
					continue;
				}
				const auto per_a = per_register( spec.a );
				const auto per_b = per_register( spec.b );
				for ( unsigned r = 0; r < spec.a_registers; ++r )
				{
					for ( unsigned j = 0; j < per_a; ++j )
					{
						const auto at = spec.quad
						    ? quad_a( lane, r * per_a + j, spec.a_row )
						    : dense_a( lane, r, j, per_a );
						const auto value = element_value( spec.a,
						    element_code( pool.a[ r ], spec.a, j ) );
						if ( spec.sparsity != 0 )
						{
							packed[ at.row * sparse_k + at.column ]
							    = value;
						}
						else
						{
							values.a[ at.row * spec.k + at.column ]
							    = value;
						}
					}
				}
				for ( unsigned r = 0; r < spec.b_registers; ++r )
				{
					for ( unsigned j = 0; j < per_b; ++j )
					{
						const auto at = spec.quad
						    ? quad_b( lane, r * per_b + j, spec.b_row )
						    : dense_b( lane, r, j, per_b );
						values.b[ at.row * spec.n + at.column ]
						    = element_value( spec.b,
						        element_code( pool.b[ r ], spec.b, j ) );
					}
				}
				const auto half = spec.c == element::f16;
				for ( unsigned r = 0; r < spec.c_registers; ++r )
				{
					const auto bits = c_register( spec.c, pool, r );
					for ( unsigned j = 0; j < ( half ? 2u : 1u ); ++j )
					{
						const auto index = half ? 2 * r + j : r;
						const auto at = spec.quad
						    ? quad_c( lane, index, half )
						    : dense_c( lane, index );
						values.c[ at.row * spec.n + at.column ] = half
						    ? element_value( element::f16,
						          ( bits >> ( 16 * j ) ) & 0xffff )
						    : element_value( spec.c, bits );
					}
				}
			}
			if ( spec.sparsity == 0 )
			{
				return values;
			}
			const auto chunk = spec.a == element::tf32
			    ? 2u
			    : ( element_bits( spec.a ) == 4 ? 8u : 4u );
			const auto chunks = spec.k / chunk;
			for ( unsigned row = 0; row < spec.m; ++row )
			{
				for ( unsigned slot = 0; slot < sparse_k; ++slot )
				{
					const auto per_chunk = chunk / 2;
					const auto group = slot / per_chunk;
					const auto [ lane, bit ]
					    = metadata_location( spec, row, group, chunks );
					const auto nibble
					    = ( metadata( spec, pools( warp, lane ) ) >> bit ) & 15;
					unsigned column = 0;
					if ( spec.a == element::tf32 )
					{
						column = chunk * group + ( ( nibble & 3 ) >> 1 );
					}
					else if ( chunk == 8 )
					{
						const auto pair = ( slot % 4 ) / 2;
						column = chunk * group
						    + 2 * ( ( nibble >> ( 2 * pair ) ) & 3 )
						    + slot % 2;
					}
					else
					{
						column = chunk * group
						    + ( ( nibble >> ( 2 * ( slot % 2 ) ) ) & 3 );
					}
					values.a[ row * spec.k + column ]
					    = packed[ row * sparse_k + slot ];
				}
			}
			return values;
		}

		std::array<std::uint64_t, warp_size> mma_results(
		    const mma_spec& spec, std::span<const input> warp, bool active )
		{
			const bool wide = spec.d == element::f64;
			std::array<std::vector<std::uint64_t>, warp_size> registers;
			for ( auto& lane : registers )
			{
				lane.resize( spec.d_registers );
				for ( std::size_t index = 0; index < lane.size(); ++index )
				{
					lane[ index ]
					    = wide ? initial64( index ) : initial32( index );
				}
			}
			if ( active )
			{
				const auto half = spec.d == element::f16;
				for ( unsigned quad = 0; quad < ( spec.quad ? 4u : 1u ); ++quad )
				{
					const auto values = mma_matrices( spec, warp, quad );
					for ( unsigned lane = 0; lane < warp_size; ++lane )
					{
						if ( spec.quad && ( lane % 16 ) / 4 != quad )
						{
							continue;
						}
						for ( unsigned r = 0; r < spec.d_registers; ++r )
						{
							std::uint64_t bits = 0;
							for ( unsigned j = 0;
							    j < ( half ? 2u : 1u ); ++j )
							{
								const auto index
								    = half ? 2 * r + j : r;
								const auto at = spec.quad
								    ? quad_c( lane, index, half )
								    : dense_c( lane, index );
								bits |= product_element( spec,
								            values, at.row,
								            at.column )
								    << ( 16 * j );
							}
							registers[ lane ][ r ] = bits;
						}
					}
				}
			}
			std::array<std::uint64_t, warp_size> result{};
			for ( unsigned lane = 0; lane < warp_size; ++lane )
			{
				std::uint64_t accumulator = 0;
				for ( const auto value : registers[ lane ] )
				{
					accumulator = fold( accumulator, value );
				}
				result[ lane ] = accumulator;
			}
			return result;
		}

		std::vector<input> mma_inputs( const mma_spec& spec, std::uint64_t seed )
		{
			std::vector<input> result;
			result.reserve( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				const auto lane = static_cast<unsigned>( thread % warp_size );
				std::array<std::uint32_t, 6> words{};
				for ( unsigned index = 0; index < 6; ++index )
				{
					const auto key = mix( seed * 1000003 + thread * 8 + index );
					words[ index ] = index < 3 && spec.d != element::f64
					    ? packed_word( spec.a, key )
					    : ( spec.d != element::f64
					              ? packed_word( spec.b, key )
					              : static_cast<std::uint32_t>( key ) );
				}
				if ( spec.d == element::f64 )
				{
					// One nonzero product per D element: A[i][k] != 0 only for k = i % K.
					for ( unsigned r = 0; r < spec.a_registers; ++r )
					{
						const auto at = dense_a( lane, r, 0, 1 );
						auto& word = words[ r % 3 ];
						const auto shift = 5 * ( r / 3 );
						std::uint32_t value = 0;
						if ( at.column == at.row % spec.k )
						{
							value = static_cast<std::uint32_t>(
							            mix( seed + thread * 31 + r )
							            % 31 )
							    + 1;
						}
						word = ( word & ~( 31u << shift ) )
						    | ( ( value & 31 ) << shift );
					}
				}
				result.push_back( make_record( words, thread ) );
			}
			return result;
		}

		void add_mma( std::vector<form>& result, mma_spec spec )
		{
			const bool wide = spec.d == element::f64;
			std::ostringstream operands;
			if ( wide )
			{
				operands << register_list( "%kgd", spec.d_registers ) << ", "
				         << register_list( "%kga", spec.a_registers ) << ", "
				         << register_list( "%kgb", spec.b_registers ) << ", "
				         << register_list( "%kgc", spec.c_registers );
			}
			else
			{
				operands << register_list( "%kfd", spec.d_registers ) << ", "
				         << register_list( "%ka", spec.a_registers ) << ", "
				         << register_list( "%kb", spec.b_registers ) << ", "
				         << register_list( "%kfc", spec.c_registers );
			}
			if ( spec.sparsity != 0 )
			{
				operands << ", %kmeta, " << spec.selector;
			}
			if ( spec.scale_vector != 0 )
			{
				operands << scale_operands( spec );
			}
			auto& item = add_form(
			    result, spec.spelling, operands.str(), spec.target, spec.variant );
			item.boundaries = mma_inputs( spec, result.size() );
			item.body = [ spec, wide ]( const form& probe, std::ostream& out )
			{
				write_lane_words( out );
				for ( unsigned r = 0; r < spec.c_registers; ++r )
				{
					if ( wide )
					{
						out << "\tbfe.s32 %kt, %ka" << r % 3 << ", "
						    << 15 + 5 * ( r / 3 )
						    << ", 5;\n\tmad.lo.s32 %kt, %kt, 2, "
						       "1;\n\tcvt.rn.f64.s32 %ke, %kt;\n"
						    << "\tmul.rn.f64 %ke, %ke, "
						       "0d4330000000000000;\n\tmov.b64 %kgc"
						    << r << ", %ke;\n";
					}
					else
					{
						write_c_register( out, spec.c, r );
					}
				}
				if ( wide )
				{
					for ( unsigned r = 0; r < spec.a_registers; ++r )
					{
						out << "\tbfe.s32 %kt, %ka" << r % 3 << ", "
						    << 5 * ( r / 3 )
						    << ", 5;\n\tcvt.rn.f64.s32 %ke, %kt;\n"
						    << "\tmul.rn.f64 %ke, %ke, "
						       "0d3FD0000000000000;\n\tmov.b64 %kga"
						    << r << ", %ke;\n";
					}
					for ( unsigned r = 0; r < spec.b_registers; ++r )
					{
						out << "\tbfe.s32 %kt, %kb" << r % 3 << ", "
						    << 5 * ( r / 3 )
						    << ", 5;\n\tcvt.rn.f64.s32 %ke, "
						       "%kt;\n\tmov.b64 %kgb"
						    << r << ", %ke;\n";
					}
				}
				for ( unsigned r = 0; r < spec.d_registers; ++r )
				{
					if ( wide )
					{
						out << "\tmov.b64 %kgd" << r << ", "
						    << initial64( r ) << ";\n";
					}
					else
					{
						out << "\tmov.b32 %kfd" << r << ", "
						    << initial32( r ) << ";\n";
					}
				}
				if ( spec.sparsity != 0 )
				{
					write_metadata( out, spec );
				}
				if ( spec.scale_vector != 0 )
				{
					write_scales( out, spec );
				}
				write_dispatch( out, probe.instruction );
				out << "done:\n\tmov.b64 %kacc, 0;\n";
				for ( unsigned r = 0; r < spec.d_registers; ++r )
				{
					if ( wide )
					{
						write_fold( out, "%kgd" + std::to_string( r ) );
					}
					else
					{
						out << "\tcvt.u64.u32 %kbits, %kfd" << r << ";\n";
						write_fold( out, "%kbits" );
					}
				}
				out << "\tst.global.u64 [%out], %kacc;\n";
			};
			item.reference
			    = warp_reference( [ spec ]( std::span<const input> warp, bool active )
			        { return mma_results( spec, warp, active ); } );
		}

		std::string type_suffix( std::initializer_list<element> types )
		{
			std::string result;
			for ( const auto type : types )
			{
				result += element_name( type );
			}
			return result;
		}

		std::string shape_name( unsigned m, unsigned n, unsigned k )
		{
			return ".m" + std::to_string( m ) + "n" + std::to_string( n ) + "k"
			    + std::to_string( k );
		}

		unsigned accumulator_registers( element type, unsigned singles )
		{
			return type == element::f16 ? singles / 2 : singles;
		}

		void add_dense_mma( std::vector<form>& result )
		{
			using enum element;
			for ( const bool a_row : { true, false } )
			{
				for ( const bool b_row : { true, false } )
				{
					for ( const auto& [ d, c ] : { std::pair{ f16, f16 },
					          std::pair{ f32, f16 }, std::pair{ f32, f32 } } )
					{
						mma_spec spec{ "mma.sync.aligned.m8n8k4"
						        + std::string( a_row ? ".row" : ".col" )
						        + ( b_row ? ".row" : ".col" )
						        + type_suffix( { d, f16, f16, c } ),
						    8, 8, 4, f16, f16, c, d, 2, 2,
						    accumulator_registers( c, 8 ),
						    accumulator_registers( d, 8 ) };
						spec.quad = true;
						spec.a_row = a_row;
						spec.b_row = b_row;
						add_mma( result, spec );
					}
				}
			}
			const auto row_column = []( unsigned m, unsigned k, std::string qualifiers,
			                            element d, element a, element b, element c )
			{
				return mma_spec{ "mma.sync.aligned" + shape_name( m, 8, k )
				        + ".row.col" + qualifiers + type_suffix( { d, a, b, c } ),
				    m, 8, k, a, b, c, d };
			};
			const auto counts = []( mma_spec spec, unsigned a, unsigned b )
			{
				spec.a_registers = a;
				spec.b_registers = b;
				spec.c_registers
				    = spec.m == 8 ? 2 : accumulator_registers( spec.c, 4 );
				spec.d_registers
				    = spec.m == 8 ? 2 : accumulator_registers( spec.d, 4 );
				return spec;
			};
			for ( const auto type : { f16, f32 } )
			{
				add_mma( result,
				    counts( row_column( 16, 8, "", type, f16, f16, type ), 2, 1 ) );
				add_mma( result,
				    counts(
				        row_column( 16, 16, "", type, f16, f16, type ), 4, 2 ) );
			}
			add_mma(
			    result, counts( row_column( 16, 4, "", f32, tf32, tf32, f32 ), 2, 1 ) );
			add_mma(
			    result, counts( row_column( 16, 8, "", f32, tf32, tf32, f32 ), 4, 2 ) );
			add_mma(
			    result, counts( row_column( 16, 8, "", f32, bf16, bf16, f32 ), 2, 1 ) );
			add_mma( result,
			    counts( row_column( 16, 16, "", f32, bf16, bf16, f32 ), 4, 2 ) );
			for ( const unsigned k : { 16u, 32u } )
			{
				for ( const auto a : { e4m3, e5m2 } )
				{
					for ( const auto b : { e4m3, e5m2 } )
					{
						for ( const auto type : { f16, f32 } )
						{
							auto spec = counts( row_column( 16, k, "",
							                        type, a, b, type ),
							    k == 32 ? 4 : 2, k == 32 ? 2 : 1 );
							spec.target = 89;
							add_mma( result, spec );
						}
					}
				}
			}
			for ( const auto a : { e4m3, e5m2, e3m2, e2m3, e2m1 } )
			{
				for ( const auto b : { e4m3, e5m2, e3m2, e2m3, e2m1 } )
				{
					for ( const auto type : { f16, f32 } )
					{
						auto spec
						    = counts( row_column( 16, 32, ".kind::f8f6f4",
						                  type, a, b, type ),
						        4, 2 );
						spec.target = 120;
						spec.variant = 'a';
						add_mma( result, spec );
					}
				}
			}
			struct double_shape
			{
				unsigned m;
				unsigned k;
				unsigned a;
				unsigned b;
				unsigned target;
			};
			constexpr std::string_view roundings[]{ "", ".rn", ".rz", ".rm", ".rp" };
			for ( const auto& [ m, k, a, b, target ] : { double_shape{ 8, 4, 1, 1, 80 },
			          double_shape{ 16, 4, 2, 1, 90 }, double_shape{ 16, 8, 4, 2, 90 },
			          double_shape{ 16, 16, 8, 4, 90 } } )
			{
				for ( unsigned rounding = 0; rounding < 5; ++rounding )
				{
					auto spec = counts(
					    row_column( m, k, "", f64, f64, f64, f64 ), a, b );
					spec.spelling += roundings[ rounding ];
					spec.rounding = rounding;
					spec.target = target;
					add_mma( result, spec );
				}
			}
			struct integer_shape
			{
				unsigned m;
				unsigned k;
				unsigned a;
				unsigned b;
			};
			const auto integers = [ & ]( std::initializer_list<integer_shape> shapes,
			                          std::initializer_list<element> types )
			{
				for ( const auto& [ m, k, a, b ] : shapes )
				{
					for ( const bool saturate : { false, true } )
					{
						for ( const auto left : types )
						{
							for ( const auto right : types )
							{
								auto spec = counts(
								    row_column( m, k,
								        saturate ? ".satfinite"
								                 : "",
								        s32, left, right, s32 ),
								    a, b );
								spec.satfinite = saturate;
								add_mma( result, spec );
							}
						}
					}
				}
			};
			integers(
			    { { 8, 16, 1, 1 }, { 16, 16, 2, 1 }, { 16, 32, 4, 2 } }, { u8, s8 } );
			integers(
			    { { 8, 32, 1, 1 }, { 16, 32, 2, 1 }, { 16, 64, 4, 2 } }, { u4, s4 } );
			for ( const auto& [ m, k, a, b ] : { integer_shape{ 8, 128, 1, 1 },
			          integer_shape{ 16, 128, 2, 1 }, integer_shape{ 16, 256, 4, 2 } } )
			{
				for ( const unsigned operation : { 1u, 2u } )
				{
					auto spec = counts(
					    row_column( m, k, "", s32, b1, b1, s32 ), a, b );
					spec.spelling += operation == 1 ? ".xor.popc" : ".and.popc";
					spec.bit_operation = operation;
					add_mma( result, spec );
				}
			}
		}

		void add_sparse_mma( std::vector<form>& result )
		{
			using enum element;
			unsigned rotation = 0;
			const auto sparse = [ & ]( unsigned sparsity, unsigned k, std::string kind,
			                        element d, element a, element b, element c,
			                        unsigned registers, unsigned selectors )
			{
				mma_spec spec{
				    std::string(
				        sparsity == 1 ? "mma.sp" : "mma.sp::ordered_metadata" )
				        + ".sync.aligned" + shape_name( 16, 8, k ) + ".row.col"
				        + kind + type_suffix( { d, a, b, c } ),
				    16, 8, k, a, b, c, d, registers, registers,
				    accumulator_registers( c, 4 ), accumulator_registers( d, 4 ) };
				spec.sparsity = sparsity;
				spec.selector = rotation++ % selectors;
				return spec;
			};
			for ( const unsigned sparsity : { 1u, 2u } )
			{
				for ( const auto& [ k, registers, selectors ] :
				    { std::tuple{ 16u, 2u, 4u }, std::tuple{ 32u, 4u, 2u } } )
				{
					add_mma( result,
					    sparse( sparsity, k, "", f16, f16, f16, f16, registers,
					        selectors ) );
					add_mma( result,
					    sparse( sparsity, k, "", f32, f16, f16, f32, registers,
					        selectors ) );
					add_mma( result,
					    sparse( sparsity, k, "", f32, bf16, bf16, f32,
					        registers, selectors ) );
					add_mma( result,
					    sparse( sparsity, k / 2, "", f32, tf32, tf32, f32,
					        registers, selectors ) );
				}
				for ( const auto a : { e4m3, e5m2 } )
				{
					for ( const auto b : { e4m3, e5m2 } )
					{
						auto spec = sparse(
						    sparsity, 64, "", f32, a, b, f32, 4, 1 );
						spec.target = 89;
						add_mma( result, spec );
					}
				}
				for ( const auto& [ types, small_k ] :
				    { std::pair{ std::array{ u8, s8 }, 32u },
				        std::pair{ std::array{ u4, s4 }, 64u } } )
				{
					for ( const auto& [ k, registers, selectors ] :
					    { std::tuple{ small_k, 2u, 2u },
					        std::tuple{ small_k * 2, 4u, 1u } } )
					{
						for ( const bool saturate : { false, true } )
						{
							for ( const auto a : types )
							{
								for ( const auto b : types )
								{
									auto spec = sparse(
									    sparsity, k,
									    saturate ? ".satfinite"
									             : "",
									    s32, a, b, s32,
									    registers, selectors );
									spec.satfinite = saturate;
									add_mma( result, spec );
								}
							}
						}
					}
				}
			}
			for ( const auto a : { e4m3, e5m2 } )
			{
				for ( const auto b : { e4m3, e5m2 } )
				{
					auto spec = sparse( 2, 64, "", f16, a, b, f16, 4, 1 );
					spec.target = 120;
					spec.variant = 'a';
					add_mma( result, spec );
				}
			}
			for ( const auto a : { e4m3, e5m2, e3m2, e2m3, e2m1 } )
			{
				for ( const auto b : { e4m3, e5m2, e3m2, e2m3, e2m1 } )
				{
					for ( const auto type : { f16, f32 } )
					{
						auto spec = sparse( 2, 64, ".kind::f8f6f4", type, a,
						    b, type, 4, 1 );
						spec.target = 120;
						spec.variant = 'a';
						add_mma( result, spec );
					}
				}
			}
		}

		// ldmatrix/stmatrix/movmatrix (PTX ISA 9.7.16.5.15-17): eight 16-byte rows per
		// matrix; lane L's record (a, b) fills row slot L of a 512-byte shared window and
		// c selects the slot whose address the lane provides.
		constexpr std::string_view row_window = "\t.shared .align 16 .b8 kd_rows[512];\n";

		std::uint16_t row_element(
		    std::span<const input> warp, unsigned slot, unsigned column )
		{
			const auto& values = warp[ slot ];
			const auto word = column < 4 ? values.a : values.b;
			return static_cast<std::uint16_t>( word >> ( 16 * ( column % 4 ) ) );
		}

		unsigned row_slot( std::span<const input> warp, unsigned lane )
		{
			return static_cast<unsigned>( warp[ lane ].c & 31 );
		}

		std::string row_address( std::string_view space )
		{
			if ( space.empty() )
			{
				return "%kgen";
			}
			return space == ".shared" ? "%kwin" : "%kwin32";
		}

		void write_row_setup( std::ostream& out )
		{
			out << "\tand.b32 %kl, %index, 31;\n\tmov.u64 %kwin, kd_rows;\n"
			    << "\tmov.u32 %kwin32, kd_rows;\n\tcvt.u32.u64 %kt, %raw_c;\n"
			    << "\tand.b32 %kt, %kt, 31;\n\tshl.b32 %kt, %kt, 4;\n"
			    << "\tadd.u32 %kwin32, %kwin32, %kt;\n\tcvt.u64.u32 %kstep, %kt;\n"
			    << "\tadd.u64 %kwin, %kwin, %kstep;\n\tcvta.shared.u64 %kgen, %kwin;\n"
			    << "\tmov.u64 %kaddr, kd_rows;\n\tshl.b32 %kt, %kl, 4;\n"
			    << "\tcvt.u64.u32 %kstep, %kt;\n\tadd.u64 %kaddr, %kaddr, %kstep;\n";
		}

		std::vector<input> row_inputs( std::uint64_t seed, bool permutation )
		{
			std::vector<input> result;
			result.reserve( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				const auto lane = thread % warp_size;
				const auto warp = thread / warp_size;
				std::uint64_t slot = mix( seed + thread * 3 + 2 ) & 31;
				if ( permutation )
				{
					// A rotation and xor keep the slots of a warp distinct.
					slot = ( ( lane * 13 + warp * 7 + seed ) % 32 )
					    ^ ( warp % 4 );
				}
				result.push_back(
				    { mix( seed + thread * 3 ), mix( seed + thread * 3 + 1 ),
				        ( mix( seed + thread ) & ~std::uint64_t{ 31 } ) | slot,
				        warp_guards[ warp ] } );
			}
			return result;
		}

		void add_matrix_loads( std::vector<form>& result )
		{
			for ( const unsigned matrices : { 1u, 2u, 4u } )
			{
				for ( const bool transpose : { false, true } )
				{
					for ( const std::string_view space :
					    { "", ".shared", ".shared::cta" } )
					{
						const auto spelling = "ldmatrix.sync.aligned.m8n8.x"
						    + std::to_string( matrices )
						    + ( transpose ? ".trans" : "" )
						    + std::string( space ) + ".b16";
						auto& item = add_form( result, spelling,
						    register_list( "%kfd", matrices ) + ", ["
						        + row_address( space ) + "]",
						    75, 0 );
						item.declarations += row_window;
						item.boundaries
						    = row_inputs( result.size(), false );
						item.body = [ matrices ]( const form& probe,
						                std::ostream& out )
						{
							write_row_setup( out );
							out << "\tst.shared.u64 [%kaddr], "
							       "%raw_a;\n\tst.shared.u64 "
							       "[%kaddr+8], "
							       "%raw_b;\n\tbar.warp.sync -1;\n";
							for ( unsigned r = 0; r < matrices; ++r )
							{
								out << "\tmov.b32 %kfd" << r << ", "
								    << initial32( r ) << ";\n";
							}
							write_dispatch( out, probe.instruction );
							out << "done:\n\tmov.b64 %kacc, 0;\n";
							for ( unsigned r = 0; r < matrices; ++r )
							{
								out << "\tcvt.u64.u32 %kbits, %kfd"
								    << r << ";\n";
								write_fold( out, "%kbits" );
							}
							out << "\tst.global.u64 [%out], %kacc;\n";
						};
						item.reference = warp_reference(
						    [ matrices, transpose ](
						        std::span<const input> warp, bool active )
						    {
							    std::array<std::uint64_t, warp_size>
							        output{};
							    for ( unsigned lane = 0;
							        lane < warp_size; ++lane )
							    {
								    std::uint64_t accumulator = 0;
								    for ( unsigned r = 0;
								        r < matrices; ++r )
								    {
									    std::uint64_t value
									        = initial32( r );
									    if ( active )
									    {
										    value = 0;
										    for ( unsigned
										              half
										        = 0;
										        half < 2;
										        ++half )
										    {
											    const auto
											        row
											        = transpose
											        ? 2 * ( lane % 4 )
											            + half
											        : lane
											            / 4;
											    const auto
											        column
											        = transpose
											        ? lane
											            / 4
											        : 2 * ( lane % 4 )
											            + half;
											    value
											        |= std::uint64_t{ row_element(
											               warp,
											               row_slot(
											                   warp,
											                   8 * r
											                       + row ),
											               column ) }
											        << ( 16
											               * half );
										    }
									    }
									    accumulator
									        = fold( accumulator,
									            value );
								    }
								    output[ lane ] = accumulator;
							    }
							    return output;
						    } );
					}
				}
			}
		}

		void add_matrix_stores( std::vector<form>& result )
		{
			for ( const unsigned matrices : { 1u, 2u, 4u } )
			{
				for ( const bool transpose : { false, true } )
				{
					for ( const std::string_view space :
					    { "", ".shared", ".shared::cta" } )
					{
						const auto spelling = "stmatrix.sync.aligned.m8n8.x"
						    + std::to_string( matrices )
						    + ( transpose ? ".trans" : "" )
						    + std::string( space ) + ".b16";
						auto& item = add_form( result, spelling,
						    "[" + row_address( space ) + "], "
						        + register_list( "%ka", matrices ),
						    90, 0 );
						item.declarations += row_window;
						item.boundaries = row_inputs( result.size(), true );
						item.body
						    = []( const form& probe, std::ostream& out )
						{
							write_row_setup( out );
							out << "\tmov.b64 %kbits, "
							    << output_sentinel
							    << ";\n\tst.shared.u64 [%kaddr], "
							       "%kbits;\n"
							    << "\tst.shared.u64 [%kaddr+8], "
							       "%kbits;\n\tbar.warp.sync -1;\n"
							    << "\tmov.b64 {%ka0, %ka1}, "
							       "%raw_a;\n\tmov.b64 {%ka2, %ka3}, "
							       "%raw_b;\n";
							write_dispatch( out, probe.instruction );
							out << "done:\n\tbar.warp.sync "
							       "-1;\n\tld.shared.u64 %kacc, "
							       "[%kaddr];\n"
							    << "\tld.shared.u64 %kbits, "
							       "[%kaddr+8];\n"
							    << "\tshl.b64 %kstep, %kbits, "
							       "1;\n\tshr.b64 %kbits, %kbits, 63;\n"
							    << "\tor.b64 %kstep, %kstep, "
							       "%kbits;\n\txor.b64 %kacc, %kacc, "
							       "%kstep;\n"
							    << "\tst.global.u64 [%out], %kacc;\n";
						};
						item.reference = warp_reference(
						    [ matrices, transpose ](
						        std::span<const input> warp, bool active )
						    {
							    std::array<std::array<std::uint16_t, 8>,
							        warp_size>
							        slots{};
							    for ( auto& slot : slots )
							    {
								    for ( unsigned column = 0;
								        column < 8; ++column )
								    {
									    slot[ column ]
									        = static_cast<
									            std::uint16_t>(
									            output_sentinel
									            >> ( 16
									                * ( column
									                    % 4 ) ) );
								    }
							    }
							    if ( active )
							    {
								    for ( unsigned r = 0;
								        r < matrices; ++r )
								    {
									    for ( unsigned row = 0;
									        row < 8; ++row )
									    {
										    auto& slot = slots
										        [ row_slot(
										            warp,
										            8 * r
										                + row ) ];
										    for ( unsigned
										              column
										        = 0;
										        column < 8;
										        ++column )
										    {
											    const auto
											        lane
											        = transpose
											        ? 4 * column
											            + row
											                / 2
											        : 4 * row
											            + column
											                / 2;
											    const auto
											        half
											        = transpose
											        ? row
											            % 2
											        : column
											            % 2;
											    const auto
											        word
											        = r < 2
											        ? warp[ lane ]
											              .a
											        : warp[ lane ]
											              .b;
											    slot[ column ] = static_cast<
											        std::
											            uint16_t>(
											        word
											        >> ( 32
											                * ( r
											                    % 2 )
											            + 16
											                * half ) );
										    }
									    }
								    }
							    }
							    std::array<std::uint64_t, warp_size>
							        output{};
							    for ( unsigned lane = 0;
							        lane < warp_size; ++lane )
							    {
								    std::uint64_t low = 0;
								    std::uint64_t high = 0;
								    for ( unsigned column = 0;
								        column < 4; ++column )
								    {
									    low |= std::uint64_t{ slots
									                   [ lane ]
									                   [ column ] }
									        << ( 16 * column );
									    high
									        |= std::uint64_t{ slots
									                   [ lane ]
									                   [ column
									                       + 4 ] }
									        << ( 16 * column );
								    }
								    output[ lane ] = low
								        ^ std::rotl( high, 1 );
							    }
							    return output;
						    } );
					}
				}
			}
		}

		void add_matrix_transpose( std::vector<form>& result )
		{
			auto& item = add_form(
			    result, "movmatrix.sync.aligned.m8n8.trans.b16", "%kfd0, %ka0", 75, 0 );
			item.boundaries = row_inputs( result.size(), false );
			item.body = []( const form& probe, std::ostream& out )
			{
				out << "\tcvt.u32.u64 %ka0, %raw_a;\n\tmov.b32 %kfd0, "
				    << initial32( 0 ) << ";\n";
				write_dispatch( out, probe.instruction );
				out << "done:\n\tcvt.u64.u32 %kacc, %kfd0;\n\tst.global.u64 "
				       "[%out], %kacc;\n";
			};
			item.reference = warp_reference(
			    []( std::span<const input> warp, bool active )
			    {
				    std::array<std::uint64_t, warp_size> output{};
				    for ( unsigned lane = 0; lane < warp_size; ++lane )
				    {
					    std::uint64_t value = initial32( 0 );
					    if ( active )
					    {
						    value = 0;
						    for ( unsigned half = 0; half < 2; ++half )
						    {
							    const auto row
							        = 2 * ( lane % 4 ) + half;
							    const auto column = lane / 4;
							    const auto source
							        = warp[ 4 * row + column / 2 ].a;
							    value |= ( ( source >> ( 16
							                     * ( column % 2 ) ) )
							                 & 0xffff )
							        << ( 16 * half );
						    }
					    }
					    output[ lane ] = value;
				    }
				    return output;
			    } );
		}

		// WMMA fragments are opaque (PTX ISA 9.7.16.4), so compare D in memory.
		// Guard only the instruction under test. Uniform initialization makes skipped
		// loads and mma layout-independent; a skipped store leaves the sentinel.
		// Each warp reserves 2048 bytes per matrix in A, B, C, D order.
		struct wmma_spec
		{
			unsigned m{};
			unsigned n{};
			unsigned k{};
			element ab{};
			element c{};
			element d{};
			bool a_row{ true };
			bool b_row{};
			bool c_row{ true };
			bool d_row{ true };
			bool satfinite{};
			unsigned bit_operation{};
			unsigned rounding{};
			// 0 load.a, 1 load.b, 2 load.c, 3 mma, 4 store.d
			unsigned tested{};
			std::string space{};
			// 0 default stride, 1 register stride, 2 immediate stride
			unsigned stride{};
			unsigned target{ 80 };
		};

		constexpr unsigned region_bytes = 2048;
		constexpr unsigned tile_bytes = 4 * region_bytes;

		unsigned shape_index( const wmma_spec& spec )
		{
			return spec.m == spec.n ? 0 : ( spec.m == 8 ? 1 : 2 );
		}

		unsigned fragment_registers( const wmma_spec& spec, unsigned which )
		{
			switch ( which )
			{
			case 0:
			case 1:
			{
				constexpr unsigned integer_a[]{ 2, 1, 4 };
				constexpr unsigned integer_b[]{ 2, 4, 1 };
				constexpr unsigned brain_a[]{ 4, 2, 8 };
				constexpr unsigned brain_b[]{ 4, 8, 2 };
				switch ( spec.ab )
				{
				case element::f16:
					return 8;
				case element::s8:
				case element::u8:
					return ( which == 0 ? integer_a
					                    : integer_b )[ shape_index( spec ) ];
				case element::bf16:
					return (
					    which == 0 ? brain_a : brain_b )[ shape_index( spec ) ];
				case element::tf32:
					return 4;
				default:
					return 1;
				}
			}
			default:
			{
				const auto type = which == 2 ? spec.c : spec.d;
				if ( type == element::f16 )
				{
					return 4;
				}
				if ( type == element::f64 || ( spec.m == 8 && spec.n == 8 ) )
				{
					return 2;
				}
				return 8;
			}
			}
		}

		struct matrix_shape
		{
			unsigned rows{};
			unsigned columns{};
			bool row_major{};
			unsigned stride{};
			element type{};
		};

		matrix_shape memory_shape( const wmma_spec& spec, unsigned which )
		{
			matrix_shape result;
			switch ( which )
			{
			case 0:
				result = { spec.m, spec.k, spec.a_row, 0, spec.ab };
				break;
			case 1:
				result = { spec.k, spec.n, spec.b_row, 0, spec.ab };
				break;
			case 2:
				result = { spec.m, spec.n, spec.c_row, 0, spec.c };
				break;
			default:
				result = { spec.m, spec.n, spec.d_row, 0, spec.d };
				break;
			}
			result.stride = result.row_major ? result.columns : result.rows;
			const auto tested_matrix
			    = spec.tested < 3 ? spec.tested : ( spec.tested == 4 ? 3u : 9u );
			if ( tested_matrix == which && spec.stride != 0 )
			{
				result.stride *= 2;
			}
			return result;
		}

		std::string wmma_layout( bool row )
		{
			return row ? ".row" : ".col";
		}

		std::string wmma_shape_name( const wmma_spec& spec )
		{
			return shape_name( spec.m, spec.n, spec.k );
		}

		std::string wmma_mma_spelling( const wmma_spec& spec )
		{
			std::string result = "wmma.mma";
			if ( spec.bit_operation != 0 )
			{
				result += spec.bit_operation == 1 ? ".xor.popc" : ".and.popc";
			}
			result += ".sync.aligned" + wmma_layout( spec.a_row )
			    + wmma_layout( spec.b_row ) + wmma_shape_name( spec );
			constexpr std::string_view roundings[]{ "", ".rn", ".rz", ".rm", ".rp" };
			result += roundings[ spec.rounding ];
			if ( spec.ab == element::f16 )
			{
				result += type_suffix( { spec.d, spec.c } );
			}
			else
			{
				result += type_suffix( { spec.d, spec.ab, spec.ab, spec.c } );
			}
			return result + ( spec.satfinite ? ".satfinite" : "" );
		}

		std::string wmma_access_spelling(
		    const wmma_spec& spec, unsigned which, std::string_view space )
		{
			constexpr std::string_view roles[]{ ".a", ".b", ".c", ".d" };
			const auto shape = memory_shape( spec, which );
			return std::string( which == 3 ? "wmma.store" : "wmma.load" )
			    + std::string( roles[ which ] ) + ".sync.aligned"
			    + wmma_layout( shape.row_major ) + wmma_shape_name( spec )
			    + std::string( space ) + std::string( element_name( shape.type ) );
		}

		std::string wmma_spelling( const wmma_spec& spec )
		{
			if ( spec.tested == 3 )
			{
				return wmma_mma_spelling( spec );
			}
			return wmma_access_spelling(
			    spec, spec.tested == 4 ? 3 : spec.tested, spec.space );
		}

		std::string fragment_name( unsigned which, bool wide )
		{
			constexpr std::string_view narrow_names[]{ "%kwa", "%kwb", "%kwc", "%kwd" };
			constexpr std::string_view wide_names[]{ "%kga", "%kgb", "%kgc", "%kgd" };
			return std::string( wide ? wide_names[ which ] : narrow_names[ which ] );
		}

		bool wide_fragment( const wmma_spec& spec, unsigned which )
		{
			return which < 2 ? spec.ab == element::f64
			                 : ( which == 2 ? spec.c : spec.d ) == element::f64;
		}

		std::string fragment_list( const wmma_spec& spec, unsigned which )
		{
			const auto count = fragment_registers( spec, which );
			return register_list(
			    fragment_name( which, wide_fragment( spec, which ) ), count );
		}

		// Only the tested access overrides generic addressing and the default stride.
		std::string wmma_access( const wmma_spec& spec, unsigned which, bool tested )
		{
			const auto offset = std::to_string( which * region_bytes );
			std::string address = "[%kgen+" + offset + "]";
			if ( tested && !spec.space.empty() )
			{
				address = std::string( spec.space == ".shared::cta" ? "[%kwin32+"
				                                                    : "[%kwin+" )
				    + offset + "]";
			}
			const auto fragment = fragment_list( spec, which );
			std::string result
			    = wmma_access_spelling( spec, which, tested ? spec.space : "" ) + " ";
			result
			    += which == 3 ? address + ", " + fragment : fragment + ", " + address;
			if ( tested && spec.stride != 0 )
			{
				result += spec.stride == 1
				    ? ", %kstride"
				    : ", " + std::to_string( memory_shape( spec, which ).stride );
			}
			return result + ";";
		}

		std::string wmma_instruction( const wmma_spec& spec, unsigned step, bool tested )
		{
			if ( step == 3 )
			{
				return wmma_mma_spelling( spec ) + " " + fragment_list( spec, 3 )
				    + ", " + fragment_list( spec, 0 ) + ", "
				    + fragment_list( spec, 1 ) + ", " + fragment_list( spec, 2 )
				    + ";";
			}
			return wmma_access( spec, step == 4 ? 3 : step, tested );
		}

		std::uint64_t one_fragment( element type )
		{
			switch ( type )
			{
			case element::f16:
				return 0x3c003c00u;
			case element::bf16:
				return 0x3f803f80u;
			case element::tf32:
				return 0x3f800000u;
			case element::s4:
			case element::u4:
				return 0x11111111u;
			case element::b1:
				return 0xffffffffu;
			case element::f64:
				return 0;
			default:
				return 0x01010101u;
			}
		}

		std::uint64_t accumulator_fragment( element type, bool result )
		{
			switch ( type )
			{
			case element::f16:
				return result ? 0xc100c100u : 0x38003800u;
			case element::f32:
				return result ? 0xc0200000u : 0x3f000000u;
			case element::f64:
				return result ? 0xc004000000000000ull : 0x3fe0000000000000ull;
			default:
				return result ? 0xfffffffbu : 7u;
			}
		}

		unsigned rotation_unit( element type )
		{
			return type == element::tf32 ? 0 : element_bits( type );
		}

		void write_fill_loop( std::ostream& out, std::string_view label, unsigned limit,
		    std::string_view body )
		{
			out << "\tmov.u32 %kq, %kl;\n"
			    << label << ":\n"
			    << body << "\tadd.u32 %kq, %kq, 32;\n\tsetp.lt.u32 %kp, %kq, " << limit
			    << ";\n\t@%kp bra " << label << ";\n";
		}

		// %kbits = the address of record word (%kt / words) * 32 + (%kt % words) * 4 + offset.
		std::string pool_address( unsigned words, unsigned offset )
		{
			return "\tdiv.u32 %ku, %kt, " + std::to_string( words )
			    + ";\n\trem.u32 %kt, %kt, " + std::to_string( words )
			    + ";\n\tmul.wide.u32 %kbits, %ku, 32;\n"
			    + "\tadd.u64 %kbits, %kbits, %kwbase;\n\tmul.wide.u32 %kstep, %kt, 4;\n"
			    + "\tadd.u64 %kbits, %kbits, %kstep;\n\tld.global.u32 %kv, [%kbits+"
			    + std::to_string( offset ) + "];\n";
		}

		void write_wmma_fills( std::ostream& out, const wmma_spec& spec )
		{
			for ( unsigned which = 0; which < 2; ++which )
			{
				const auto region = std::to_string( which * region_bytes );
				const auto pool_offset = which == 0 ? 0u : 12u;
				const auto label = which == 0 ? "fill_a" : "fill_b";
				if ( spec.ab == element::f64 )
				{
					write_fill_loop( out, label, 96,
					    "\tmov.u32 %kt, %kq;\n" + pool_address( 3, pool_offset )
					        + "\tbfe.s32 %kv, %kv, 0, 5;\n\tcvt.rn.f64.s32 "
					          "%ke, %kv;\n"
					        + ( which == 0 ? "\tmul.rn.f64 %ke, %ke, "
					                         "0d3FD0000000000000;\n"
					                       : "" )
					        + "\tmul.wide.u32 %kstep, %kq, 8;\n\tadd.u64 "
					          "%kbits, %kgen, %kstep;\n"
					        + "\tst.f64 [%kbits+" + region + "], %ke;\n" );
					continue;
				}
				write_fill_loop( out, label, region_bytes / 4,
				    "\trem.u32 %kt, %kq, 96;\n" + pool_address( 3, pool_offset )
				        + "\tdiv.u32 %ku, %kq, 96;\n\tmul.lo.u32 %ku, %ku, "
				        + std::to_string( rotation_unit( spec.ab ) )
				        + ";\n\tshf.l.wrap.b32 %kv, %kv, %kv, %ku;\n"
				        + "\tmul.wide.u32 %kstep, %kq, 4;\n\tadd.u64 %kbits, "
				          "%kgen, %kstep;\n"
				        + "\tst.u32 [%kbits+" + region + "], %kv;\n" );
			}
			const auto c_region = std::to_string( 2 * region_bytes );
			if ( spec.c == element::f64 )
			{
				write_fill_loop( out, "fill_c", region_bytes / 8,
				    "\trem.u32 %kt, %kq, 192;\n" + pool_address( 6, 0 )
				        + "\tdiv.u32 %ku, %kq, 192;\n\tmul.lo.u32 %ku, %ku, 5;\n"
				        + "\tbfe.s32 %kv, %kv, %ku, 5;\n\tmad.lo.s32 %kv, %kv, 2, "
				          "1;\n"
				        + "\tcvt.rn.f64.s32 %ke, %kv;\n\tmul.rn.f64 %ke, %ke, "
				          "0d4330000000000000;\n"
				        + "\tmul.wide.u32 %kstep, %kq, 8;\n\tadd.u64 %kbits, "
				          "%kgen, %kstep;\n"
				        + "\tst.f64 [%kbits+" + c_region + "], %ke;\n" );
			}
			else
			{
				std::string value = "\trem.u32 %kt, %kq, 192;\n"
				    + pool_address( 6, 0 )
				    + "\tdiv.u32 %ku, %kq, 192;\n\tmul.lo.u32 %ku, %ku, 5;\n";
				switch ( spec.c )
				{
				case element::f32:
					value += "\tbfe.s32 %kt, %kv, %ku, 5;\n\tcvt.rn.f32.s32 "
					         "%ks, %kt;\n"
					         "\tadd.rn.f32 %ks, %ks, 0f3F000000;\n\tmov.b32 "
					         "%kv, %ks;\n";
					break;
				case element::f16:
					value += "\tbfe.s32 %kt, %kv, %ku, 5;\n\tcvt.rn.f32.s32 "
					         "%ks, %kt;\n"
					         "\tadd.rn.f32 %ks, %ks, "
					         "0f3F000000;\n\tcvt.rn.f16.f32 %kh0, %ks;\n"
					         "\tadd.u32 %ku, %ku, 16;\n\tbfe.s32 %kt, %kv, "
					         "%ku, 5;\n"
					         "\tcvt.rn.f32.s32 %ks, %kt;\n\tadd.rn.f32 %ks, "
					         "%ks, 0f3F000000;\n"
					         "\tcvt.rn.f16.f32 %kh1, %ks;\n\tmov.b32 %kv, "
					         "{%kh0, %kh1};\n";
					break;
				default:
					value += "\tand.b32 %kt, %kq, 3;\n\tsetp.eq.u32 %kp, %kt, "
					         "1;\n"
					         "\t@%kp and.b32 %kv, %kv, 1048575;\n\t@%kp or.b32 "
					         "%kv, %kv, 2146435072;\n"
					         "\tsetp.eq.u32 %kp, %kt, 3;\n\t@%kp and.b32 %kv, "
					         "%kv, 1048575;\n"
					         "\t@%kp or.b32 %kv, %kv, 2147483648;\n";
					break;
				}
				value += "\tmul.wide.u32 %kstep, %kq, 4;\n\tadd.u64 %kbits, %kgen, "
				         "%kstep;\n\tst.u32 [%kbits+"
				    + c_region + "], %kv;\n";
				write_fill_loop( out, "fill_c", region_bytes / 4, value );
			}
			out << "\tmul.wide.u32 %kstep, %kl, 64;\n\tadd.u64 %kaddr, %kgen, %kstep;\n"
			    << "\tmov.b64 %kbits, " << output_sentinel << ";\n";
			for ( unsigned index = 0; index < 8; ++index )
			{
				out << "\tst.u64 [%kaddr+" << 3 * region_bytes + 8 * index
				    << "], %kbits;\n";
			}
			out << "\tbar.warp.sync -1;\n";
		}

		std::uint32_t record_word(
		    std::span<const input> warp, unsigned index, unsigned words, unsigned offset )
		{
			return record_words( warp[ index / words ] )[ index % words + offset / 4 ];
		}

		std::vector<std::uint8_t> wmma_memory(
		    const wmma_spec& spec, std::span<const input> warp )
		{
			std::vector<std::uint8_t> memory( tile_bytes, 0 );
			const auto put
			    = [ & ]( unsigned offset, std::uint64_t value, unsigned bytes )
			{
				for ( unsigned index = 0; index < bytes; ++index )
				{
					memory[ offset + index ]
					    = static_cast<std::uint8_t>( value >> ( 8 * index ) );
				}
			};
			for ( unsigned which = 0; which < 2; ++which )
			{
				const auto offset = which == 0 ? 0u : 12u;
				if ( spec.ab == element::f64 )
				{
					for ( unsigned index = 0; index < 96; ++index )
					{
						const auto value
						    = static_cast<double>( field(
						          record_word( warp, index, 3, offset ),
						          0 ) )
						    * ( which == 0 ? 0.25 : 1.0 );
						put( which * region_bytes + 8 * index,
						    std::bit_cast<std::uint64_t>( value ), 8 );
					}
					continue;
				}
				for ( unsigned word = 0; word < region_bytes / 4; ++word )
				{
					const auto source
					    = record_word( warp, word % 96, 3, offset );
					put( which * region_bytes + 4 * word,
					    std::rotl( source,
					        static_cast<int>( rotation_unit( spec.ab )
					            * ( word / 96 ) % 32 ) ),
					    4 );
				}
			}
			if ( spec.c == element::f64 )
			{
				for ( unsigned index = 0; index < region_bytes / 8; ++index )
				{
					const auto source = record_word( warp, index % 192, 6, 0 );
					const auto value
					    = static_cast<double>(
					          2 * field( source, 5 * ( index / 192 ) ) + 1 )
					    * 4503599627370496.0;
					put( 2 * region_bytes + 8 * index,
					    std::bit_cast<std::uint64_t>( value ), 8 );
				}
			}
			else
			{
				for ( unsigned word = 0; word < region_bytes / 4; ++word )
				{
					const auto source = record_word( warp, word % 192, 6, 0 );
					const auto position = 5 * ( word / 192 );
					std::uint32_t value = 0;
					switch ( spec.c )
					{
					case element::f32:
						value = std::bit_cast<std::uint32_t>(
						    static_cast<float>(
						        field( source, position ) + 0.5 ) );
						break;
					case element::f16:
						value = half_bits( field( source, position ) + 0.5 )
						    | ( half_bits(
						            field( source, position + 16 ) + 0.5 )
						        << 16 );
						break;
					default:
						value = integer_accumulator( source, word % 4 );
						break;
					}
					put( 2 * region_bytes + 4 * word, value, 4 );
				}
			}
			for ( unsigned index = 0; index < region_bytes / 8; ++index )
			{
				put( 3 * region_bytes + 8 * index, output_sentinel, 8 );
			}
			return memory;
		}

		std::uint64_t memory_element( const std::vector<std::uint8_t>& memory,
		    unsigned region, const matrix_shape& shape, unsigned row, unsigned column )
		{
			const auto index = shape.row_major ? row * shape.stride + column
			                                   : column * shape.stride + row;
			const auto bits = element_bits( shape.type );
			const auto bit = static_cast<std::size_t>( index ) * bits;
			std::uint64_t value = 0;
			for ( unsigned byte = 0; byte < std::max( 1u, bits / 8 ); ++byte )
			{
				value |= std::uint64_t{ memory[ region + bit / 8 + byte ] }
				    << ( 8 * byte );
			}
			if ( bits < 8 )
			{
				value = ( value >> ( bit % 8 ) ) & ( ( 1u << bits ) - 1 );
			}
			return value;
		}

		std::array<std::uint64_t, warp_size> wmma_results(
		    const wmma_spec& spec, std::span<const input> warp, bool active )
		{
			auto memory = wmma_memory( spec, warp );
			const auto skipped
			    = [ & ]( unsigned step ) { return !active && spec.tested == step; };
			mma_spec product{
			    "", spec.m, spec.n, spec.k, spec.ab, spec.ab, spec.c, spec.d };
			product.satfinite = spec.satfinite;
			product.bit_operation = spec.bit_operation;
			product.rounding = spec.rounding;
			matrices values{ spec.m, spec.n, spec.k };
			values.a.assign( spec.m * spec.k, 0 );
			values.b.assign( spec.k * spec.n, 0 );
			values.c.assign( spec.m * spec.n, 0 );
			values.exact_a.assign( spec.m * spec.k, 0 );
			values.exact_b.assign( spec.k * spec.n, 0 );
			values.exact_c.assign( spec.m * spec.n, 0 );
			const auto read
			    = [ & ]( unsigned which, unsigned row, unsigned column ) -> double
			{
				const auto shape = memory_shape( spec, which );
				const auto code = skipped( which )
				    ? element_code(
				          static_cast<std::uint32_t>( which < 2
				                  ? one_fragment( spec.ab )
				                  : accumulator_fragment( spec.c, false ) ),
				          shape.type, 0 )
				    : memory_element(
				          memory, which * region_bytes, shape, row, column );
				if ( shape.type == element::f64 )
				{
					const auto bits = skipped( which )
					    ? ( which < 2 ? one_fragment( spec.ab )
					                  : accumulator_fragment( spec.c, false ) )
					    : code;
					return std::bit_cast<double>( bits );
				}
				return element_value(
				    shape.type, static_cast<std::uint32_t>( code ) );
			};
			for ( unsigned row = 0; row < spec.m; ++row )
			{
				for ( unsigned index = 0; index < spec.k; ++index )
				{
					values.a[ row * spec.k + index ] = read( 0, row, index );
					values.exact_a[ row * spec.k + index ]
					    = static_cast<std::int64_t>(
					        values.a[ row * spec.k + index ] * 4 );
				}
			}
			for ( unsigned index = 0; index < spec.k; ++index )
			{
				for ( unsigned column = 0; column < spec.n; ++column )
				{
					values.b[ index * spec.n + column ]
					    = read( 1, index, column );
					values.exact_b[ index * spec.n + column ]
					    = static_cast<std::int64_t>(
					        values.b[ index * spec.n + column ] );
				}
			}
			for ( unsigned row = 0; row < spec.m; ++row )
			{
				for ( unsigned column = 0; column < spec.n; ++column )
				{
					values.c[ row * spec.n + column ] = read( 2, row, column );
					values.exact_c[ row * spec.n + column ]
					    = static_cast<std::int64_t>(
					        values.c[ row * spec.n + column ] * 4 );
				}
			}
			if ( !skipped( 4 ) )
			{
				const auto shape = memory_shape( spec, 3 );
				const auto bytes = element_bits( spec.d ) / 8;
				for ( unsigned row = 0; row < spec.m; ++row )
				{
					for ( unsigned column = 0; column < spec.n; ++column )
					{
						std::uint64_t value = 0;
						if ( skipped( 3 ) )
						{
							value
							    = accumulator_fragment( spec.d, true );
							value &= bytes == 8 ? ~std::uint64_t{}
							                    : ( std::uint64_t{ 1 }
							                          << ( 8 * bytes ) )
							        - 1;
						}
						else
						{
							value = product_element(
							    product, values, row, column );
						}
						const auto index = shape.row_major
						    ? row * shape.stride + column
						    : column * shape.stride + row;
						for ( unsigned byte = 0; byte < bytes; ++byte )
						{
							memory[ 3 * region_bytes + index * bytes
							    + byte ]
							    = static_cast<std::uint8_t>(
							        value >> ( 8 * byte ) );
						}
					}
				}
			}
			std::array<std::uint64_t, warp_size> output{};
			for ( unsigned lane = 0; lane < warp_size; ++lane )
			{
				std::uint64_t accumulator = 0;
				for ( unsigned index = 0; index < 8; ++index )
				{
					std::uint64_t word = 0;
					for ( unsigned byte = 0; byte < 8; ++byte )
					{
						word |= std::uint64_t{ memory[ 3 * region_bytes
						            + 64 * lane + 8 * index + byte ] }
						    << ( 8 * byte );
					}
					accumulator = fold( accumulator, word );
				}
				output[ lane ] = accumulator;
			}
			return output;
		}

		std::vector<input> wmma_inputs( const wmma_spec& spec, std::uint64_t seed )
		{
			std::vector<input> result;
			result.reserve( thread_count );
			const auto a_shape = memory_shape( spec, 0 );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				const auto lane = static_cast<unsigned>( thread % warp_size );
				std::array<std::uint32_t, 6> words{};
				for ( unsigned index = 0; index < 6; ++index )
				{
					const auto key = mix( seed * 1000003 + thread * 8 + index );
					words[ index ] = spec.ab == element::f64
					    ? static_cast<std::uint32_t>( key )
					    : packed_word( spec.ab, key );
				}
				if ( spec.ab == element::f64 )
				{
					// One nonzero product per D element: A[i][k] != 0 only for k = i % K.
					for ( unsigned word = 0; word < 3; ++word )
					{
						const auto index = 3 * lane + word;
						const auto major = index / a_shape.stride;
						const auto minor = index % a_shape.stride;
						const auto row = a_shape.row_major ? major : minor;
						const auto column
						    = a_shape.row_major ? minor : major;
						std::uint32_t value = 0;
						if ( row < spec.m && column < spec.k
						    && column == row % spec.k )
						{
							value = static_cast<std::uint32_t>(
							            mix( seed + thread * 31 + word )
							            % 31 )
							    + 1;
						}
						words[ word ] = ( words[ word ] & ~31u ) | value;
					}
				}
				result.push_back( make_record( words, thread ) );
			}
			return result;
		}

		void add_wmma( std::vector<form>& result, const wmma_spec& spec )
		{
			const auto instruction = wmma_instruction( spec, spec.tested, true );
			auto& item = add_form( result, wmma_spelling( spec ), "", spec.target, 0 );
			item.instruction = instruction;
			const bool global = spec.space == ".global";
			item.declarations += global ? "\t.global .align 256 .b8 kd_tiles["
			        + std::to_string( warp_count * tile_bytes ) + "];\n"
			                            : "\t.shared .align 256 .b8 kd_tiles["
			        + std::to_string( tile_bytes ) + "];\n";
			item.boundaries = wmma_inputs( spec, result.size() );
			item.body = [ spec, global ]( const form& probe, std::ostream& out )
			{
				out << "\tand.b32 %kl, %index, 31;\n\tmul.wide.u32 %kstep, %kl, "
				       "32;\n"
				    << "\tsub.u64 %kwbase, %in, %kstep;\n\tmov.u64 %kwin, "
				       "kd_tiles;\n";
				if ( global )
				{
					out << "\tshr.u32 %kt, %index, 5;\n\tmul.wide.u32 %kstep, "
					       "%kt, "
					    << tile_bytes
					    << ";\n\tadd.u64 %kwin, %kwin, "
					       "%kstep;\n\tcvta.global.u64 %kgen, %kwin;\n";
				}
				else
				{
					out << "\tmov.u32 %kwin32, kd_tiles;\n\tcvta.shared.u64 "
					       "%kgen, %kwin;\n";
				}
				out << "\tmov.u32 %kstride, "
				    << memory_shape( spec, spec.tested < 3 ? spec.tested : 3 )
				           .stride
				    << ";\n";
				write_wmma_fills( out, spec );
				for ( unsigned which = 0; which < 4; ++which )
				{
					const auto wide = wide_fragment( spec, which );
					const auto value = which < 2
					    ? one_fragment( spec.ab )
					    : accumulator_fragment(
					          which == 2 ? spec.c : spec.d, which == 3 );
					for ( unsigned index = 0;
					    index < fragment_registers( spec, which ); ++index )
					{
						out << "\tmov.b" << ( wide ? 64 : 32 ) << ' '
						    << fragment_name( which, wide ) << index << ", "
						    << value << ";\n";
					}
				}
				for ( unsigned step = 0; step < spec.tested; ++step )
				{
					out << '\t' << wmma_instruction( spec, step, false )
					    << '\n';
				}
				std::string after;
				for ( unsigned step = spec.tested + 1; step < 5; ++step )
				{
					after
					    += "\t" + wmma_instruction( spec, step, false ) + "\n";
				}
				write_dispatch( out, probe.instruction, after );
				out << "done:\n\tbar.warp.sync -1;\n\tmov.b64 %kacc, 0;\n";
				for ( unsigned index = 0; index < 8; ++index )
				{
					out << "\tld.u64 %kbits, [%kaddr+"
					    << 3 * region_bytes + 8 * index << "];\n";
					write_fold( out, "%kbits" );
				}
				out << "\tst.global.u64 [%out], %kacc;\n";
			};
			item.reference
			    = warp_reference( [ spec ]( std::span<const input> warp, bool active )
			        { return wmma_results( spec, warp, active ); } );
		}

		wmma_spec accumulator_spec( unsigned m, unsigned n, unsigned k, element type )
		{
			using enum element;
			wmma_spec spec{ m, n, k, f16, type, type };
			if ( type == s32 )
			{
				spec.ab = k == 32 ? s4 : ( k == 128 ? b1 : s8 );
				spec.bit_operation = k == 128 ? 1 : 0;
			}
			else if ( type == f64 )
			{
				spec.ab = f64;
			}
			else if ( k == 8 )
			{
				spec.ab = tf32;
			}
			spec.target = type == f64 || k == 8
			    ? 80
			    : ( type == s32 ? ( k == 16 ? 72 : 75 ) : 70 );
			return spec;
		}

		void add_wmma_forms( std::vector<form>& result )
		{
			using enum element;
			constexpr std::array<std::string_view, 4> spaces{
			    "", ".global", ".shared", ".shared::cta" };
			const auto stride_for = []( std::string_view space )
			{ return space == ".global" ? 1u : ( space == ".shared::cta" ? 2u : 0u ); };
			struct shape
			{
				unsigned m;
				unsigned n;
				unsigned k;
			};
			constexpr std::array shapes{
			    shape{ 16, 16, 16 }, shape{ 8, 32, 16 }, shape{ 32, 8, 16 } };
			struct multiplicand
			{
				element type;
				shape size;
				bool both_layouts;
			};
			std::vector<multiplicand> multiplicands;
			for ( const auto type : { f16, s8, u8, bf16 } )
			{
				for ( const auto& size : shapes )
				{
					multiplicands.push_back( { type, size, true } );
				}
			}
			multiplicands.push_back( { tf32, { 16, 16, 8 }, true } );
			multiplicands.push_back( { f64, { 8, 8, 4 }, true } );
			multiplicands.push_back( { s4, { 8, 8, 32 }, false } );
			multiplicands.push_back( { u4, { 8, 8, 32 }, false } );
			multiplicands.push_back( { b1, { 8, 8, 128 }, false } );
			const auto partner = []( element type, const shape& size )
			{
				wmma_spec spec{ size.m, size.n, size.k, type, f32, f32 };
				switch ( type )
				{
				case s8:
				case u8:
				case s4:
				case u4:
					spec.c = spec.d = s32;
					spec.target = type == s8 || type == u8 ? 72 : 75;
					break;
				case b1:
					spec.c = spec.d = s32;
					spec.bit_operation = 1;
					spec.target = 75;
					break;
				case f64:
					spec.c = spec.d = f64;
					break;
				case f16:
					spec.target = 70;
					break;
				default:
					break;
				}
				return spec;
			};
			for ( const auto& [ type, size, both ] : multiplicands )
			{
				for ( unsigned which = 0; which < 2; ++which )
				{
					for ( const bool row : { true, false } )
					{
						if ( !both && row != ( which == 0 ) )
						{
							continue;
						}
						for ( const auto space : spaces )
						{
							auto spec = partner( type, size );
							( which == 0 ? spec.a_row : spec.b_row )
							    = row;
							spec.tested = which;
							spec.space = space;
							spec.stride = stride_for( space );
							add_wmma( result, spec );
						}
					}
				}
			}
			struct accumulator
			{
				shape size;
				element type;
			};
			std::vector<accumulator> accumulators;
			for ( const auto& size : shapes )
			{
				for ( const auto type : { f16, f32, s32 } )
				{
					accumulators.push_back( { size, type } );
				}
			}
			accumulators.push_back( { { 16, 16, 8 }, f32 } );
			accumulators.push_back( { { 8, 8, 4 }, f64 } );
			accumulators.push_back( { { 8, 8, 32 }, s32 } );
			accumulators.push_back( { { 8, 8, 128 }, s32 } );
			for ( const auto& [ size, type ] : accumulators )
			{
				for ( const unsigned tested : { 2u, 4u } )
				{
					for ( const bool row : { true, false } )
					{
						for ( const auto space : spaces )
						{
							auto spec = accumulator_spec(
							    size.m, size.n, size.k, type );
							( tested == 2 ? spec.c_row : spec.d_row )
							    = row;
							spec.tested = tested;
							spec.space = space;
							spec.stride = stride_for( space );
							add_wmma( result, spec );
						}
					}
				}
			}
			for ( const bool a_row : { true, false } )
			{
				for ( const bool b_row : { true, false } )
				{
					const auto add = [ & ]( wmma_spec spec )
					{
						spec.a_row = a_row;
						spec.b_row = b_row;
						spec.tested = 3;
						add_wmma( result, spec );
					};
					for ( const auto& size : shapes )
					{
						for ( const auto d : { f16, f32 } )
						{
							for ( const auto c : { f16, f32 } )
							{
								wmma_spec spec{ size.m, size.n,
								    size.k, f16, c, d };
								spec.target = 70;
								add( spec );
							}
						}
						for ( const auto type : { s8, u8 } )
						{
							for ( const bool saturate :
							    { false, true } )
							{
								wmma_spec spec{ size.m, size.n,
								    size.k, type, s32, s32 };
								spec.satfinite = saturate;
								spec.target = 72;
								add( spec );
							}
						}
						add( wmma_spec{
						    size.m, size.n, size.k, bf16, f32, f32 } );
					}
					add( wmma_spec{ 16, 16, 8, tf32, f32, f32 } );
					for ( unsigned rounding = 0; rounding < 5; ++rounding )
					{
						wmma_spec spec{ 8, 8, 4, f64, f64, f64 };
						spec.rounding = rounding;
						add( spec );
					}
				}
			}
			for ( const auto type : { s4, u4 } )
			{
				for ( const bool saturate : { false, true } )
				{
					wmma_spec spec{ 8, 8, 32, type, s32, s32 };
					spec.satfinite = saturate;
					spec.tested = 3;
					spec.target = 75;
					add_wmma( result, spec );
				}
			}
			for ( const unsigned operation : { 1u, 2u } )
			{
				wmma_spec spec{ 8, 8, 128, b1, s32, s32 };
				spec.bit_operation = operation;
				spec.tested = 3;
				spec.target = operation == 1 ? 75 : 80;
				add_wmma( result, spec );
			}
		}

		void add_compile_only( std::vector<form>& result, unsigned target, char variant )
		{
			auto copy = result.back();
			copy.target = target;
			copy.target_variant = variant;
			copy.doc_derived = true;
			result.push_back( std::move( copy ) );
		}

		void add_block_scale_mma( std::vector<form>& result )
		{
			using enum element;
			unsigned rotation = 0;
			const auto scaled = [ & ]( unsigned sparsity, unsigned k, std::string kind,
			                        std::string_view spelled_vector, unsigned vector,
			                        element a, element b, bool ue4m3 )
			{
				mma_spec spec{
				    std::string(
				        sparsity == 2 ? "mma.sp::ordered_metadata" : "mma" )
				        + ".sync.aligned" + shape_name( 16, 8, k ) + ".row.col"
				        + kind + ".block_scale" + std::string( spelled_vector )
				        + type_suffix( { f32, a, b, f32 } )
				        + ( ue4m3 ? ".ue4m3" : ".ue8m0" ),
				    16, 8, k, a, b, f32, f32, 4, sparsity != 0 ? 4u : 2u, 4, 4 };
				spec.sparsity = sparsity;
				spec.scale_vector = vector;
				spec.ue4m3_scales = ue4m3;
				const auto turn = rotation++;
				const auto byte_choices
				    = vector == 1 ? 4u : ( vector == 2 ? 2u : 1u );
				const auto byte_step = vector == 2 ? 2u : 1u;
				spec.scale_selectors = { ( turn % byte_choices ) * byte_step,
				    ( turn / 2 ) % 2, ( ( turn / 3 ) % byte_choices ) * byte_step,
				    ( turn / 5 ) % 4 };
				spec.selector_registers = turn % 2 == 1;
				spec.target = 120;
				spec.variant = 'a';
				add_mma( result, spec );
			};
			for ( const unsigned sparsity : { 0u, 2u } )
			{
				const auto k = sparsity != 0 ? 64u : 32u;
				for ( const std::string_view spelled : { "", ".scale_vec::1X" } )
				{
					for ( const auto a : { e4m3, e5m2, e3m2, e2m3, e2m1 } )
					{
						for ( const auto b :
						    { e4m3, e5m2, e3m2, e2m3, e2m1 } )
						{
							scaled( sparsity, k, ".kind::mxf8f6f4",
							    spelled, 1, a, b, false );
						}
					}
				}
				struct fp4_scaling
				{
					std::string_view kind;
					std::string_view spelled;
					unsigned vector;
					bool ue4m3;
				};
				for ( const auto& [ kind, spelled, vector, ue4m3 ] :
				    { fp4_scaling{ ".kind::mxf4", "", 2, false },
				        fp4_scaling{ ".kind::mxf4", ".scale_vec::2X", 2, false },
				        fp4_scaling{
				            ".kind::mxf4nvf4", ".scale_vec::2X", 2, false },
				        fp4_scaling{
				            ".kind::mxf4nvf4", ".scale_vec::4X", 4, false },
				        fp4_scaling{
				            ".kind::mxf4nvf4", ".scale_vec::4X", 4, true } } )
				{
					scaled( sparsity, 2 * k, std::string( kind ), spelled,
					    vector, fp4, fp4, ue4m3 );
					if ( sparsity != 0 )
					{
						// "sm_120a, sm_121a" (PTX ISA 9.7.16.6.3).
						add_compile_only( result, 121, 'a' );
					}
				}
			}
		}

		// ldmatrix .m16n16/.m8n16 and stmatrix .m16n8 layouts measured on sm_120a
		// (PTX ISA 9.7.16.5.15-16). Each .b6x16_p32/.b4x16_p64 row packs 16 fields
		// from bit 0. Loads zero-extend to bytes except .s8.s4, which sign-extends.
		enum class row_format : std::uint8_t
		{
			b8,
			b6,
			b4,
			s4,
		};

		std::uint64_t row_byte( const input& row, unsigned column, row_format format )
		{
			const unsigned width
			    = format == row_format::b8 ? 8 : ( format == row_format::b6 ? 6 : 4 );
			const auto bit = column * width;
			std::uint64_t window = 0;
			if ( bit >= 64 )
			{
				window = row.b >> ( bit - 64 );
			}
			else
			{
				window
				    = ( row.a >> bit ) | ( bit == 0 ? 0 : row.b << ( 64 - bit ) );
			}
			const auto value = window & ( ( std::uint64_t{ 1 } << width ) - 1 );
			if ( format == row_format::s4 && ( value & 8 ) != 0 )
			{
				return value | 0xf0;
			}
			return value;
		}

		void add_narrow_matrix_loads( std::vector<form>& result )
		{
			struct load_format
			{
				std::string_view types;
				row_format format;
			};
			struct load_shape
			{
				unsigned m;
				std::vector<unsigned> counts;
				std::vector<load_format> formats;
			};
			const std::vector<load_shape> shapes{
			    { 16, { 1, 2 },
			        { { ".b8", row_format::b8 }, { ".b8x16.b6x16_p32", row_format::b6 },
			            { ".b8x16.b4x16_p64", row_format::b4 } } },
			    { 8, { 1, 2, 4 },
			        { { ".b8x16.b6x16_p32", row_format::b6 },
			            { ".b8x16.b4x16_p64", row_format::b4 },
			            { ".s8.s4", row_format::s4 } } } };
			for ( const auto& [ m, counts, formats ] : shapes )
			{
				for ( const auto matrices : counts )
				{
					for ( const auto& [ types, format ] : formats )
					{
						for ( const std::string_view space :
						    { "", ".shared", ".shared::cta" } )
						{
							const auto registers
							    = m == 16 ? 2 * matrices : matrices;
							const auto spelling
							    = "ldmatrix.sync.aligned.m"
							    + std::to_string( m ) + "n16.x"
							    + std::to_string( matrices )
							    + ( m == 16 ? ".trans" : "" )
							    + std::string( space )
							    + std::string( types );
							auto& item = add_form( result, spelling,
							    register_list( "%kfd", registers )
							        + ", [" + row_address( space )
							        + "]",
							    120, 'a' );
							item.declarations += row_window;
							item.boundaries
							    = row_inputs( result.size(), false );
							item.body
							    = [ registers ]( const form& probe,
							          std::ostream& out )
							{
								write_row_setup( out );
								out << "\tst.shared.u64 [%kaddr], "
								       "%raw_a;\n\tst.shared.u64 "
								       "[%kaddr+8], "
								       "%raw_b;\n\tbar.warp.sync "
								       "-1;\n";
								for ( unsigned r = 0; r < registers;
								    ++r )
								{
									out << "\tmov.b32 %kfd" << r
									    << ", "
									    << initial32( r )
									    << ";\n";
								}
								write_dispatch(
								    out, probe.instruction );
								out << "done:\n\tmov.b64 %kacc, "
								       "0;\n";
								for ( unsigned r = 0; r < registers;
								    ++r )
								{
									out << "\tcvt.u64.u32 "
									       "%kbits, %kfd"
									    << r << ";\n";
									write_fold( out, "%kbits" );
								}
								out << "\tst.global.u64 [%out], "
								       "%kacc;\n";
							};
							// .m16n16 (.trans): lane L register 2i + h byte j is column
							// L / 4 + 8h of row 4 (L % 4) + j of matrix i, whose rows lanes
							// 16i..16i+15 address. .m8n16: lane L register i byte j is
							// column 4 (L % 4) + j of row L / 4 of matrix i (lanes 8i..8i+7).
							item.reference = warp_reference(
							    [ m, registers, format ](
							        std::span<const input> warp,
							        bool active )
							    {
								    std::array<std::uint64_t,
								        warp_size>
								        output{};
								    for ( unsigned lane = 0;
								        lane < warp_size; ++lane )
								    {
									    std::uint64_t
									        accumulator = 0;
									    for ( unsigned r = 0;
									        r < registers; ++r )
									    {
										    std::uint64_t
										        value
										        = initial32(
										            r );
										    if ( active )
										    {
											    value
											        = 0;
											    for (
											        unsigned
											            j
											        = 0;
											        j
											        < 4;
											        ++j )
											    {
												    const auto
												        row
												        = m == 16
												        ? 16 * ( r / 2 )
												            + 4
												                * ( lane
												                    % 4 )
												            + j
												        : 8 * r
												            + lane
												                / 4;
												    const auto
												        column
												        = m == 16
												        ? lane / 4
												            + 8
												                * ( r
												                    % 2 )
												        : 4 * ( lane % 4 )
												            + j;
												    value
												        |= row_byte(
												               warp[ row_slot(
												                   warp,
												                   row ) ],
												               column,
												               format )
												        << ( 8 * j );
											    }
										    }
										    accumulator = fold(
										        accumulator,
										        value );
									    }
									    output[ lane ]
									        = accumulator;
								    }
								    return output;
							    } );
							if ( space == ".shared" )
							{
								// sm_100a and sm_90a (.s8.s4) take these spellings too (PTX
								// ISA 9.7.16.5.15).
								add_compile_only( result,
								    format == row_format::s4 ? 90
								                             : 100,
								    'a' );
							}
						}
					}
				}
			}
		}

		// stmatrix .m16n8.trans.b8: row k of matrix i (lane 8i + k addresses it) byte c is
		// byte (k % 2) + 2 (c / 8) of register i of lane 4 (c % 8) + k / 2.
		void add_narrow_matrix_stores( std::vector<form>& result )
		{
			for ( const unsigned matrices : { 1u, 2u, 4u } )
			{
				for ( const std::string_view space :
				    { "", ".shared", ".shared::cta" } )
				{
					const auto spelling = "stmatrix.sync.aligned.m16n8.x"
					    + std::to_string( matrices ) + ".trans"
					    + std::string( space ) + ".b8";
					auto& item = add_form( result, spelling,
					    "[" + row_address( space ) + "], "
					        + register_list( "%ka", matrices ),
					    120, 'a' );
					item.declarations += row_window;
					item.boundaries = row_inputs( result.size(), true );
					item.body = []( const form& probe, std::ostream& out )
					{
						write_row_setup( out );
						out << "\tmov.b64 %kbits, " << output_sentinel
						    << ";\n\tst.shared.u64 [%kaddr], %kbits;\n"
						    << "\tst.shared.u64 [%kaddr+8], "
						       "%kbits;\n\tbar.warp.sync -1;\n"
						    << "\tmov.b64 {%ka0, %ka1}, %raw_a;\n\tmov.b64 "
						       "{%ka2, %ka3}, "
						       "%raw_b;\n";
						write_dispatch( out, probe.instruction );
						out << "done:\n\tbar.warp.sync "
						       "-1;\n\tld.shared.u64 %kacc, [%kaddr];\n"
						    << "\tld.shared.u64 %kbits, [%kaddr+8];\n"
						    << "\tshl.b64 %kstep, %kbits, 1;\n\tshr.b64 "
						       "%kbits, %kbits, 63;\n"
						    << "\tor.b64 %kstep, %kstep, "
						       "%kbits;\n\txor.b64 %kacc, %kacc, "
						       "%kstep;\n"
						    << "\tst.global.u64 [%out], %kacc;\n";
					};
					item.reference = warp_reference(
					    [ matrices ]( std::span<const input> warp, bool active )
					    {
						    std::array<std::array<std::uint8_t, 16>,
						        warp_size>
						        slots{};
						    for ( auto& slot : slots )
						    {
							    for ( unsigned c = 0; c < 16; ++c )
							    {
								    slot[ c ]
								        = static_cast<std::uint8_t>(
								            output_sentinel
								            >> ( 8 * ( c % 8 ) ) );
							    }
						    }
						    for ( unsigned i = 0; i < matrices && active;
						        ++i )
						    {
							    for ( unsigned k = 0; k < 8; ++k )
							    {
								    auto& slot = slots[ row_slot(
								        warp, 8 * i + k ) ];
								    for ( unsigned c = 0; c < 16;
								        ++c )
								    {
									    const auto& source
									        = warp[ 4
									                * ( c % 8 )
									            + k / 2 ];
									    const auto word = i < 2
									        ? source.a
									        : source.b;
									    const auto shift
									        = 32 * ( i % 2 )
									        + 8
									            * ( k % 2
									                + 2
									                    * ( c
									                        / 8 ) );
									    slot[ c ] = static_cast<
									        std::uint8_t>(
									        word >> shift );
								    }
							    }
						    }
						    std::array<std::uint64_t, warp_size> output{};
						    for ( unsigned lane = 0; lane < warp_size;
						        ++lane )
						    {
							    std::uint64_t low = 0;
							    std::uint64_t high = 0;
							    for ( unsigned c = 0; c < 8; ++c )
							    {
								    low |= std::uint64_t{ slots
								                   [ lane ][ c ] }
								        << ( 8 * c );
								    high |= std::uint64_t{ slots
								                    [ lane ]
								                    [ c + 8 ] }
								        << ( 8 * c );
							    }
							    output[ lane ]
							        = low ^ std::rotl( high, 1 );
						    }
						    return output;
					    } );
					if ( space == ".shared" )
					{
						add_compile_only( result, 100, 'a' );
					}
				}
			}
		}
	}

	std::vector<form> tensor_forms()
	{
		std::vector<form> result;
		add_dense_mma( result );
		add_sparse_mma( result );
		add_block_scale_mma( result );
		add_matrix_loads( result );
		add_matrix_stores( result );
		add_narrow_matrix_loads( result );
		add_narrow_matrix_stores( result );
		add_matrix_transpose( result );
		add_wmma_forms( result );
		return result;
	}
}
