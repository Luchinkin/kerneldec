#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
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
		constexpr std::uint64_t double_nan = 0x7fffffff00000000ull;
		constexpr std::uint32_t single_nan = 0x7fffffffu;
		constexpr std::uint16_t half_nan = 0x7fff;

		// SplitMix64
		std::uint64_t mix( std::uint64_t& state )
		{
			state += 0x9e3779b97f4a7c15ull;
			auto value = state;
			value = ( value ^ ( value >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
			value = ( value ^ ( value >> 27 ) ) * 0x94d049bb133111ebull;
			return value ^ ( value >> 31 );
		}

		std::vector<input> with_guards( std::span<const input> values )
		{
			std::vector<input> result;
			for ( const auto& value : values )
			{
				result.push_back( { value.a, value.b, value.c, 0 } );
				result.push_back( { value.a, value.b, value.c, 1 } );
			}
			return result;
		}

		void write_guarded( std::ostream& out, std::span<const std::string> statements,
		    std::string_view after )
		{
			out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n";
			for ( const std::string_view guard : { "", "@%guard ", "@!%guard " } )
			{
				if ( guard == "@%guard " )
				{
					out << "positive:\n";
				}
				else if ( !guard.empty() )
				{
					out << "negative:\n";
				}
				for ( const auto& statement : statements )
				{
					out << '\t' << guard << statement << '\n';
				}
				out << "\tbra done;\n";
			}
			out << "done:\n" << after;
		}

		// PTX ISA 9.7.3.14 and 9.7.3.17: only a[63:32] is read (1.11.20 format, subnormals
		// flushed), NaN gives 0x7fffffff00000000; the tables give the other corner cases.
		std::uint64_t double_corner( bool square_root, std::uint64_t a )
		{
			const auto upper = static_cast<std::uint32_t>( a >> 32 );
			const bool negative = ( upper >> 31 ) != 0;
			const auto exponent = ( upper >> 20 ) & 0x7ffu;
			const auto fraction = upper & 0xfffffu;
			if ( exponent == 0x7ff && fraction != 0 )
			{
				return double_nan;
			}
			if ( exponent == 0x7ff )
			{
				if ( negative )
				{
					return square_root ? double_nan : 0x8000000000000000ull;
				}
				return 0;
			}
			// Zero or subnormal upper words read as signed zero.
			return negative ? 0xfff0000000000000ull : 0x7ff0000000000000ull;
		}

		// PTX ISA 9.7.3.15 corner cases (negative normals and subnormals without .ftz are
		// below zero), NaN results 0x7fffffff; .ftz reads subnormal inputs as signed zero.
		std::uint32_t root_corner( bool flush, std::uint32_t a )
		{
			const bool negative = ( a >> 31 ) != 0;
			const auto magnitude = a & 0x7fffffffu;
			if ( magnitude > 0x7f800000u )
			{
				return single_nan;
			}
			if ( flush && magnitude < 0x00800000u )
			{
				return a & 0x80000000u;
			}
			if ( magnitude == 0 )
			{
				return a;
			}
			return negative ? single_nan : a;
		}

		struct half_type
		{
			std::string_view name;
			bool brain{};
			bool pair{};
		};

		// PTX ISA 9.7.4.10 corner cases: ±0 (and, for .ftz.bf16, subnormals) give 1.0,
		// -Inf gives +0, +Inf stays, NaN gives 0x7fff.
		std::uint16_t exponential_corner( bool brain, std::uint16_t a )
		{
			const std::uint16_t infinity = brain ? 0x7f80 : 0x7c00;
			const std::uint16_t one = brain ? 0x3f80 : 0x3c00;
			const auto magnitude = static_cast<std::uint16_t>( a & 0x7fff );
			if ( magnitude > infinity )
			{
				return half_nan;
			}
			if ( magnitude == infinity )
			{
				return ( a & 0x8000 ) != 0 ? 0 : infinity;
			}
			return one;
		}

		void add_double_forms( std::vector<form>& result )
		{
			for ( const bool square_root : { false, true } )
			{
				const std::string spelling
				    = square_root ? "rsqrt.approx.ftz.f64" : "rcp.approx.ftz.f64";
				auto& corner = result.emplace_back(
				    make_form( spelling, make_scalar( 'b', 64 ), "%d, %a" ) );
				std::vector<input> corners;
				for ( const std::uint64_t a :
				    { 0xfff0000000000000ull, 0x800fffff00000000ull,
				        0x8000000000000001ull, 0x8000000000000000ull, 0ull, 1ull,
				        0x000fffffffffffffull, 0x7ff0000000000000ull,
				        0x7ff0000000000001ull, 0x7ff8000000000000ull,
				        0xfff8000012345678ull, 0x7ff0000100000000ull } )
				{
					corners.push_back( { a, 0, 0, 0 } );
				}
				corner.boundaries = with_guards( corners );
				corner.reference = lane_reference(
				    [ square_root ]( const form&, const input& values, std::size_t )
				    { return double_corner( square_root, values.a ); } );
				// The result depends only on a[63:32] and has a zero low word.
				form copy = corner;
				auto& property = result.emplace_back( std::move( copy ) );
				property.declarations = "\t.reg .b64 %e, %f, %t;\n";
				property.body = [ spelling ]( const form& item, std::ostream& out )
				{
					out << "\tand.b64 %t, %raw_b, 0x00000000ffffffff;\n"
					    << "\tand.b64 %f, %a, 0xffffffff00000000;\n\tor.b64 "
					       "%f, %f, %t;\n"
					    << "\tmov.b64 %e, " << output_sentinel << ";\n";
					const std::array<std::string, 2> statements{
					    spelling + " %d, %a;", spelling + " %e, %f;" };
					write_guarded( out, statements,
					    "\txor.b64 %t, %d, %e;\n\tand.b64 %f, %d, "
					    "0x00000000ffffffff;\n"
					    "\tor.b64 %d, %t, %f;\n" );
					write_value( out, item );
					out << "\tst.global.u64 [%out], %value;\n";
				};
				std::vector<input> values;
				std::uint64_t state = square_root ? 7 : 3;
				for ( std::size_t index = 0; index < thread_count / 2; ++index )
				{
					values.push_back( { mix( state ), mix( state ), 0, 0 } );
				}
				property.boundaries = with_guards( values );
				property.reference = []( const form&, std::span<const input> inputs,
				                         std::size_t thread, unsigned guard_mode )
				{
					return is_active( inputs[ thread ], guard_mode )
					    ? 0
					    : output_sentinel & 0xffffffffull;
				};
			}
		}

		void add_root_forms( std::vector<form>& result )
		{
			for ( const bool flush : { false, true } )
			{
				const std::string suffix = flush ? ".ftz.f32" : ".f32";
				auto& corner = result.emplace_back( make_form(
				    "sqrt.approx" + suffix, make_scalar( 'b', 32 ), "%d, %a" ) );
				std::vector<input> corners;
				for ( const std::uint64_t a :
				    { 0xff800000u, 0xbf800000u, 0xff7fffffu, 0x80000000u, 0u,
				        0x7f800000u, 0x7fc00000u, 0xffc12345u, 0x7f812345u } )
				{
					corners.push_back( { a, 0, 0, 0 } );
				}
				for ( const std::uint64_t a : { 0x80000001u, 0x807fffffu } )
				{
					corners.push_back( { a, 0, 0, 0 } );
				}
				if ( flush )
				{
					corners.push_back( { 0x00000001u, 0, 0, 0 } );
					corners.push_back( { 0x007fffffu, 0, 0, 0 } );
				}
				corner.boundaries = with_guards( corners );
				corner.reference = lane_reference(
				    [ flush ]( const form&, const input& values, std::size_t )
				    {
					    return root_corner(
					        flush, static_cast<std::uint32_t>( values.a ) );
				    } );
				// The PTX relative error bound of 2^-23 allows two ULPs from sqrt.rn
				// with matching flush behavior. Skipped instructions also report a mismatch
				// because %d retains the sentinel and %e stays zero.
				form copy = corner;
				auto& property = result.emplace_back( std::move( copy ) );
				property.destination_bits = 32;
				property.declarations = "\t.reg .b32 %e, %t;\n\t.reg .pred %far;\n";
				property.body = [ suffix ]( const form& item, std::ostream& out )
				{
					out << "\tmov.b32 %e, 0;\n";
					const std::array<std::string, 2> statements{
					    "sqrt.approx" + suffix + " %d, %a;",
					    "sqrt.rn" + suffix + " %e, %a;" };
					write_guarded( out, statements,
					    "\tsub.s32 %t, %d, %e;\n\tabs.s32 %t, %t;\n"
					    "\tsetp.gt.u32 %far, %t, 2;\n\tselp.b32 %d, 1, 0, "
					    "%far;\n" );
					write_value( out, item );
					out << "\tst.global.u64 [%out], %value;\n";
				};
				std::vector<input> values;
				std::uint64_t state = flush ? 11 : 5;
				for ( std::size_t index = 0; index < thread_count / 2; ++index )
				{
					// Positive finite values with every exponent, subnormals included.
					auto value = static_cast<std::uint32_t>( mix( state ) )
					    & 0x7fffffffu;
					if ( value >= 0x7f800000u )
					{
						value -= 0x7f800000u;
					}
					values.push_back( { value, 0, 0, 0 } );
				}
				property.boundaries = with_guards( values );
				property.reference = []( const form&, std::span<const input> inputs,
				                         std::size_t thread, unsigned guard_mode )
				{ return is_active( inputs[ thread ], guard_mode ) ? 0 : 1; };
			}
		}

		constexpr std::uint64_t sweep_length = 171;
		static_assert( thread_count * sweep_length >= 0x10000 );

		// On sm_120 all 65536 inputs match ex2.approx.ftz.f32 on the widened
		// value, truncated to f16 or bf16. f16 results >= 2^16 become +Inf.
		void write_model( std::ostream& out, bool brain )
		{
			out << ( brain ? "\tcvt.f32.bf16 %wide, %lane;\n"
			               : "\tcvt.f32.f16 %wide, %lane;\n" )
			    << "\tex2.approx.ftz.f32 %wide, %wide;\n"
			    << ( brain ? "\tcvt.rz.bf16.f32 %model, %wide;\n"
			               : "\tcvt.rz.f16.f32 %model, %wide;\n\tsetp.ge.f32 "
			                 "%overflow, %wide, "
			                 "0f47800000;\n\t@%overflow mov.b16 %model, 31744;\n" );
		}

		void add_exponential_forms( std::vector<form>& result )
		{
			constexpr std::array types{ half_type{ "f16", false, false },
			    half_type{ "f16x2", false, true }, half_type{ "bf16", true, false },
			    half_type{ "bf16x2", true, true } };
			for ( const auto& type : types )
			{
				const unsigned bits = type.pair ? 32 : 16;
				const std::string spelling
				    = std::string( type.brain ? "ex2.approx.ftz." : "ex2.approx." )
				    + std::string( type.name );
				const unsigned target = type.brain ? 90 : 80;
				auto& corner = result.emplace_back(
				    make_form( spelling, make_scalar( 'b', bits ), "%d, %a" ) );
				corner.target = target;
				const std::uint16_t infinity = type.brain ? 0x7f80 : 0x7c00;
				std::vector<std::uint16_t> lanes{ 0, 0x8000, infinity,
				    static_cast<std::uint16_t>( infinity | 0x8000 ),
				    static_cast<std::uint16_t>( infinity | 0x40 ), 0xffff,
				    static_cast<std::uint16_t>( infinity | 1 ) };
				if ( type.brain )
				{
					lanes.insert(
					    lanes.end(), { 0x0001, 0x8001, 0x007f, 0x807f } );
				}
				std::vector<input> corners;
				for ( const auto low : lanes )
				{
					for ( const auto high : lanes )
					{
						if ( !type.pair && high != lanes.front() )
						{
							break;
						}
						corners.push_back( { low
						        | ( type.pair ? std::uint64_t{ high } << 16
						                      : 0 ),
						    0, 0, 0 } );
					}
				}
				corner.boundaries = with_guards( corners );
				corner.reference = lane_reference(
				    [ type ]( const form&, const input& values,
				        std::size_t ) -> std::uint64_t
				    {
					    const auto low = exponential_corner( type.brain,
					        static_cast<std::uint16_t>( values.a ) );
					    if ( !type.pair )
					    {
						    return low;
					    }
					    return low
					        | std::uint64_t{ exponential_corner( type.brain,
					              static_cast<std::uint16_t>(
					                  values.a >> 16 ) ) }
					        << 16;
				    } );
				// An odd multiplier permutes the 16-bit values, so both lanes sweep every input.
				auto& sweep = result.emplace_back(
				    make_form( spelling, make_scalar( 'b', 32 ), "%x, %y", 64 ) );
				sweep.target = target;
				sweep.declarations
				    = std::string( "\t.reg .b32 %count, %y, %pair, %modelled;\n" )
				    + "\t.reg .b" + std::to_string( bits ) + " %x;\n"
				    + "\t.reg .b16 %sweep, %high, %lane, %model, %low_model;\n"
				    + "\t.reg .f32 %wide;\n\t.reg .pred %overflow, %more;\n";
				sweep.instruction = spelling + " %x, %y;";
				sweep.body = [ type, bits ]( const form& item, std::ostream& out )
				{
					out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch "
					       "bra positive;\n"
					    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch "
					       "bra negative;\n"
					    << "\tbra sweep;\npositive:\n\t@!%guard bra "
					       "done;\n\tbra sweep;\n"
					    << "negative:\n\t@%guard bra done;\nsweep:\n"
					    << "\tcvt.u16.u64 %sweep, %raw_a;\n\tmov.u64 %d, 0;\n"
					    << "\tmov.u32 %count, 0;\nnext:\n";
					if ( type.pair )
					{
						out << "\tmul.lo.u16 %high, %sweep, 40503;\n"
						    << "\tmov.b32 %y, {%sweep, %high};\n";
					}
					else
					{
						out << "\tcvt.u32.u16 %y, %sweep;\n";
					}
					if ( bits == 16 )
					{
						out << "\tcvt.u16.u32 %x, %y;\n\t" << item.spelling
						    << " %x, %x;\n"
						    << "\tmov.b16 %lane, %sweep;\n";
						write_model( out, type.brain );
						out << "\txor.b16 %model, %model, %x;\n"
						    << "\tcvt.u64.u16 %value, %model;\n";
					}
					else
					{
						out << '\t' << item.instruction << '\n'
						    << "\tmov.b16 %lane, %sweep;\n";
						write_model( out, type.brain );
						out << "\tmov.b16 %low_model, %model;\n\tmov.b16 "
						       "%lane, %high;\n";
						write_model( out, type.brain );
						out << "\tmov.b32 %modelled, {%low_model, "
						       "%model};\n"
						    << "\txor.b32 %modelled, %modelled, %x;\n"
						    << "\tcvt.u64.u32 %value, %modelled;\n";
					}
					out << "\tor.b64 %d, %d, %value;\n"
					    << "\tadd.u16 %sweep, %sweep, 1;\n\tadd.u32 %count, "
					       "%count, 1;\n"
					    << "\tsetp.lt.u32 %more, %count, " << sweep_length
					    << ";\n\t@%more bra next;\n";
					write_result( out, item );
				};
				for ( std::uint64_t thread = 0; thread < thread_count; ++thread )
				{
					sweep.boundaries.push_back(
					    { thread * sweep_length, 0, 0, thread % 2 } );
				}
				sweep.reference = lane_reference(
				    []( const form&, const input&, std::size_t ) -> std::uint64_t
				    { return 0; } );
			}
		}
	}

	std::vector<form> approximation_forms()
	{
		std::vector<form> result;
		add_double_forms( result );
		add_root_forms( result );
		add_exponential_forms( result );
		return result;
	}
}
