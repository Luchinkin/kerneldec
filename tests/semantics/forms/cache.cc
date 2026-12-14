#include "families.hh"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
		// Prefetch and applypriority have no architectural effect (PTX ISA 9.7.10.16/17).
		// Both guard paths must report the original input.
		std::uint64_t own_word( const form&, std::span<const input> launch_inputs,
		    std::size_t thread, unsigned )
		{
			return launch_inputs[ thread ].a;
		}

		void hint_form( std::vector<form>& result, std::string spelling,
		    std::string_view setup, std::string_view operands,
		    std::string declarations = {} )
		{
			auto& item = result.emplace_back( make_form(
			    std::move( spelling ), make_scalar( 'u', 64 ), operands, 64 ) );
			item.declarations = std::move( declarations );
			item.boundaries = standard_boundaries( 64 );
			item.body = [ setup = std::string( setup ) ](
			                const form& hinted, std::ostream& out )
			{
				out << setup;
				write_dispatch( out, hinted.instruction );
				out << "done:\n\tld.global.u64 %value, [%in];\n\tst.global.u64 "
				       "[%out], "
				       "%value;\n";
			};
			item.reference = own_word;
		}

		void prefetch_forms( std::vector<form>& result )
		{
			constexpr std::string_view generic = "\tmov.u64 %memory, %in;\n";
			constexpr std::string_view global = "\tcvta.to.global.u64 %memory, %in;\n";
			for ( const std::string_view level : { ".L1", ".L2" } )
			{
				hint_form( result, "prefetch.global" + std::string( level ), global,
				    "[%memory+8]" );
				hint_form( result, "prefetch" + std::string( level ), generic,
				    "[%memory]" );
				hint_form( result, "prefetch.local" + std::string( level ),
				    "\tmov.u64 %memory, hint_scratch;\n", "[%memory+16]",
				    "\t.local .align 16 .b8 hint_scratch[32];\n" );
			}
			for ( const std::string_view priority : { "evict_last", "evict_normal" } )
			{
				hint_form( result, "prefetch.global.L2::" + std::string( priority ),
				    global, "[%memory]" );
			}
			hint_form( result, "prefetchu.L1", generic, "[%memory+24]" );
			// PTX 9.4 `.L1::32B.valid_addr` and PTX 8.0 `.tensormap` (sm_90): a tensor map lives
			// in the .const or kernel-parameter window.
			hint_form(
			    result, "prefetch.global.L1::32B.valid_addr", global, "[%memory+8]" );
			result.back().target = 90;
			hint_form( result, "prefetch.L1::32B.valid_addr", generic, "[%memory]" );
			result.back().target = 90;
			const auto constant_form = [ &result ]( std::string spelling,
			                               bool generic_address, bool symbol_operand )
			{
				const auto tensormap
				    = "cache_tensormap_" + std::to_string( result.size() );
				std::string setup = "\tmov.u64 %memory, " + tensormap + ";\n";
				if ( generic_address )
				{
					setup += "\tcvta.const.u64 %memory, %memory;\n";
				}
				hint_form( result, std::move( spelling ), setup,
				    symbol_operand ? "[" + tensormap + "+64]" : "[%memory]" );
				result.back().target = 90;
				result.back().module_declarations
				    = ".const .align 64 .b8 " + tensormap + "[128];\n";
			};
			constant_form( "prefetch.const.tensormap", false, false );
			constant_form( "prefetch.const.tensormap", false, true );
			constant_form( "prefetch.tensormap", true, false );
			for ( const bool direct : { false, true } )
			{
				hint_form( result, "prefetch.param.tensormap",
				    direct ? "" : "\tmov.u64 %memory, payload;\n",
				    direct ? "[payload]" : "[%memory]" );
				result.back().target = 90;
				result.back().tensor_map = tensor_map_storage::parameter;
			}
			// The address must be 128-byte aligned; rounding down stays in the input buffer.
			const std::string aligned = "\tand.b64 %memory, %in, -128;\n";
			hint_form(
			    result, "applypriority.L2::evict_normal", aligned, "[%memory], 128" );
			hint_form( result, "applypriority.global.L2::evict_normal",
			    aligned + "\tcvta.to.global.u64 %memory, %memory;\n",
			    "[%memory], 128" );
		}

		// __l2_evict_t encodings of the createpolicy priorities in libcu++
		// (cuda/__annotated_ptr/createpolicy.h): unchanged 0, first 1, last 2, normal 3.
		struct priority
		{
			std::string_view name;
			std::uint64_t code{};
		};

		constexpr std::array<priority, 4> primaries{ { { "evict_last", 2 },
		    { "evict_normal", 3 }, { "evict_first", 1 }, { "evict_unchanged", 0 } } };
		constexpr std::array<priority, 3> secondaries{
		    { { "", 0 }, { "evict_first", 1 }, { "evict_unchanged", 0 } } };

		std::string qualifiers( const priority& primary, const priority& secondary )
		{
			auto text = ".L2::" + std::string( primary.name );
			if ( !secondary.name.empty() )
			{
				text += ".L2::" + std::string( secondary.name );
			}
			return text;
		}

		// Fractional policies, measured on sm_120 and matching libcu++'s interleaved
		// descriptor: ceil(16 * fraction) - 1 at bit 52 for fractions away from k/16
		// boundaries (hardware quantizes the fraction more coarsely just above them).
		std::uint64_t fractional_policy(
		    const priority& primary, const priority& secondary, float fraction )
		{
			const auto steps
			    = static_cast<std::uint64_t>( std::ceil( fraction * 16.0f ) ) - 1;
			return steps << 52 | secondary.code << 56 | primary.code << 57 | 2ull << 59;
		}

		std::string float_literal( float value )
		{
			std::uint32_t bits{};
			std::memcpy( &bits, &value, sizeof bits );
			constexpr char digits[] = "0123456789ABCDEF";
			std::string text = "0f";
			for ( int shift = 28; shift >= 0; shift -= 4 )
			{
				text += digits[ ( bits >> shift ) & 0xf ];
			}
			return text;
		}

		void policy_form( std::vector<form>& result, std::string spelling,
		    std::string_view operands, std::string_view setup, std::uint64_t expected,
		    std::string_view after = {} )
		{
			auto& item = result.emplace_back( make_form(
			    std::move( spelling ), make_scalar( 'b', 64 ), operands, 64 ) );
			item.declarations = "\t.reg .f32 %fraction;\n\t.reg .b32 %primary, %total, "
			                    "%endpoint;\n";
			item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
			item.body = [ setup = std::string( setup ), after = std::string( after ) ](
			                const form& created, std::ostream& out )
			{
				out << setup;
				write_dispatch( out, created.instruction );
				out << "done:\n" << after << "\tst.global.u64 [%out], %d;\n";
			};
			item.reference = lane_reference( [ expected ]( const form&, const input&,
			                                     std::size_t ) { return expected; } );
		}

		void create_policy_forms( std::vector<form>& result )
		{
			constexpr std::array<float, 10> fractions{
			    1.0f, 0.5f, 0.25f, 0.0625f, 0.75f, 0.9375f, 0.1f, 0.3f, 0.6f, 0.85f };
			for ( const auto& primary : primaries )
			{
				for ( const auto& secondary : secondaries )
				{
					const auto names = qualifiers( primary, secondary );
					const auto fractional
					    = "createpolicy.fractional" + names + ".b64";
					policy_form( result, fractional, "%d", {},
					    fractional_policy( primary, secondary, 1.0f ) );
					const auto chosen
					    = fractions[ result.size() % fractions.size() ];
					policy_form( result, fractional, "%d, %fraction",
					    "\tmov.f32 %fraction, " + float_literal( chosen )
					        + ";\n",
					    fractional_policy( primary, secondary, chosen ) );
					// For one-byte ranges, sm_120 encodes address bits 12..18 at bit 44.
					// XOR them out on both sides of the instruction to compare only
					// address-independent fields and preserve the sentinel on a false guard.
					const auto range_policy = 1ull << 37 | secondary.code << 56
					    | primary.code << 57 | 3ull << 59;
					constexpr std::string_view block
					    = "\tshr.u64 %value, %memory, 12;\n\tand.b64 %value, "
					      "%value, 127;\n"
					      "\tshl.b64 %value, %value, 44;\n\txor.b64 %d, %d, "
					      "%value;\n";
					policy_form( result,
					    "createpolicy.range.global" + names + ".b64",
					    "%d, [%memory], %primary, %total",
					    "\tcvta.to.global.u64 %memory, %in;\n\tmov.b32 "
					    "%primary, 1;\n"
					    "\tmov.b32 %total, 1;\n"
					        + std::string( block ),
					    range_policy, "\txor.b64 %d, %d, %value;\n" );
					policy_form( result, "createpolicy.range" + names + ".b64",
					    "%d, [%memory+8], 1, 1",
					    "\tmov.u64 %memory, %in;\n" + std::string( block ),
					    range_policy, "\txor.b64 %d, %d, %value;\n" );
					// Measured on sm_120 (PTX 9.4, sm_100): the fabric policy is the range
					// policy of the offset; the logical endpoint does not enter it.
					policy_form( result,
					    "createpolicy.range.fabric" + names + ".b64",
					    "%d, [%endpoint, %memory], %primary, 1",
					    "\tmov.u64 %memory, %in;\n\tcvt.u32.u64 %endpoint, "
					    "%raw_a;\n"
					    "\tmov.b32 %primary, 1;\n"
					        + std::string( block ),
					    range_policy, "\txor.b64 %d, %d, %value;\n" );
					auto& fabric = result.back();
					fabric.target = 100;
					fabric.boundaries.clear();
					for ( const std::uint64_t endpoint :
					    { 0ull, 1ull, 7ull, 0x12345678ull, 0xffffffffull } )
					{
						fabric.boundaries.push_back(
						    { endpoint, 0, 0, 0 } );
						fabric.boundaries.push_back(
						    { endpoint, 0, 0, 1 } );
					}
				}
			}
			for ( const auto fraction : fractions )
			{
				policy_form( result, "createpolicy.fractional.L2::evict_last.b64",
				    "%d, " + float_literal( fraction ), {},
				    fractional_policy(
				        primaries[ 0 ], secondaries[ 0 ], fraction ) );
			}
			// createpolicy.cvt returned its 64-bit operand unchanged for 65536 sampled values
			// on sm_120, including every libcu++ access property.
			auto& converted = result.emplace_back( make_form(
			    "createpolicy.cvt.L2.b64", make_scalar( 'b', 64 ), "%d, %raw_a", 64 ) );
			converted.boundaries = standard_boundaries( 64 );
			converted.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return values.a; } );
		}
	}

	std::vector<form> cache_forms()
	{
		std::vector<form> result;
		prefetch_forms( result );
		create_policy_forms( result );
		return result;
	}
}
