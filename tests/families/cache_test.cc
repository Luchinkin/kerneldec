#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .b32 %a, %b; .reg .b64 %x, %y; .reg .f32 %f; .reg .pred %p;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset
			    = text.find( offending, text.find( "{\n" ) + registers.size() );
			ASSERT_NE( offset, std::string::npos );
			EXPECT_EQ( error.span.offset, offset );
			EXPECT_EQ( error.span.length, offending.size() );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, offending, message );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			const auto text = module_text( body, version, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, offending, message );
		}

		ir::kernel lift_kernel( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body, std::string_view target = "sm_80" )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST( CacheDecode, RejectsUnsupportedLevelsSpacesAndPriorities )
		{
			const std::pair<std::string_view, std::string_view> modifiers[]{
			    { "prefetch.shared.L1 [%x];", ".shared" },
			    { "prefetch.local.L2::evict_last [%x];", ".L2::evict_last" },
			    { "prefetch.L2::evict_normal [%x];", ".L2::evict_normal" },
			    { "prefetchu.L2 [%x];", ".L2" },
			    { "prefetchu.global.L1 [%x];", ".global" },
			    { "prefetch.local.L1::32B.valid_addr [%x];", ".L1::32B" },
			    { "prefetch.const.L1 [%x];", ".L1" },
			    { "prefetch.param.L2 [%x];", ".L2" },
			    { "prefetch.global.tensormap [%x];", ".tensormap" },
			    { "prefetch.global.L1.L2 [%x];", ".L2" },
			    { "applypriority.global.L2::evict_last [%x], 128;", ".L2::evict_last" },
			    { "createpolicy.range.global.fabric.L2::evict_last.b64 %x, [%x], 1, 2;",
			        ".fabric" },
			    { "createpolicy.fractional.L2::evict_last.L2::evict_normal.b64 %x;",
			        ".L2::evict_normal" },
			    { "createpolicy.cvt.L2.L2::evict_last.b64 %x, %y;", ".L2::evict_last" },
			};
			for ( const auto& [ body, modifier ] : modifiers )
			{
				SCOPED_TRACE( body );
				expect_parse_error( body, modifier,
				    "unsupported modifier '" + std::string( modifier ) + "'" );
			}
			expect_parse_error( "prefetch.global [%x];", "prefetch.global",
			    "expected cache level in 'prefetch.global'" );
			expect_parse_error( "createpolicy.fractional.b64 %x;",
			    "createpolicy.fractional.b64",
			    "expected eviction priority in 'createpolicy.fractional.b64'" );
			expect_parse_error( "applypriority.global.L2::evict_normal [%x] 128;",
			    "128", "expected ','" );
		}

		TEST( CacheLift, ChecksTargetsSizesAndOperandWidths )
		{
			expect_lift_error( "prefetch.global.L2::evict_last [%x];",
			    "prefetch.global.L2::evict_last",
			    "'prefetch.global.L2::evict_last' requires sm_80 or newer", "9.5",
			    "sm_75" );
			expect_lift_error( "applypriority.L2::evict_normal [%x], 128;",
			    "applypriority.L2::evict_normal",
			    "'applypriority.L2::evict_normal' requires PTX 7.4 or newer", "7.3" );
			expect_lift_error( "applypriority.L2::evict_normal [%x], 64;", "64",
			    "applypriority size must be the integer 128" );
			expect_lift_error( "createpolicy.fractional.L2::evict_last.b32 %a;",
			    "createpolicy.fractional.L2::evict_last.b32",
			    "'createpolicy.fractional.L2::evict_last.b32' does not support type "
			    ".b32" );
			expect_lift_error( "createpolicy.fractional.L2::evict_last.b64 %a;", "%a",
			    "expected a 64-bit register" );
			expect_lift_error( "createpolicy.fractional.L2::evict_last.b64 %x, %y;",
			    "%y", "expected a 32-bit floating-point or bit-size register" );
			expect_lift_error( "createpolicy.range.L2::evict_last.b64 %x, [%x], 1, %y;",
			    "%y", "expected a 32-bit integer or bit-size register" );
			expect_lift_error(
			    "prefetch.L1 [%a];", "%a", "expected a 64-bit address register" );
		}

		TEST( CacheLift, ChecksTensorMapParameters )
		{
			expect_lift_error( "prefetch.param.tensormap [%x];",
			    "prefetch.param.tensormap",
			    "'prefetch.param.tensormap' requires sm_90 or newer" );
			expect_lift_error( "prefetch.param.tensormap [%a];", "%a",
			    "expected a 64-bit address register", "9.5", "sm_90" );
			expect_contains( emit( "prefetch.param.tensormap [%x];", "sm_90" ),
			    "asm volatile(\"prefetch.param.tensormap [%0];" );
		}

		TEST( CacheLift, LowersHintsToStatementsWithTheirAddresses )
		{
			const auto kernel = lift_kernel(
			    "prefetch.local.L1 [%a+8];\nprefetchu.L1 [%x];\n"
			    "createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %y, "
			    "[%x], "
			    "%a, 4096;\ncreatepolicy.fractional.L2::evict_normal.b64 %x, "
			    "0f3F000000;" );
			const auto& local
			    = std::get<ir::prefetch>( kernel.statements[ 0 ].operation );
			EXPECT_EQ( local.space, ir::address_space::local );
			EXPECT_EQ( local.level, ir::prefetch_level::level1 );
			EXPECT_FALSE( local.uniform );
			const auto& uniform
			    = std::get<ir::prefetch>( kernel.statements[ 1 ].operation );
			EXPECT_TRUE( uniform.uniform );
			EXPECT_EQ( uniform.space, ir::address_space::generic );
			const auto& range
			    = std::get<ir::create_policy>( kernel.statements[ 2 ].operation );
			EXPECT_EQ( range.destination.index, 3u );
			EXPECT_EQ( range.kind, ir::policy_kind::range );
			EXPECT_EQ( range.space, ir::address_space::global );
			EXPECT_EQ( range.primary, ir::eviction_priority::evict_first );
			EXPECT_EQ( range.secondary, ir::eviction_priority::evict_unchanged );
			const auto& fractional
			    = std::get<ir::create_policy>( kernel.statements[ 3 ].operation );
			EXPECT_EQ( fractional.kind, ir::policy_kind::fractional );
			EXPECT_FALSE( fractional.secondary );
			ASSERT_TRUE( fractional.fraction );
			EXPECT_EQ(
			    std::get<ir::constant>(
			        kernel.expressions.at( fractional.fraction->index ).operation )
			        .value,
			    0x3f000000u );
		}

		TEST( CacheRender, SpellsPrefetchesWithCudaPtxAndOtherHintsInAsm )
		{
			const auto output = emit(
			    "prefetch.global.L1 [%x];\nprefetch.global.L2::evict_normal [%x];\n"
			    "prefetchu.L1 [%x];\n@%p prefetch.local.L2 [%a];\n"
			    "applypriority.global.L2::evict_normal [%x], 128;" );
			expect_contains( output, "\n#include <cuda/ptx>\n" );
			expect_contains(
			    output, "cuda::ptx::prefetch_L1(__cvta_global_to_generic(kd_r2));" );
			expect_contains( output,
			    "cuda::ptx::prefetch_L2_evict_normal(__cvta_global_to_generic(kd_r2))"
			    ";" );
			expect_contains( output,
			    "asm volatile(\"prefetchu.L1 [%0];\" : : "
			    "\"l\"(kd_r2) : \"memory\");" );
			expect_contains( output,
			    "if (kd_r5) asm volatile(\"prefetch.local.L2 [%0];\" : : \"l\"(" );
			expect_contains( output,
			    "asm volatile(\"applypriority.global.L2::evict_normal [%0], 128;\" : : "
			    "\"l\"(kd_r2) : \"memory\");" );
		}

		TEST( CacheRender, SpellsCreatepolicyAsTheIdenticalInstruction )
		{
			const auto output = emit(
			    "createpolicy.fractional.L2::evict_last.L2::evict_first.b64 %x, %f;\n"
			    "createpolicy.fractional.L2::evict_unchanged.b64 %y;\n"
			    "createpolicy.range.global.L2::evict_normal.b64 %x, [%y], %a, 4096;\n"
			    "createpolicy.cvt.L2.b64 %x, %y;" );
			EXPECT_EQ( output.find( "cuda/ptx" ), std::string::npos );
			expect_contains( output,
			    "asm(\"createpolicy.fractional.L2::evict_last.L2::evict_first.b64 %0, "
			    "%1;\" : \"=l\"(kd_r2) : \"f\"(__uint_as_float(kd_r4)));" );
			expect_contains( output,
			    "asm(\"createpolicy.fractional.L2::evict_unchanged.b64 %0;\" : "
			    "\"=l\"(kd_r3));" );
			expect_contains( output,
			    "asm(\"createpolicy.range.global.L2::evict_normal.b64 %0, [%1], %2, "
			    "%3;\" : \"=l\"(kd_r2) : \"l\"(kd_r3), \"r\"(kd_r0), "
			    "\"r\"(std::uint32_t{4096u}));" );
			expect_contains( output,
			    "asm(\"createpolicy.cvt.L2.b64 %0, %1;\" : \"=l\"(kd_r2) : "
			    "\"l\"(kd_r3));" );
		}

		TEST( CacheRender, SpellsFabricRangePolicyAsTheIdenticalInstruction )
		{
			const auto output
			    = emit( "createpolicy.range.fabric.L2::evict_last.L2::evict_"
			            "first.b64 %x, [%a, %y], %b, 32;",
			        "sm_100" );
			expect_contains( output,
			    "asm(\"createpolicy.range.fabric.L2::evict_last.L2::evict_first.b64 "
			    "%0, [%1, %2], %3, %4;\" : \"=l\"(kd_r2) : \"r\"(kd_r0), "
			    "\"l\"(kd_r3), \"r\"(kd_r1), \"r\"(std::uint32_t{32u}));" );
			expect_lift_error(
			    "createpolicy.range.fabric.L2::evict_last.b64 %x, [%a, %y], 1, "
			    "2;",
			    "createpolicy.range.fabric.L2::evict_last.b64",
			    "'createpolicy.range.fabric.L2::evict_last.b64' requires PTX 9.4 or "
			    "newer",
			    "9.3", "sm_100" );
			expect_lift_error(
			    "createpolicy.range.fabric.L2::evict_last.b64 %x, [%a, %y], 1, "
			    "2;",
			    "createpolicy.range.fabric.L2::evict_last.b64",
			    "'createpolicy.range.fabric.L2::evict_last.b64' requires sm_100 or "
			    "newer",
			    "9.4", "sm_90" );
			expect_lift_error(
			    "createpolicy.range.fabric.L2::evict_last.b64 %x, [%y, %y], 1, "
			    "2;",
			    "%y", "expected a 32-bit integer or bit-size register", "9.5",
			    "sm_100" );
			expect_parse_error(
			    "createpolicy.range.fabric.L2::evict_last.b64 %x, [%a, 8], 1, "
			    "2;",
			    "8", "expected a symbol name" );
		}
	}
}
