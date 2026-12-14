#include "memory_roundtrip.hh"

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <string_view>

namespace kerneldec::semantics
{
	namespace
	{
		TEST( MemoryRoundtrip, FindsHintedLoadInsideSingleLineAsm )
		{
			constexpr auto entries = "k ld.weak.global.L1::evict_last.L2::128B.b128\n";
			constexpr auto original = R"(.entry k() {
				ld.weak.global.L1::evict_last.L2::128B.b128 %v, [%p];
			})";
			constexpr auto recompiled = R"(.visible .entry k() {
				{ .reg .b128 v; ld.weak.global.L1::evict_last.L2::128B.b128 v, [%2]; mov.b128 {%0, %1}, v; }
			})";
			std::ostringstream errors, report;
			EXPECT_TRUE( check_memory_roundtrip(
			    entries, original, recompiled, errors, report ) )
			    << errors.str();
			EXPECT_NE( report.str().find( "checked 1, exact 1, normalized 0" ),
			    std::string::npos );
		}

		TEST( MemoryRoundtrip, RejectsLostModifiersAndWidthChanges )
		{
			const auto reject = []( std::string before, std::string after )
			{
				SCOPED_TRACE( before + " -> " + after );
				std::ostringstream errors, report;
				EXPECT_FALSE( check_memory_roundtrip( "k " + before + "\n",
				    ".entry k() { " + before + " %r, [%p]; }",
				    ".entry k() { " + after + " %r, [%p]; }", errors, report ) );
				EXPECT_NE(
				    errors.str().find( "k missing " + before ), std::string::npos );
			};
			reject( "ld.global.L1::evict_last.u32", "ld.global.u32" );
			reject( "ld.global.L2::cache_hint.u32", "ld.global.u32" );
			reject( "ld.global.L2::256B.u32", "ld.global.u32" );
			reject( "ld.acquire.cta.global.b8", "ld.relaxed.cta.b8" );
			reject( "ld.acquire.cta.global.b8", "ld.acquire.gpu.b8" );
			reject( "ld.global.cg.nc.u32", "ld.global.nc.u32" );
			reject( "ld.global.ca.nc.u32", "ld.global.ca.u32" );
			reject( "ld.volatile.global.u32", "ld.global.u32" );
			reject( "ld.mmio.relaxed.sys.global.u32", "ld.relaxed.sys.global.u32" );
			reject( "ld.global.cs.v2.u32", "ld.global.cs.u64" );
			reject( "ld.global.cg.u16", "ld.global.cg.b32" );
		}

		TEST( MemoryRoundtrip, MatchesOnlyKnownLowerings )
		{
			constexpr auto entries = "k ld.acquire.cta.global.b8\n"
			                         "k st.release.gpu.shared::cta.u32\n"
			                         "k ld.volatile.shared::cta.f32\n"
			                         "k ld.weak.global.L1::evict_last.u32\n"
			                         "k ld.global.nc.ca.L2::cache_hint.v8.u32\n";
			constexpr auto original = R"(.entry k() {
				ld.acquire.cta.global.b8 %r, [%p];
				st.release.gpu.shared::cta.u32 [%p], %r;
				ld.volatile.shared::cta.f32 %r, [%p];
				ld.weak.global.L1::evict_last.u32 %r, [%p];
				ld.global.nc.ca.L2::cache_hint.v8.u32 {_, _, _, _, _, %r, _, _}, [%p], %policy;
			})";
			constexpr auto recompiled = R"(.entry k() {
				ld.acquire.cta.b8 %r, [%p];
				st.release.gpu.b32 [%p], %r;
				ld.volatile.shared.u32 %r, [%p];
				ld.global.L1::evict_last.b32 %r, [%p];
				ld.global.ca.nc.L2::cache_hint.v8.u32 {_, _, _, _, _, %r, _, _}, [%p], %policy;
			})";
			std::ostringstream errors, report;
			EXPECT_TRUE( check_memory_roundtrip(
			    entries, original, recompiled, errors, report ) )
			    << errors.str();
			EXPECT_NE( report.str().find( "checked 5, exact 0, normalized 5" ),
			    std::string::npos );
			EXPECT_EQ( normalized_memory_opcode( "ldu.global.v2.s16" ),
			    normalized_memory_opcode( "ld.global.v2.u16" ) );
		}

		TEST( MemoryRoundtrip, RequiresRawOriginalAndSameKernel )
		{
			constexpr auto entries = "k ld.global.cg.u32\nother ret\n";
			constexpr auto original
			    = ".entry k() { ld.global.cg.u32 %r, [%p]; } .entry other() { ret; }";
			constexpr auto misplaced = R"(.entry k() {
				// ld.global.cg.u32 %r, [%p];
				ret;
			}
			.func helper() { ld.global.cg.u32 %r, [%p]; }
			.entry other() { ld.global.cg.u32 %r, [%p]; })";
			std::ostringstream errors, report;
			EXPECT_FALSE( check_memory_roundtrip(
			    entries, original, misplaced, errors, report ) );
			EXPECT_FALSE( check_memory_roundtrip(
			    entries, misplaced, original, errors, report ) );
			EXPECT_FALSE( check_memory_roundtrip( entries,
			    ".entry k() { ld.global.cg.b32 %r, [%p]; }", original, errors,
			    report ) );
		}

		TEST( MemoryRoundtrip, SkipsAbiTransfersAndPlainButNotHintedVectors )
		{
			constexpr auto entries = "k ld.global.v2.u32\nk st.weak.global.b32\n"
			                         "k ld.param.ca.u32\nk st.param::func.wb.u32\n";
			constexpr auto original = R"(.entry k() {
				ld.global.v2.u32 {%a, %a}, [%p]; st.weak.global.b32 [%p], %a;
				ld.param.ca.u32 %r, [in]; st.param::func.wb.u32 [out], %r;
			})";
			constexpr auto after = ".entry k() { ld.global.u32 %a, [%p+4]; }";
			std::ostringstream errors, report;
			EXPECT_TRUE(
			    check_memory_roundtrip( entries, original, after, errors, report ) )
			    << errors.str();
			EXPECT_NE( report.str().find( "skipped plain 2" ), std::string::npos );
			EXPECT_FALSE( check_memory_roundtrip( "k ld.global.L1::evict_last.v2.u32\n",
			    ".entry k() { ld.global.L1::evict_last.v2.u32 {%a, %a}, [%p]; }", after,
			    errors, report ) );
		}
	}
}
