#include "machine.hh"

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <string_view>

namespace kerneldec::semantics
{
	namespace
	{
		// Excerpts of nvdisasm -c output from the paired CUDA 13.5 probe modules.
		constexpr std::string_view fp4_entry
		    = "probe_32059 fma.rn.satfinite.e4m3x4.e2m1p4x4.e2m1x4\n";
		constexpr std::string_view fp4_original = R"(
	.section	.text.probe_32059,"ax",@progbits
probe_32059:
.text.probe_32059:
        /*01b0*/                   QFMA4.E4M3x4.E2M1x4.E2M1x4.SATFINITE R0, R0.N6420, R9.N3210, R6.B3210 ;
        /*01f0*/                   QFMA4.E4M3x4.E2M1x4.E2M1x4.SATFINITE R0, R0.N6420, R9.N3210, R6.B3210 ;
)";
		constexpr std::string_view fp4_recompiled = R"(
.text.probe_32059:
        /*0190*/               @P0 QFMA4.E4M3x4.E2M1x4.E2M1x4.SATFINITE R2, R0.N6420, R11.N3210, R8.B3210 ;
        /*0200*/                   QFMA4.E4M3x4.E2M1x4.E2M1x4.SATFINITE R2, R0.N6420, R11.N3210, R8.B3210 ;
        /*0270*/               @P0 QFMA4.E4M3x4.E2M1x4.E2M1x4.SATFINITE R2, R0.N6420, R11.N3210, R8.B3210 ;
)";

		std::optional<std::size_t> compare( std::string_view entries,
		    std::string_view original, std::string_view recompiled )
		{
			std::istringstream manifest{ std::string( entries ) };
			std::istringstream before{ std::string( original ) };
			std::istringstream after{ std::string( recompiled ) };
			std::ostringstream diagnostics;
			const auto count = compare_machine( manifest, before, after, diagnostics );
			if ( !count )
			{
				EXPECT_FALSE( diagnostics.view().empty() );
			}
			return count;
		}
	}

	TEST( MachineComparison, IgnoresRegisterAllocationGuardsAndRepetitionButNotNibbleOrder )
	{
		EXPECT_EQ( compare( fp4_entry, fp4_original, fp4_recompiled ), 1u );
		constexpr std::string_view swapped = R"(
.text.probe_32059:
        /*0190*/               @P0 QFMA4.E4M3x4.E2M1x4.E2M1x4.SATFINITE R2, R0.N3210, R11.N6420, R8.B3210 ;
)";
		EXPECT_FALSE( compare( fp4_entry, fp4_original, swapped ) );
	}

	TEST( MachineComparison, DoesNotBorrowInstructionsFromAnotherSection )
	{
		constexpr std::string_view entries
		    = "probe_24684 multimem.ld_reduce.acquire.cta.global.min.v8.e5m2\r\n";
		constexpr std::string_view original = R"(
.text.probe_24684:
        /*0190*/                   LDGMC.E.MIN.E5M2x8.RN.STRONG.SYS R6, [R2.64+URZ+0x10] ;
)";
		constexpr std::string_view recompiled = R"(
.text.probe_24684:
        /*05b0*/              @!P0 LDGMC.E.MIN.E5M2x8.RN.STRONG.SYS R4, [R2.64+URZ+0x10] ;
)";
		EXPECT_EQ( compare( entries, original, recompiled ), 1u );
		std::string changed( recompiled );
		changed.replace( changed.find( ".SYS" ), 4, ".GPU" );
		EXPECT_FALSE( compare( entries, original, changed ) );
		constexpr std::string_view neighbor = R"(
.text.probe_24683:
        /*0230*/                   LDGMC.E.MIN.E5M2x8.RN.STRONG.SYS R6, [R2.64+URZ] ;
)";
		EXPECT_FALSE( compare( entries, original, neighbor ) );
		const auto empty = std::string( ".text.probe_24684:\n" ) + std::string( neighbor );
		EXPECT_FALSE( compare( entries, empty, empty ) );
	}

	TEST( MachineComparison, CountsWarpgroupSequenceOnceAndRequiresItsMultiply )
	{
		constexpr std::string_view entries
		    = "probe_30334 wgmma.fence.sync.aligned\n"
		      "probe_30334 wgmma.mma_async.sync.aligned.m64n96k32.s32.u8.u8\n"
		      "probe_30334 wgmma.commit_group.sync.aligned\n"
		      "probe_30334 wgmma.wait_group.sync.aligned\n";
		constexpr std::string_view original = R"(
.text.probe_30334:
        /*0480*/                   WARPGROUP.ARRIVE ;
        /*0490*/                   IGMMA.64x96x32.U8.U8 R24, R72, gdesc[UR4], R24, gsb0 ;
        /*04b0*/                   WARPGROUP.DEPBAR.LE gsb0, 0x0 ;
)";
		constexpr std::string_view recompiled = R"(
.text.probe_30334:
        /*0460*/                   WARPGROUP.ARRIVE ;
        /*0470*/                   IGMMA.64x96x32.U8.U8 R24, R72, gdesc[UR4], R24, gsb0 ;
        /*0480*/                   WARPGROUP.DEPBAR.LE gsb0, 0x0 ;
)";
		EXPECT_EQ( compare( entries, original, recompiled ), 1u );
		constexpr std::string_view controls = R"(
.text.probe_30334:
        /*0460*/                   WARPGROUP.ARRIVE ;
        /*0480*/                   WARPGROUP.DEPBAR.LE gsb0, 0x0 ;
)";
		EXPECT_FALSE( compare( entries, controls, controls ) );
		const auto lost_wait = recompiled.substr( 0, recompiled.find( "/*0480*/" ) );
		EXPECT_FALSE( compare( entries, original, lost_wait ) );
	}

	TEST( MachineComparison, StandaloneControlsNeedNoMultiply )
	{
		constexpr std::string_view entries = "probe_29853 wgmma.fence.sync.aligned\n"
		                                     "probe_29855 wgmma.wait_group.sync.aligned\n";
		constexpr std::string_view controls = R"(
.text.probe_29855:
        /*0480*/                   WARPGROUP.DEPBAR.LE gsb0, 0x0 ;
.text.probe_29853:
        /*0460*/                   WARPGROUP.ARRIVE ;
)";
		EXPECT_EQ( compare( entries, controls, controls ), 2u );
		EXPECT_FALSE( compare(
		    entries, controls, controls.substr( controls.find( ".text.probe_29853:" ) ) ) );
	}

	TEST( MachineComparison, RequiresEachTensorOperationAndItsModifiers )
	{
		constexpr std::string_view entries
		    = "probe_1 tcgen05.mma.ws.cta_group::1.kind::f16\n"
		      "probe_1 tcgen05.ld.red.sync.aligned.32x32b.x2.u32.min\n";
		constexpr std::string_view code
		    = ".text.probe_1:\n/*0010*/ UTCHMMA.WS ;\n/*0020*/ LDTM.STAT.x2.MIN ;\n";
		EXPECT_EQ( compare( entries, code, code ), 1u );
		const auto missing = code.substr( 0, code.find( "/*0020*/" ) );
		EXPECT_FALSE( compare( entries, missing, missing ) );
		std::string changed( code );
		changed.replace( changed.find( "MIN" ), 3, "MAX" );
		EXPECT_FALSE( compare( entries, code, changed ) );
	}

	TEST( MachineComparison, DoesNotUseATensorLoadToSatisfyAStoreOrAReduction )
	{
		constexpr std::string_view code
		    = ".text.probe_1:\n/*0010*/ UTMALDG.1D ;\n/*0020*/ STG.E.64 ;\n";
		EXPECT_FALSE(
		    compare( "probe_1 cp.async.bulk.tensor.1d.global.shared::cta.bulk_group\n",
		        code, code ) );
		EXPECT_FALSE(
		    compare( "probe_1 multimem.red.relaxed.cta.global.add.v2.f32\n", code, code ) );
		EXPECT_EQ( compare( "probe_1 cp.async.bulk.tensor.1d.shared::cluster.global."
		                    "mbarrier::complete_tx::bytes\n",
		               code, code ),
		    1u );
	}

	TEST( MachineComparison, DistinguishesUnselectedShardsFromInvalidManifests )
	{
		EXPECT_EQ( compare( "probe_1 tcgen05.fence::before_thread_sync\n"
		                    "probe_2 tcgen05.wait::ld.sync.aligned\nprobe_3 setp.eq.u32\n",
		               fp4_original, fp4_recompiled ),
		    0u );
		EXPECT_FALSE( compare( "", fp4_original, fp4_recompiled ) );
		EXPECT_FALSE( compare( "probe_32059\tfma.rn.satfinite.e4m3x4.e2m1p4x4.e2m1x4\n",
		    fp4_original, fp4_recompiled ) );
	}
}
