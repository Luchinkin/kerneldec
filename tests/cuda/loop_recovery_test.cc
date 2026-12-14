#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace kerneldec::cuda
{
	namespace
	{
		std::string readable( std::string_view registers, std::string_view body )
		{
			const auto text
			    = ".version 9.5\n.target sm_80\n.address_size 64\n"
			      ".visible .entry kernel(.param .u64 out, .param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto output = emit_cuda( *lifted, { .readable = true } );
			EXPECT_TRUE( output ) << output.error().message;
			return output->substr( output->find( "{\n" ) );
		}

		constexpr std::string_view registers
		    = ".reg .pred %p<4>;\n.reg .b32 %r<4>;\n.reg .b64 %rd<2>;\n";

		std::string strided_loop(
		    std::string_view guard, std::string_view setup = "shl.b32 %r3, %r2, 2;" )
		{
			return readable( registers,
			    "ld.param.u64 %rd1, [out];\nmov.u32 %r2, %tid.x;\n"
			        + std::string( guard ) + "\n@%p1 bra DONE;\n" + std::string( setup )
			        + "\nmov.u32 %r1, %r2;\nLOOP:\nst.shared.u32 [%r3], %r1;\n"
			          "add.s32 %r3, %r3, 256;\nadd.s32 %r1, %r1, 64;\n"
			          "setp.lt.u32 %p2, %r1, 1024;\n@%p2 bra LOOP;\nDONE:\n"
			          "st.global.u32 [%rd1], %r2;\nret;\n" );
		}

		TEST( LoopRecovery, KeepsGuardAndAddressSetupForStridedThreadIndices )
		{
			const auto text = strided_loop( "setp.gt.u32 %p1, %r2, 1023;" );
			const auto loop = text.find(
			    "for (std::uint32_t r1 = threadIdx.x; r1 < 1024u; r1 += 64u)" );
			ASSERT_NE( loop, std::string::npos ) << text;
			const auto setup = text.find( "r3 = threadIdx.x <<" );
			EXPECT_LT( text.find( "if (threadIdx.x <=" ), setup ) << text;
			EXPECT_LT( setup, loop ) << text;
			EXPECT_TRUE( text.contains( "r3 = r3 + 256u;" ) ) << text;
		}

		TEST( LoopRecovery, RejectsMismatchedAndOverwrittenThreadIndices )
		{
			for ( const auto& text : { strided_loop( "setp.gt.u32 %p1, %r2, 1024;" ),
			          strided_loop( "setp.gt.s32 %p1, %r2, 1023;" ),
			          strided_loop( "setp.gt.u32 %p1, %r2, 1023;",
			              "ld.global.u32 %r2, [%rd1];\nshl.b32 %r3, %r2, 2;" ) } )
			{
				EXPECT_TRUE( text.contains( "do\n" ) ) << text;
				EXPECT_FALSE( text.contains( "for (" ) ) << text;
			}
		}

		TEST( LoopRecovery, UsesSavedStartAndRegisterStrideInTheHeader )
		{
			const auto text = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r3, [n];\n"
			    "ld.global.u32 %r2, [%rd1];\nsetp.lt.s32 %p1, %r3, %r2;\n"
			    "mov.u32 %r1, %r2;\n@%p1 bra DONE;\nLOOP:\n"
			    "st.global.u32 [%rd1+4], %r1;\nadd.s32 %r1, %r1, %r3;\n"
			    "setp.le.s32 %p2, %r1, %r3;\n@%p2 bra LOOP;\nDONE:\n"
			    "st.global.u32 [%rd1+8], %r1;\nret;\n" );
			EXPECT_TRUE(
			    text.contains( "for (r1 = r2; static_cast<std::int32_t>(r1) <= "
			                   "static_cast<std::int32_t>(kd_p1); r1 += kd_p1)" ) )
			    << text;
			EXPECT_FALSE( text.contains( "if (" ) ) << text;
			EXPECT_TRUE( text.contains( "std::uint32_t r2 = *" ) ) << text;
		}

		std::string constant_loop( std::string_view latch, std::string_view skip = "" )
		{
			return readable( registers,
			    "ld.param.u64 %rd1, [out];\nmov.u32 %r1, 0xffffffff;\nLOOP:\n"
			    "st.global.u32 [%rd1], %r1;\n"
			        + std::string( skip ) + "\nadd.u32 %r1, %r1, 1;\n"
			        + std::string( latch )
			        + "\n@%p1 bra LOOP;\n"
			          "st.global.u32 [%rd1+4], %r1;\nret;\n" );
		}

		TEST( LoopRecovery, ProvesTheFirstSignedTestBeforeWrapping )
		{
			const auto text = constant_loop( "setp.lt.s32 %p1, %r1, 1;" );
			EXPECT_TRUE( text.contains( "for (r1 = std::uint32_t{4294967295u}; " ) )
			    << text;
			EXPECT_TRUE( text.contains( "++r1)" ) ) << text;
			const auto other = constant_loop( "setp.lt.u32 %p1, %r1, 1;" );
			EXPECT_TRUE( other.contains( "do\n" ) ) << other;
		}

		TEST( LoopRecovery, DoesNotEvaluateALatchLoadBeforeTheFirstStore )
		{
			const auto text
			    = readable( ".reg .pred %p<2>;\n.reg .b32 %r<5>;\n.reg .b64 %rd<2>;\n",
			        "ld.param.u64 %rd1, [out];\nmov.u32 %r1, 0;\nLOOP:\n"
			        "st.global.u32 [%rd1], %r1;\nadd.u32 %r1, %r1, 1;\n"
			        "ld.global.u32 %r2, [%rd1+4];\nand.b32 %r3, %r2, 15;\n"
			        "add.u32 %r4, %r3, 1;\nsetp.lt.u32 %p1, %r1, %r4;\n"
			        "@%p1 bra LOOP;\nst.global.u32 [%rd1+8], %r1;\nret;\n" );
			EXPECT_TRUE( text.contains( "do\n" ) ) << text;
			const auto load = text.find( "*static_cast<const std::uint32_t*>" );
			ASSERT_NE( load, std::string::npos ) << text;
			EXPECT_LT( text.find( ") = r1;" ), load ) << text;
		}

		TEST( LoopRecovery, KeepsTheBackEdgeThatSkipsTheUpdateAndTest )
		{
			const auto text = constant_loop( "setp.lt.s32 %p1, %r1, 1;",
			    "setp.eq.u32 %p2, %r1, 0;\n@%p2 bra LOOP;" );
			EXPECT_TRUE( text.contains( "continue;" ) ) << text;
			EXPECT_FALSE( text.contains( "++r1)" ) ) << text;
		}

		TEST( LoopRecovery, PlacesTheCounterStoreAfterTheLoop )
		{
			const auto text = readable( registers,
			    "ld.param.u32 %r2, [n];\nmov.u32 %r1, 0;\nHEAD:\n"
			    "setp.ge.u32 %p1, %r1, %r2;\n@%p1 bra DONE;\n"
			    "add.u32 %r1, %r1, 1;\nbra HEAD;\nDONE:\n"
			    "ld.param.u64 %rd1, [out];\nst.global.u32 [%rd1], %r1;\nret;\n" );
			EXPECT_TRUE( text.contains( "for (r1 = std::uint32_t{0u}; r1 < kd_p1; " ) )
			    << text;
			EXPECT_FALSE( text.contains( "for (;;)" ) ) << text;
			const auto close = text.find( "\n    }\n" );
			const auto store = text.find( ") = r1;" );
			ASSERT_NE( store, std::string::npos ) << text;
			EXPECT_LT( close, store ) << text;
		}

		TEST( LoopRecovery, KeepsTheStepInTheBodyWhenContinueSkipsIt )
		{
			const auto text = readable( registers,
			    "ld.param.u32 %r2, [n];\nmov.u32 %r1, 0;\nHEAD:\n"
			    "setp.ge.u32 %p1, %r1, %r2;\n@%p1 bra DONE;\n"
			    "setp.eq.u32 %p2, %r1, 3;\n@%p2 bra HEAD;\n"
			    "add.u32 %r1, %r1, 1;\nbra HEAD;\nDONE:\n"
			    "ld.param.u64 %rd1, [out];\nst.global.u32 [%rd1], %r1;\nret;\n" );
			EXPECT_TRUE( text.contains( "while (r1 < kd_p1)" ) ) << text;
			EXPECT_TRUE( text.contains( "continue;" ) ) << text;
			EXPECT_FALSE( text.contains( "for (" ) ) << text;
		}

		TEST( LoopRecovery, DoesNotRouteAnotherBreakThroughTheReturnTail )
		{
			const auto text = readable( registers,
			    "ld.param.u32 %r2, [n];\nld.param.u64 %rd1, [out];\n"
			    "setp.eq.u32 %p3, %r2, 0;\n@%p3 bra OTHER;\n"
			    "mov.u32 %r1, 0;\nHEAD:\nsetp.ge.u32 %p1, %r1, %r2;\n@%p1 bra DONE;\n"
			    "setp.eq.u32 %p2, %r1, 3;\n@%p2 bra OTHER;\n"
			    "add.u32 %r1, %r1, 1;\nbra HEAD;\nDONE:\n"
			    "st.global.u32 [%rd1], %r1;\nret;\nOTHER:\nst.global.u32 [%rd1], "
			    "7;\nret;\n" );
			EXPECT_TRUE( text.contains( "for (;;)" ) ) << text;
			EXPECT_TRUE( text.contains( "break;" ) ) << text;
		}

		TEST( LoopRecovery, RecognizesAnIncrementFoldedIntoACopy )
		{
			const auto text = readable( registers,
			    "ld.param.u32 %r2, [n];\nmov.u32 %r1, 0;\nHEAD:\n"
			    "setp.ge.u32 %p1, %r1, %r2;\n@%p1 bra DONE;\n"
			    "add.u32 %r3, %r1, 1;\nmov.u32 %r1, %r3;\nbra HEAD;\nDONE:\n"
			    "ld.param.u64 %rd1, [out];\nst.global.u32 [%rd1], %r1;\nret;\n" );
			EXPECT_TRUE(
			    text.contains( "for (r1 = std::uint32_t{0u}; r1 < kd_p1; ++r1)" ) )
			    << text;
			EXPECT_FALSE( text.contains( "while (" ) ) << text;
		}

		std::string rotated( std::string_view guard,
		    std::string_view init = "mov.u32 %r1, 0;",
		    std::string_view tail = "st.global.u32 [%rd1+4], %r2;",
		    std::string_view latch = "setp.lt.s32 %p2, %r1, %r2;" )
		{
			return readable( registers,
			    "ld.param.u32 %r2, [n];\nld.param.u64 %rd1, [out];\n"
			        + std::string( guard ) + "\n@%p1 bra DONE;\n" + std::string( init )
			        + "\nLOOP:\nst.global.u32 [%rd1], %r1;\nadd.u32 %r1, %r1, 1;\n"
			        + std::string( latch ) + "\n@%p2 bra LOOP;\nDONE:\n"
			        + std::string( tail ) + "\nret;\n" );
		}

		constexpr std::string_view signed_guard = "setp.lt.s32 %p1, %r2, 1;";

		TEST( LoopRecovery, FoldsEquivalentSignedGuardAroundInitialization )
		{
			const auto text = rotated( signed_guard );
			EXPECT_TRUE( text.contains(
			    "for (std::uint32_t r1 = std::uint32_t{0u}; "
			    "static_cast<std::int32_t>(r1) < static_cast<std::int32_t>(kd_p1); " ) )
			    << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
			EXPECT_FALSE( text.contains( "if (" ) ) << text;
		}

		TEST( LoopRecovery, AcceptsAnUnconditionalInitWithALiveCounter )
		{
			const auto text = rotated( "mov.u32 %r1, 0;\nsetp.ge.u32 %p1, 0, %r2;", "",
			    "st.global.u32 [%rd1+4], %r1;", "setp.gt.u32 %p2, %r2, %r1;" );
			EXPECT_TRUE( text.contains( "for (r1 = std::uint32_t{0u}; kd_p1 > r1; " ) )
			    << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
		}

		void expect_guarded_do( const std::string& text )
		{
			EXPECT_TRUE( text.contains( "if (" ) ) << text;
			EXPECT_TRUE( text.contains( "do\n" ) ) << text;
			EXPECT_FALSE( text.contains( "for (" ) ) << text;
		}

		TEST( LoopRecovery, AcceptsSignedGuardWithAComputedBound )
		{
			const auto text = rotated(
			    "and.b32 %r3, %r2, 31;\nsetp.lt.s32 %p1, %r3, 1;", "mov.u32 %r1, 0;",
			    "st.global.u32 [%rd1+4], %r2;", "setp.lt.s32 %p2, %r1, %r3;" );
			EXPECT_TRUE( text.contains( "for (std::uint32_t r1 = " ) ) << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
		}

		TEST( LoopRecovery, MatchesUnsignedNonzeroGuardOnlyForAZeroStart )
		{
			constexpr auto guard = "and.b32 %r3, %r2, 31;\nsetp.eq.u32 %p1, %r3, 0;";
			constexpr auto tail = "st.global.u32 [%rd1+4], %r2;";
			constexpr auto latch = "setp.lt.u32 %p2, %r1, %r3;";
			const auto text = rotated( guard, "mov.u32 %r1, 0;", tail, latch );
			EXPECT_TRUE( text.contains(
			    "for (std::uint32_t r1 = std::uint32_t{0u}; r1 < r3; " ) )
			    << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
			expect_guarded_do( rotated( guard, "mov.u32 %r1, 1;", tail, latch ) );
		}

		TEST( LoopRecovery, RejectsTheCounterAsItsOwnBound )
		{
			expect_guarded_do( rotated( "mov.u32 %r1, 0;\nsetp.eq.u32 %p1, %r1, 0;", "",
			    "st.global.u32 [%rd1+4], %r2;", "setp.lt.u32 %p2, %r1, %r1;" ) );
		}

		TEST( LoopRecovery, KeepsNonEquivalentGuards )
		{
			expect_guarded_do( rotated( "setp.lt.s32 %p1, %r2, 2;" ) );
			expect_guarded_do( rotated( "setp.lt.u32 %p1, %r2, 1;" ) );
		}

		TEST( LoopRecovery, KeepsAGuardedInitWhenTheCounterEscapes )
		{
			expect_guarded_do( rotated(
			    signed_guard, "mov.u32 %r1, 0;", "st.global.u32 [%rd1+4], %r1;" ) );
			expect_guarded_do( rotated( signed_guard, "mov.u32 %r1, 0;",
			    "add.u32 %r3, %r1, 7;\nst.global.u32 [%rd1+4], %r3;" ) );
		}

		TEST( LoopRecovery, RejectsThresholdWrapAtSignedExtrema )
		{
			expect_guarded_do( rotated( "setp.le.s32 %p1, %r2, 0x7fffffff;",
			    "mov.u32 %r1, 0x80000000;", "st.global.u32 [%rd1+4], %r2;",
			    "setp.le.s32 %p2, %r1, %r2;" ) );
			expect_guarded_do( rotated( "setp.ge.s32 %p1, %r2, 0x80000000;",
			    "mov.u32 %r1, 0x7fffffff;", "st.global.u32 [%rd1+4], %r2;",
			    "setp.ge.s32 %p2, %r1, %r2;" ) );
		}

		std::string duplicate_init( std::string_view initial )
		{
			return readable( registers,
			    "ld.param.u32 %r2, [n];\nld.param.u64 %rd1, [out];\n"
			    "and.b32 %r3, %r2, 31;\nsetp.eq.u32 %p1, %r3, 0;\n"
			        + std::string( initial )
			        + "\n@%p1 bra DONE;\nmov.u32 %r1, 0;\nLOOP:\n"
			          "setp.eq.u32 %p2, %r1, 7;\n@%p2 bra DONE;\n"
			          "st.global.u32 [%rd1], %r1;\nadd.u32 %r1, %r1, 1;\n"
			          "setp.lt.u32 %p3, %r1, %r3;\n@%p3 bra LOOP;\nDONE:\n"
			          "st.global.u32 [%rd1+4], %r1;\nret;\n" );
		}

		TEST( LoopRecovery, MergesMatchingInitializersWithABreakAndALiveCounter )
		{
			const auto text = duplicate_init( "mov.u32 %r1, 0;" );
			EXPECT_TRUE( text.contains(
			    "std::uint32_t r1{};\n    for (r1 = std::uint32_t{0u}; r1 < r3; " ) )
			    << text;
			EXPECT_TRUE( text.contains( "break;" ) ) << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
			EXPECT_FALSE( text.contains( "if (r3" ) ) << text;
			expect_guarded_do( duplicate_init( "mov.u32 %r1, 9;" ) );
		}

		constexpr auto masked = "ld.param.u32 %r2, [n];\nand.b32 %r4, %r2, 31;";
		constexpr auto scaled = "mad.lo.u32 %r3, %r4, 3, 2;";

		std::string scaled_loop( std::string_view setup = masked,
		    std::string_view pre = scaled, std::string_view result = "%r4" )
		{
			return readable( ".reg .pred %p<3>;\n.reg .b32 %r<8>;\n.reg .b64 %rd<2>;\n",
			    "ld.param.u64 %rd1, [out];\n" + std::string( setup )
			        + "\nsetp.eq.u32 %p1, %r4, 0;\n@%p1 bra DONE;\n"
			        + std::string( pre )
			        + "\nmov.u32 %r1, 2;\nLOOP:\nst.global.u32 [%rd1], %r1;\n"
			          "add.u32 %r1, %r1, 3;\nsetp.lt.u32 %p2, %r1, %r3;\n"
			          "@%p2 bra LOOP;\nDONE:\nst.global.u32 [%rd1+4], "
			        + std::string( result ) + ";\nret;\n" );
		}

		TEST( LoopRecovery, HoistsMaskedScaledBoundAfterProvingBothEntryPaths )
		{
			const auto text = scaled_loop();
			EXPECT_TRUE( text.contains(
			    "for (std::uint32_t r1 = std::uint32_t{2u}; r1 < r3; " ) )
			    << text;
			EXPECT_FALSE( text.contains( "if (" ) ) << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
		}

		TEST( LoopRecovery, KeepsScaledBoundWhenMultiplicationOrAdditionCanWrap )
		{
			expect_guarded_do( scaled_loop( "ld.param.u32 %r4, [n];" ) );
			expect_guarded_do(
			    scaled_loop( masked, "mad.lo.u32 %r3, %r4, 138547332, 4;" ) );
		}

		TEST( LoopRecovery, DoesNotAssumeTheGuardConstrainsAMultiplyWrittenVariable )
		{
			expect_guarded_do( scaled_loop(
			    "ld.param.u32 %r2, [n];\nmov.u32 %r4, 0;\nand.b32 %r4, %r2, 31;" ) );
		}

		TEST( LoopRecovery, DoesNotSpeculateALoadInTheBound )
		{
			const auto text = scaled_loop( masked,
			    "ld.global.u32 %r5, [%rd1+8];\nand.b32 %r6, %r5, 31;\n"
			    "add.u32 %r7, %r6, 1;\nmad.lo.u32 %r3, %r4, %r7, 2;" );
			const auto load = text.find( "*static_cast<const std::uint32_t*>" );
			ASSERT_NE( load, std::string::npos ) << text;
			EXPECT_LT( text.find( "if (" ), load ) << text;
		}

		TEST( LoopRecovery, KeepsTheGuardWhenTheCounterOrBoundEscapes )
		{
			for ( const auto result : { "%r1", "%r3" } )
			{
				const auto text = scaled_loop( masked, scaled, result );
				EXPECT_TRUE( text.contains( "if (" ) ) << text;
				EXPECT_TRUE( text.contains( "for (" ) ) << text;
				EXPECT_FALSE( text.contains( "do\n" ) ) << text;
			}
		}

		TEST( LoopRecovery, RejoinsDuplicatedBareReturns )
		{
			const auto text = rotated( signed_guard, "mov.u32 %r1, 0;", "" );
			EXPECT_TRUE( text.contains( "for (std::uint32_t r1 = " ) ) << text;
			EXPECT_FALSE( text.contains( "for (;;)" ) ) << text;
			EXPECT_FALSE( text.contains( "if (" ) ) << text;
		}

		TEST( LoopRecovery, RejoinsBareReturnsWhenTheGuardFollowsTheInit )
		{
			const auto text = readable( registers,
			    "ld.param.u32 %r2, [n];\nld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, 0;\nsetp.lt.s32 %p1, %r2, 1;\n@%p1 bra DONE;\n"
			    "LOOP:\nst.global.u32 [%rd1], %r1;\nadd.u32 %r1, %r1, 1;\n"
			    "setp.lt.s32 %p2, %r1, %r2;\n@%p2 bra LOOP;\nDONE:\nret;\n" );
			EXPECT_TRUE( text.contains(
			    "static_cast<std::int32_t>(r1) < static_cast<std::int32_t>(kd_p1); "
			    "++r1)" ) )
			    << text;
			EXPECT_FALSE( text.contains( "if (" ) ) << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
		}

		TEST( LoopRecovery, KeepsBareReturnsWithAnOffByOneGuard )
		{
			const auto text
			    = rotated( "setp.lt.s32 %p1, %r2, 2;", "mov.u32 %r1, 0;", "" );
			expect_guarded_do( text );
			EXPECT_LT( text.find( "return;" ), text.find( "do\n" ) ) << text;
		}

		TEST( LoopRecovery, ExtractsTheSplitLatchAndItsReturnTail )
		{
			const auto text = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r2, [n];\n"
			    "mov.u32 %r1, 0;\nHEAD:\nadd.u32 %r1, %r1, 1;\n"
			    "setp.lt.u32 %p1, %r1, %r2;\n@%p1 bra HEAD;\n"
			    "st.global.u32 [%rd1], %r1;\nret;\n" );
			const auto latch = text.find( "} while (r1 < kd_p1);" );
			const auto store = text.find( ") = r1;" );
			ASSERT_NE( store, std::string::npos ) << text;
			EXPECT_LT( latch, store ) << text;
			EXPECT_FALSE( text.contains( "continue;" ) ) << text;
		}

		TEST( LoopRecovery, InvertsTheExitTestAtAFallthroughLatch )
		{
			const auto text = readable( registers,
			    "ld.param.u32 %r2, [n];\nmov.u32 %r1, 0;\nHEAD:\n"
			    "add.u32 %r1, %r1, 1;\nsetp.ge.u32 %p1, %r1, %r2;\n"
			    "@%p1 bra DONE;\nbra HEAD;\nDONE:\nret;\n" );
			EXPECT_TRUE( text.contains( "} while (r1 < kd_p1);" ) ) << text;
			EXPECT_FALSE( text.contains( "if (" ) ) << text;
		}

		TEST( LoopRecovery, KeepsTheSoleBreakTailInsideItsEntryGuard )
		{
			const auto text = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r2, [n];\n"
			    "setp.eq.u32 %p3, %r2, 0;\n@%p3 bra DONE;\n"
			    "mov.u32 %r1, 0;\nHEAD:\nadd.u32 %r1, %r1, 1;\n"
			    "setp.lt.u32 %p1, %r1, %r2;\n@%p1 bra HEAD;\n"
			    "st.global.u32 [%rd1], %r1;\nDONE:\nst.global.u32 [%rd1+4], "
			    "7;\nret;\n" );
			expect_guarded_do( text );
			const auto store = text.find( ") = r1;" );
			ASSERT_NE( store, std::string::npos ) << text;
			EXPECT_LT( text.find( "} while (r1 < kd_p1);" ), store ) << text;
			EXPECT_LT( store, text.find( "\n    }\n" ) ) << text;
			EXPECT_FALSE( text.contains( "break;" ) ) << text;
		}

		TEST( LoopRecovery, DoesNotEvaluateTheLatchOnAnotherContinue )
		{
			const auto text = readable( registers,
			    "ld.param.u32 %r2, [n];\nmov.u32 %r1, 0;\nHEAD:\n"
			    "add.u32 %r1, %r1, 1;\nsetp.eq.u32 %p2, %r1, 3;\n@%p2 bra HEAD;\n"
			    "setp.lt.u32 %p1, %r1, %r2;\n@%p1 bra HEAD;\nret;\n" );
			EXPECT_TRUE( text.contains( "for (;;)" ) ) << text;
			EXPECT_TRUE( text.contains( "if (r1 < kd_p1) continue;" ) ) << text;
		}

		// gvdbInsertTriangles: both comparisons use the rounded float counter,
		// not the integer induction variable.
		std::string float_loop( std::string_view entry = "setp.gtu.f32 %p2, %f4, %f2;",
		    std::string_view latch = "setp.le.f32 %p3, %f5, %f2;",
		    std::string_view setup = "cvta.to.global.u64 %rd1, %rd2;",
		    std::string_view skip = "", std::string_view before = "" )
		{
			return readable( ".reg .pred %p<5>;\n.reg .b32 %r<8>;\n"
			                 ".reg .b64 %rd<6>;\n.reg .f32 %f<6>;\n",
			    "ld.param.u64 %rd2, [out];\nld.param.u32 %r5, [n];\n"
			    "cvt.rn.f32.s32 %f2, %r5;\n"
			        + std::string( before )
			        + "\nsetp.lt.f32 %p1, %f2, 0f00000000;\n"
			          "selp.f32 %f3, 0f00000000, %f2, %p1;\n"
			          "cvt.rzi.s32.f32 %r1, %f3;\n"
			          "cvt.rn.f32.s32 %f4, %r1;\n"
			        + std::string( entry ) + "\n" + std::string( setup )
			        + "\n"
			          "@%p2 bra DONE;\nLOOP:\nmul.wide.s32 %rd3, %r1, 4;\n"
			          "add.s64 %rd4, %rd1, %rd3;\n"
			          "atom.global.add.u32 %r6, [%rd4], 1;\n"
			        + std::string( skip )
			        + "\nadd.s32 %r1, %r1, 1;\ncvt.rn.f32.s32 %f5, %r1;\n"
			        + std::string( latch ) + "\n@%p3 bra LOOP;\nDONE:\nret;\n" );
		}

		std::string kernel_body( const std::string& text )
		{
			const auto at = text.find( "__global__ void kernel" );
			return at == std::string::npos ? text : text.substr( at );
		}

		void expect_float_guard_kept( const std::string& text )
		{
			const auto body = kernel_body( text );
			EXPECT_TRUE( body.contains( "if (" ) ) << body;
			EXPECT_TRUE( body.contains( "do\n" ) ) << body;
			EXPECT_FALSE( body.contains( "for (" ) ) << body;
		}

		TEST( LoopRecovery, RecoversTheConvertedFloatCounterLoop )
		{
			const auto text = kernel_body( float_loop() );
			EXPECT_TRUE( text.contains( "for (std::uint32_t r1 = "
			                            "static_cast<std::uint32_t>("
			                            "__float2int_rz(" ) )
			    << text;
			EXPECT_TRUE(
			    text.contains( "__int2float_rn(kd_cvt_s32(r1)) <= f2; ++r1)" ) )
			    << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
			EXPECT_FALSE( text.contains( "if (" ) ) << text;
			const auto setup = text.find( "std::uint64_t rd1 = " );
			ASSERT_NE( setup, std::string::npos ) << text;
			EXPECT_LT( setup, text.find( "for (" ) ) << text;
		}

		TEST( LoopRecovery, RecoversTheConvertedFloatLoopWithoutSetup )
		{
			const auto text = kernel_body(
			    float_loop( "setp.gtu.f32 %p2, %f4, %f2;", "setp.le.f32 %p3, %f5, %f2;",
			        "", "", "cvta.to.global.u64 %rd1, %rd2;" ) );
			EXPECT_TRUE( text.contains( "for (std::uint32_t r1 = " ) ) << text;
			EXPECT_TRUE(
			    text.contains( "__int2float_rn(kd_cvt_s32(r1)) <= f2; ++r1)" ) )
			    << text;
			EXPECT_FALSE( text.contains( "do\n" ) ) << text;
		}

		TEST( LoopRecovery, KeepsTheGuardWhenTheFloatEntryTestDiffers )
		{
			for ( const auto& text : { float_loop( "setp.gt.f32 %p2, %f4, %f2;" ),
			          float_loop( "setp.ge.f32 %p2, %f4, %f2;" ),
			          float_loop( "setp.gtu.f32 %p2, %f4, %f3;" ),
			          float_loop( "setp.gt.u32 %p2, %r1, %r5;" ),
			          float_loop( "setp.gtu.f32 %p2, %f2, %f4;" ),
			          float_loop(
			              "setp.gtu.f32 %p2, %f4, %f2;", "setp.lt.f32 %p3, %f5, %f2;" ),
			          float_loop( "setp.gtu.f32 %p2, %f4, %f2;",
			              "setp.le.f32 %p3, %f5, %f3;" ) } )
			{
				expect_float_guard_kept( text );
			}
		}

		TEST( LoopRecovery, KeepsTheGuardWhenTheFloatSetupCannotMove )
		{
			// The setup reads the counter.
			expect_float_guard_kept( float_loop( "setp.gtu.f32 %p2, %f4, %f2;",
			    "setp.le.f32 %p3, %f5, %f2;", "add.s32 %r7, %r1, 3;" ) );
			// The setup overwrites the bound the initializer reads.
			expect_float_guard_kept( float_loop( "setp.gtu.f32 %p2, %f4, %f2;",
			    "setp.le.f32 %p3, %f5, %f2;", "cvt.rn.f32.s32 %f2, %r5;" ) );
		}

		TEST( LoopRecovery, DoesNotCountAConvertedFloatLoopThatSkipsItsStep )
		{
			const auto text = kernel_body( float_loop( "setp.gtu.f32 %p2, %f4, %f2;",
			    "setp.le.f32 %p3, %f5, %f2;", "cvta.to.global.u64 %rd1, %rd2;",
			    "setp.eq.u32 %p4, %r6, 0;\n@%p4 bra LOOP;" ) );
			EXPECT_TRUE( text.contains( "for (;;)" ) ) << text;
			EXPECT_FALSE( text.contains( "for (std::uint32_t r1 = " ) ) << text;
		}

		TEST( LoopRecovery, DoesNotRouteAnotherBreakThroughTheLatchTail )
		{
			const auto text = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r2, [n];\n"
			    "setp.eq.u32 %p3, %r2, 0;\n@%p3 bra OTHER;\n"
			    "mov.u32 %r1, 0;\nHEAD:\nadd.u32 %r1, %r1, 1;\n"
			    "setp.eq.u32 %p2, %r1, 3;\n@%p2 bra OTHER;\n"
			    "setp.lt.u32 %p1, %r1, %r2;\n@%p1 bra HEAD;\n"
			    "st.global.u32 [%rd1], %r1;\nret;\n"
			    "OTHER:\nst.global.u32 [%rd1], 7;\nret;\n" );
			EXPECT_TRUE( text.contains( "for (;;)" ) ) << text;
			EXPECT_TRUE( text.contains( "break;" ) ) << text;
			EXPECT_TRUE( text.contains( "if (r1 < kd_p1) continue;" ) ) << text;
		}
	}
}
