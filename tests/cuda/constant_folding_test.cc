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
			if ( !parsed )
			{
				ADD_FAILURE() << parsed.error().message;
				return {};
			}
			const auto lifted = ptx::lift( *parsed );
			if ( !lifted )
			{
				ADD_FAILURE() << lifted.error().message;
				return {};
			}
			const auto output = emit_cuda( *lifted, { .readable = true } );
			if ( !output )
			{
				ADD_FAILURE() << output.error().message;
				return {};
			}
			return output->substr( output->find( "{\n" ) );
		}

		constexpr std::string_view registers
		    = ".reg .pred %p<3>; .reg .b32 %r<8>; .reg .b64 %rd<3>;\n";

		TEST( ConstantFolding, WrapsAtEveryIntermediateWidth )
		{
			const auto output = readable( ".reg .b8 %b; .reg .b16 %h; .reg .b32 %r<4>; "
			                              ".reg .b64 %rd<3>;\n",
			    "ld.param.u64 %rd1, [out];\n"
			    "add.u32 %r1, 250, 9; cvt.u8.u32 %b, %r1; cvt.u32.u8 %r2, %b;\n"
			    "add.u32 %r2, %r2, 1; st.u32 [%rd1], %r2;\n"
			    "add.u16 %h, 65535, 5; shr.u16 %h, %h, 1; st.u16 [%rd1+4], %h;\n"
			    "add.u32 %r3, 3, 4; sub.u32 %r3, %r3, 9; st.u32 [%rd1+8], %r3;\n"
			    "sub.u64 %rd2, 0, 1; mul.lo.u64 %rd2, %rd2, 2; st.u64 [%rd1+16], "
			    "%rd2;\n"
			    "ret;\n" );
			EXPECT_TRUE( output.contains( ", std::uint32_t{4u});" ) ) << output;
			EXPECT_TRUE( output.contains( ", std::uint16_t{2u});" ) ) << output;
			EXPECT_TRUE( output.contains( ", std::uint32_t{4294967294u});" ) )
			    << output;
			EXPECT_TRUE(
			    output.contains( ", std::uint64_t{18446744073709551614ull});" ) )
			    << output;
		}

		TEST( ConstantFolding, SignExtendsFromTheTruncatedWidth )
		{
			const auto output = readable( ".reg .b8 %b; .reg .b16 %h; .reg .b32 %r; "
			                              ".reg .b64 %rd<3>;\n",
			    "ld.param.u64 %rd1, [out];\n"
			    "cvt.s8.s32 %b, 384; cvt.s16.s8 %h, %b; st.u16 [%rd1], %h;\n"
			    "cvt.s8.s32 %b, 383; cvt.s32.s8 %r, %b; st.u32 [%rd1+4], %r;\n"
			    "mul.wide.s16 %r, -32768, 2; st.u32 [%rd1+8], %r;\n"
			    "cvt.s64.s32 %rd2, -2147483648; st.u64 [%rd1+16], %rd2; ret;\n" );
			EXPECT_TRUE( output.contains( ", std::uint16_t{65408u});" ) ) << output;
			EXPECT_TRUE( output.contains( ", std::uint32_t{127u});" ) ) << output;
			EXPECT_TRUE( output.contains( ", std::uint32_t{4294901760u});" ) )
			    << output;
			EXPECT_TRUE(
			    output.contains( ", std::uint64_t{18446744071562067968ull});" ) )
			    << output;
		}

		TEST( ConstantFolding, WidensSignedMultipliersBeforeUnsignedArithmetic )
		{
			const auto output = readable( registers,
			    "ld.param.u64 %rd1, [out]; ld.param.u32 %r1, [n];\n"
			    "mul.wide.s32 %rd2, %r1, 12; st.u64 [%rd1], %rd2;\n"
			    "mul.wide.s32 %rd2, %r1, -2; st.u64 [%rd1+8], %rd2;\n"
			    "sub.u32 %r2, 5, 8; mul.wide.s32 %rd2, %r1, %r2;\n"
			    "st.u64 [%rd1+16], %rd2;\n"
			    "mul.wide.s32 %rd2, %r1, %r1; st.u64 [%rd1+24], %rd2; ret;\n" );
			const std::string product
			    = "static_cast<std::uint64_t>(static_cast<std::int32_t>(kd_p1)) * ";
			EXPECT_TRUE( output.contains( product + "12u" ) ) << output;
			EXPECT_TRUE(
			    output.contains( product + "std::uint64_t{18446744073709551614ull}" ) )
			    << output;
			EXPECT_TRUE(
			    output.contains( product + "std::uint64_t{18446744073709551613ull}" ) )
			    << output;
			EXPECT_TRUE( output.contains( product
			    + "static_cast<std::uint64_t>(static_cast<std::int32_t>(kd_p1))" ) )
			    << output;
		}

		TEST( ConstantFolding, CombinesBitwiseOperationsAndLogicalShifts )
		{
			const auto output = readable( registers,
			    "not.b32 %r1, 0; shl.b32 %r2, %r1, 30; shr.u32 %r3, %r2, 28;\n"
			    "and.b32 %r4, %r3, 10; or.b32 %r5, %r4, 3; xor.b32 %r6, %r5, 6;\n"
			    "ld.param.u64 %rd1, [out]; st.u32 [%rd1], %r6; ret;\n" );
			EXPECT_TRUE( output.contains( " = std::uint32_t{13u};" ) ) << output;
		}

		TEST( ConstantFolding, KeepsNonliteralLeavesEvenWithAComputedZeroMask )
		{
			const auto output = readable( registers,
			    "ld.param.u64 %rd1, [out]; ld.u32 %r1, [%rd1]; ld.param.u32 %r2, [n];\n"
			    "add.u32 %r3, %r1, %r2; add.u32 %r4, 3, 4; sub.u32 %r5, %r4, 7;\n"
			    "and.b32 %r6, %r3, %r5; st.u32 [%rd1+4], %r6; ret;\n" );
			EXPECT_TRUE( output.contains( "*reinterpret_cast<const std::uint32_t*>" ) )
			    << output;
			EXPECT_TRUE( output.contains( " + kd_p1" ) ) << output;
			EXPECT_TRUE( output.contains( " & 0u" ) ) << output;
		}

		TEST( ConstantFolding, LeavesWidthSizedAndArithmeticShiftsToTheRenderer )
		{
			const auto output = readable( registers,
			    "ld.param.u64 %rd1, [out]; mov.u32 %r1, 32; shl.b32 %r2, 1, %r1;\n"
			    "st.u32 [%rd1], %r2; shr.s32 %r3, -4, 1; st.u32 [%rd1+4], %r3; "
			    "ret;\n" );
			EXPECT_TRUE( output.contains( "std::uint32_t{32u} < 32u ? " ) ) << output;
			EXPECT_TRUE( output.contains( "kd_sar32(std::uint32_t{4294967292u}, 1u)" ) )
			    << output;
		}

		TEST( ConstantFolding, PropagatesSharedShuffleConstantsInsideABranch )
		{
			const auto output = readable( registers,
			    "ld.param.u32 %r1, [n]; setp.eq.u32 %p1, %r1, 0; @%p1 bra DONE;\n"
			    "mov.b32 %r2, 1; mov.b32 %r3, 0x1800; mov.b32 %r4, -1;\n"
			    "shfl.sync.up.b32 %r5|%p2, %r1, %r2, %r3, %r4;\n"
			    "shfl.sync.up.b32 %r6, %r5, %r2, %r3, %r4; DONE: ret;\n" );
			EXPECT_TRUE( output.contains(
			    "kd_shfl_up(std::uint32_t{4294967295u}, kd_p1, "
			    "std::uint32_t{1u}, std::uint32_t{6144u}, kd_laneid(), &p2)" ) )
			    << output;
			EXPECT_TRUE(
			    output.contains( "__shfl_up_sync(std::uint32_t{4294967295u}, r5, "
			                     "std::uint32_t{1u}, 8)" ) )
			    << output;
		}

		TEST( ConstantFolding, KeepsReassignedAndBypassedShuffleOperands )
		{
			const auto output = readable( registers,
			    "ld.param.u32 %r1, [n]; setp.eq.u32 %p1, %r1, 0;\n"
			    "mov.u32 %r2, 1; @%p1 mov.u32 %r2, 2; @%p1 bra USE;\n"
			    "mov.u32 %r3, 0; USE: shfl.sync.up.b32 %r4, %r1, %r2, %r3, -1; "
			    "ret;\n" );
			EXPECT_TRUE(
			    output.contains( "kd_shfl_up(std::uint32_t{4294967295u}, kd_p1, "
			                     "r2, r3, kd_laneid(), nullptr)" ) )
			    << output;
		}

		TEST( ConstantFolding, RendersPropagatedBarrierImmediatesAndMaskedLanes )
		{
			const auto output = readable( registers,
			    "ld.param.u32 %r1, [n]; setp.eq.u32 %p1, %r1, 0; mov.b32 %r2, 33;\n"
			    "mov.b32 %r3, 1; mov.b32 %r4, 64; bar.red.popc.u32 %r5, %r3, %r4, "
			    "%p1;\n"
			    "shfl.sync.idx.b32 %r6, %r5, %r2, 31, -1; ret;\n" );
			EXPECT_TRUE( output.contains(
			    "\"n\"(std::uint32_t{1u}), \"n\"(std::uint32_t{64u})" ) )
			    << output;
			EXPECT_TRUE(
			    output.contains( "__shfl_sync(std::uint32_t{4294967295u}, r5, 1)" ) )
			    << output;
		}

		constexpr std::string_view separate_load
		    = "std::uint32_t r1 = *static_cast<const std::uint32_t*>(";
		constexpr std::string_view separate_record_load
		    = "std::uint32_t r1 = kd_load_global<std::uint32_t>(";

		TEST( ConstantFolding, KeepsALoadOutOfShiftsThatCanSkipTheirOperand )
		{
			const auto dropped = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.global.u32 %r1, [%rd1];\n"
			    "shl.b32 %r2, %r1, 40;\nst.global.u32 [%rd1+4], %r2;\nret;\n" );
			EXPECT_TRUE( dropped.contains( separate_load ) ) << dropped;
			EXPECT_TRUE( dropped.contains( " = std::uint32_t{0u};" ) ) << dropped;

			const auto clamped = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r3, [n];\n"
			    "ld.global.u32 %r1, [%rd1];\nshr.u32 %r2, %r1, %r3;\n"
			    "st.global.u32 [%rd1+4], %r2;\nret;\n" );
			EXPECT_TRUE( clamped.contains( separate_load ) ) << clamped;
			EXPECT_TRUE( clamped.contains( "r1 >> kd_p1 : 0u" ) ) << clamped;

			const auto immediate = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.global.u32 %r1, [%rd1];\n"
			    "shl.b32 %r2, %r1, 3;\nst.global.u32 [%rd1+4], %r2;\nret;\n" );
			EXPECT_FALSE( immediate.contains( "r1 = " ) ) << immediate;
			EXPECT_TRUE( immediate.contains( " << 3u" ) ) << immediate;
		}

		TEST( ConstantFolding, KeepsLoadsOutOfTernaryArmsButFoldsPureValues )
		{
			const auto loads = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r3, [n];\n"
			    "ld.global.u32 %r1, [%rd1];\nld.global.u32 %r2, [%rd1+4];\n"
			    "setp.eq.u32 %p1, %r3, 0;\nselp.u32 %r4, %r1, %r2, %p1;\n"
			    "st.global.u32 [%rd1+8], %r4;\nret;\n" );
			EXPECT_TRUE( loads.contains( separate_load ) ) << loads;
			EXPECT_TRUE( loads.contains(
			    "std::uint32_t r2 = *static_cast<const std::uint32_t*>(" ) )
			    << loads;

			const auto nested = readable( registers,
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r3, [n];\n"
			    "ld.global.u32 %r1, [%rd1];\nadd.u32 %r5, %r1, 7;\n"
			    "setp.eq.u32 %p1, %r3, 0;\nselp.u32 %r4, %r5, %r3, %p1;\n"
			    "st.global.u32 [%rd1+8], %r4;\nret;\n" );
			EXPECT_TRUE( nested.contains( separate_record_load ) ) << nested;
			EXPECT_TRUE( nested.contains( "(r1 + 7u)" ) ) << nested;
		}
	}
}
