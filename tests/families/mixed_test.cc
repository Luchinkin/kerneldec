#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <expected>
#include <string>
#include <string_view>
#include <variant>

namespace kerneldec
{
	namespace
	{
		std::expected<ir::module, diagnostic> lift_mixed( std::string_view body,
		    std::string_view target, std::string_view version = "9.5" )
		{
			const auto text = ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %r<3>; .reg .b16 %h; .reg .f16 %a; .reg .f32 %f;\n"
			      ".reg .b64 %x, %y; .reg .f16x2 %v; .reg .pred %p;\n"
			    + std::string( body ) + "\n}\n";
			const auto parsed = ptx::parse_module( text );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			return ptx::lift( *parsed );
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST( MixedArithmetic, PreservesScalarSourcesGuardsAndAccumulatorAliases )
		{
			const auto lifted = lift_mixed( "@!%p fma.rm.sat.f32.f16 %f, %a, %h, %f;\n"
			                                "sub.f32.bf16 %r0, %h, 0f3F800000;",
			    "sm_100", "8.6" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& statements = lifted->kernels.front().statements;
			ASSERT_EQ( statements.size(), 2u );
			const auto* fma
			    = std::get_if<ir::mixed_arithmetic>( &statements.front().operation );
			ASSERT_NE( fma, nullptr );
			EXPECT_EQ( fma->opcode, "fma.rm.sat.f32.f16" );
			EXPECT_EQ( fma->source_count, 3u );
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "if (!kd_r9) asm(\"fma.rm.sat.f32.f16 %0, %1, %2, %3;\" : "
			    "\"=r\"(kd_r5) : \"h\"(kd_r4), \"h\"(kd_r3), \"r\"(kd_r5));" );
			expect_contains( *output,
			    "asm(\"sub.f32.bf16 %0, %1, %2;\" : \"=r\"(kd_r0) : "
			    "\"h\"(kd_r3), \"r\"(std::uint32_t{1065353216u}));" );
		}

		TEST( MixedArithmetic, PreservesBothWideFmaInputsAndNarrowingModifierOrder )
		{
			const auto lifted
			    = lift_mixed( "fma.rp.f32x2.f16x2.f32x2.f32x2 %x, %v, %y, %x;\n"
			                  "add.rz.ftz.f16x2.f32x2.f32x2 %v, %x, %y;\n"
			                  "mul.ftz.rz.f16x2.f32x2.f32x2 %r0, %y, %x;\n"
			                  "mul.bf16x2.bf16x2.f16x2 %r0, %r0, %v;",
			        "sm_107f", "9.4" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "asm(\"fma.rp.f32x2.f16x2.f32x2.f32x2 %0, %1, %2, %3;\" : "
			    "\"=l\"(kd_r6) : \"r\"(kd_r8), \"l\"(kd_r7), \"l\"(kd_r6));" );
			expect_contains( *output,
			    "asm(\"add.rz.ftz.f16x2.f32x2.f32x2 %0, %1, %2;\" : \"=r\"(kd_r8)" );
			expect_contains( *output,
			    "asm(\"mul.ftz.rz.f16x2.f32x2.f32x2 %0, %1, %2;\" : \"=r\"(kd_r0)" );
			expect_contains( *output, "asm(\"mul.bf16x2.bf16x2.f16x2 %0, %1, %2;\"" );
		}

		TEST( MixedArithmetic, DistinguishesPackedAndPaddedFourBitInputs )
		{
			const auto lifted = lift_mixed(
			    "fma.satfinite.e4m3x4.e2m1p4x4.e2m1x4 %r0, %r1, %h, %r0;\n"
			    "mul.rn.satfinite.e5m2x4.e2m1x4.ue8m0x4 %r2, %h, %r0;\n"
			    "sub.rn.e4m3x4.e2m3x4 %r1, %r1, %r2;",
			    "sm_100a", "9.4" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    "asm(\"fma.satfinite.e4m3x4.e2m1p4x4.e2m1x4 %0, %1, %2, %3;\" : "
			    "\"=r\"(kd_r0) : \"r\"(kd_r1), \"h\"(kd_r3), \"r\"(kd_r0));" );
			expect_contains( *output,
			    "asm(\"mul.rn.satfinite.e5m2x4.e2m1x4.ue8m0x4 %0, %1, %2;\" : "
			    "\"=r\"(kd_r2) : \"h\"(kd_r3), \"r\"(kd_r0));" );
			expect_contains( *output, "asm(\"sub.rn.e4m3x4.e2m3x4 %0, %1, %2;\"" );
		}

		TEST( MixedArithmetic, GatesByVersionAndTargetFamily )
		{
			constexpr std::string_view scalar = "add.rn.f32.f16 %f, %h, %f;";
			const auto old = lift_mixed( scalar, "sm_90", "8.5" );
			ASSERT_FALSE( old );
			expect_contains( old.error().message, "requires PTX 8.6 or newer" );
			EXPECT_FALSE( lift_mixed( scalar, "sm_90" ) );
			constexpr std::string_view pair = "sub.f32x2.bf16x2.f32x2 %x, %r0, %y;";
			EXPECT_TRUE( lift_mixed( pair, "sm_107a" ) );
			EXPECT_FALSE( lift_mixed( pair, "sm_107" ) );
			EXPECT_FALSE( lift_mixed( pair, "sm_103f" ) );
			EXPECT_FALSE( lift_mixed( pair, "sm_120a" ) );
			constexpr std::string_view packed = "add.e5m2x4.e3m2x4 %r0, %r1, %r2;";
			EXPECT_TRUE( lift_mixed( packed, "sm_103a", "9.4" ) );
			const auto early = lift_mixed( packed, "sm_100a", "9.3" );
			ASSERT_FALSE( early );
			expect_contains( early.error().message, "requires PTX 9.4 or newer" );
			EXPECT_FALSE( lift_mixed( packed, "sm_100f" ) );
			EXPECT_FALSE( lift_mixed( packed, "sm_107a" ) );
		}

		TEST( MixedArithmetic, RejectsUnsupportedRoundingSaturationAndFormatCombinations )
		{
			for ( const auto* body :
			    { "fma.f32.f16 %f, %a, %a, %f;", "add.ftz.f32.bf16 %f, %h, %f;",
			        "mul.rn.f32.f16 %f, %a, %f;", "add.rn.rz.f32.f16 %f, %a, %f;",
			        "sub.satfinite.f32.f16 %f, %a, %f;",
			        "fma.f32x2.f16x2.f32x2.f32x2 %x, %v, %y, %x;",
			        "add.rz.f16x2.f32x2.f32x2 %v, %x, %y;",
			        "sub.rz.ftz.bf16x2.f32x2.f32x2 %r0, %x, %y;",
			        "mul.rn.f16x2.f16x2.bf16x2 %v, %v, %r0;" } )
			{
				EXPECT_FALSE( lift_mixed( body, "sm_107f" ) ) << body;
			}
			for ( const auto* body : { "add.rz.e5m2x4.e4m3x4 %r0, %r1, %r2;",
			          "sub.sat.e4m3x4.e2m1x4 %r0, %h, %r2;",
			          "mul.e3m2x4.e5m2x4.e4m3x4 %r0, %r1, %r2;",
			          "fma.rn.e5m2x4.e4m3x4 %r0, %r1, %r2, %r0;" } )
			{
				EXPECT_FALSE( lift_mixed( body, "sm_100a" ) ) << body;
			}
		}

		TEST( MixedArithmetic, RequiresFormatSpecificRegisters )
		{
			for ( const auto* body : { "add.f32.bf16 %f, %a, %f;",
			          "add.f32.f16 %f, 0, %f;", "fma.rn.f32.f16 %f, %a, 0, %f;",
			          "sub.f32x2.f16x2.f32x2 %r0, %v, %x;",
			          "fma.rn.f32x2.f16x2.f32x2.f32x2 %x, %v, %r0, %y;",
			          "mul.rz.bf16x2.f32x2.f32x2 %r0, %x, 0;" } )
			{
				EXPECT_FALSE( lift_mixed( body, "sm_107f" ) ) << body;
			}
			for ( const auto* body : { "add.e4m3x4.e2m1x4 %r0, %r1, %r2;",
			          "sub.e5m2x4.e2m1p4x4 %r0, %h, %r1;",
			          "mul.e4m3x4.e2m1x4.e2m1x4 %r0, %h, %r2;",
			          "add.e4m3x4.e2m1x4 %f, %h, %r2;",
			          "fma.e5m2x4.e3m2x4.e2m1x4 %r0, %r1, %h, 0;" } )
			{
				EXPECT_FALSE( lift_mixed( body, "sm_100a" ) ) << body;
			}
		}
	}
}
