#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <cstddef>
#include <expected>
#include <string>
#include <string_view>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		// Register indices: %r0-%r15 0-15, %rd0-%rd7 16-23, %f0-%f3 24-27, %h 28.
		constexpr std::string_view declarations
		    = ".reg .b32 %r<16>; .reg .b64 %rd<8>; .reg .f32 %f<4>; .reg .b16 %h;\n"
		      ".shared .align 16 .b8 tile[512];\n";

		std::string module_text( std::string_view body, std::string_view target = "sm_90" )
		{
			return ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u64 ptr) {\n"
			    + std::string( declarations ) + std::string( body ) + "\n}";
		}

		std::size_t offset_of(
		    const std::string& text, std::string_view body, std::string_view offending )
		{
			return text.find( body ) + body.rfind( offending );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_FALSE( parsed );
			EXPECT_EQ( parsed.error().message, message );
			EXPECT_EQ( parsed.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( parsed.error().span.length, offending.size() );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view target = "sm_90" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, target );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message, message );
			EXPECT_EQ( lifted.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( lifted.error().span.length, offending.size() );
		}

		std::string emit_body( std::string_view body, std::string_view target = "sm_90" )
		{
			const auto parsed = parse_module( module_text( body, target ) );
			if ( !parsed )
			{
				ADD_FAILURE() << parsed.error().message << "\n" << body;
				return {};
			}
			const auto lifted = lift( *parsed );
			if ( !lifted )
			{
				ADD_FAILURE() << lifted.error().message << "\n" << body;
				return {};
			}
			const auto output = cuda::emit_cuda( *lifted );
			if ( !output )
			{
				ADD_FAILURE() << output.error().message << "\n" << body;
				return {};
			}
			return *output;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST( TensorDecode, RecordsQualifiersFragmentsAndOperands )
		{
			const std::string_view body = "mma.sp::ordered_metadata.sync.aligned."
			                              "m16n8k32.row.col.satfinite.s32.u8.s8.s32 "
			                              "{%r0, %r1, %r2, %r3}, {%r4, %r5}, {%r6, "
			                              "%r7}, {%r8, %r9, %r10, %r11}, %r12, 1;\n"
			                              "wmma.load.b.sync.aligned.col.m32n8k16."
			                              "shared::cta.bf16 {%r0, %r1}, [%r2], 16;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 2u );

			const auto& sparse
			    = std::get<matrix_instruction>( instructions[ 0 ].operation );
			EXPECT_EQ( sparse.qualifiers.operation, matrix_operation::mma );
			EXPECT_EQ( sparse.qualifiers.sparsity, matrix_sparsity::ordered_metadata );
			EXPECT_TRUE( sparse.qualifiers.satfinite );
			EXPECT_EQ( sparse.qualifiers.k, 32u );
			EXPECT_EQ( sparse.qualifiers.type_count, 4u );
			EXPECT_EQ( sparse.qualifiers.types[ 1 ], matrix_type::u8 );
			EXPECT_EQ( sparse.fragment_count, 4u );
			EXPECT_EQ( sparse.fragments[ 2 ].first, 6u );
			EXPECT_EQ( sparse.fragments[ 2 ].count, 2u );
			EXPECT_EQ( sparse.scalars.size(), 2u );

			const auto& load
			    = std::get<matrix_instruction>( instructions[ 1 ].operation );
			EXPECT_EQ( load.qualifiers.operation, matrix_operation::wmma_load );
			EXPECT_EQ( load.qualifiers.role, matrix_role::b );
			EXPECT_EQ( load.qualifiers.a_layout, matrix_layout::column );
			EXPECT_EQ( load.qualifiers.space, memory_space::shared );
			EXPECT_TRUE( load.qualifiers.cta_qualifier );
			EXPECT_TRUE( std::holds_alternative<register_id>( load.address.base ) );
			EXPECT_EQ( load.scalars.size(), 1u );
		}

		TEST( TensorDecode, RejectsMalformedSpellings )
		{
			expect_parse_error(
			    "mma.sync.m16n8k16.row.col.f32.f16.f16.f32 {%r0}, {%r1}, {%r2}, "
			    "{%r3};",
			    "mma.sync.m16n8k16.row.col.f32.f16.f16.f32",
			    "expected '.aligned' in 'mma.sync.m16n8k16.row.col.f32.f16.f16.f32'" );
			expect_parse_error( "ldmatrix.sync.aligned.m8n8.x1.x2.b16 {%r0}, [%rd0];",
			    ".x2", "unsupported modifier '.x2'" );
			expect_parse_error(
			    "wmma.mma.xor.sync.aligned.row.col.m8n8k128.s32.b1.b1.s32 "
			    "{%r0, %r1}, {%r2}, {%r3}, {%r4, %r5};",
			    "wmma.mma.xor.sync.aligned.row.col.m8n8k128.s32.b1.b1.s32",
			    "expected '.popc' in "
			    "'wmma.mma.xor.sync.aligned.row.col.m8n8k128.s32.b1.b1.s32'" );
			expect_parse_error(
			    "wmma.load.d.sync.aligned.row.m16n16k16.f32 {%r0}, [%rd0];", ".d",
			    "unsupported modifier '.d'" );
		}

		TEST( TensorLift, ChecksCombinationsFragmentsAndTargets )
		{
			expect_lift_error(
			    "mma.sync.aligned.m16n8k16.row.row.f32.f16.f16.f32 {%r0, %r1, "
			    "%r2, %r3}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%r10, %r11, %r12, "
			    "%r13};",
			    ".sync.aligned.m16n8k16.row.row.f32.f16.f16.f32",
			    "unsupported tensor-core instruction "
			    "'mma.sync.aligned.m16n8k16.row.row.f32.f16.f16.f32'" );
			expect_lift_error(
			    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%r0, %r1, %r2}, "
			    "{%r4, %r5}, {%r8}, {%r10, %r11, %r12, %r13};",
			    "{%r0, %r1, %r2}",
			    "'mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32' expects 4 "
			    "registers in "
			    "this fragment" );
			expect_lift_error(
			    "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%rd0, %rd1}, "
			    "{%r0}, {%rd3}, {%rd4, %rd5};",
			    "%r0", "expected a 64-bit floating-point or bit-size register" );
			expect_lift_error(
			    "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%f0, %f1, "
			    "%f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5, %r6, %r7}, {%f0, %f1, "
			    "%f2, %f3}, %r8, 2;",
			    "2",
			    "'mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32' requires a "
			    "sparsity "
			    "selector in the range 0..1" );
			expect_lift_error(
			    "mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 {%rd0, %rd1, "
			    "%rd2, %rd3}, {%rd0, %rd1, %rd2, %rd3, %rd4, %rd5, %rd6, %rd7}, "
			    "{%rd0, %rd1, %rd2, %rd3}, {%rd4, %rd5, %rd6, %rd7};",
			    "mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64",
			    "'mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64' requires sm_90 or "
			    "newer",
			    "sm_89" );
			expect_lift_error(
			    "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e3m2.f32 "
			    "{%r0, %r1, %r2, %r3}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%r10, "
			    "%r11, %r12, %r13};",
			    "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e3m2.f32",
			    "'mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e3m2.f32' "
			    "requires "
			    "target sm_120f",
			    "sm_120" );
			expect_lift_error(
			    "ldmatrix.sync.aligned.m16n16.x1.shared.b8 {%r0, %r1}, [%r2];",
			    ".sync.aligned.m16n16.x1.shared.b8",
			    "unsupported tensor-core instruction "
			    "'ldmatrix.sync.aligned.m16n16.x1.shared.b8'" );
			expect_lift_error(
			    "ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%r0, %r1}, [%r2];",
			    "ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8",
			    "'ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8' requires target "
			    "sm_100f, sm_101f, sm_110f or sm_120f",
			    "sm_120" );
			expect_lift_error(
			    "ldmatrix.sync.aligned.m8n16.x1.shared.s8.s4 {%r0}, [%r2];",
			    "ldmatrix.sync.aligned.m8n16.x1.shared.s8.s4",
			    "'ldmatrix.sync.aligned.m8n16.x1.shared.s8.s4' requires target sm_90a, "
			    "sm_100f, sm_101f, sm_110f or sm_120f" );
		}

		TEST( TensorLift, ChecksBlockScaleCombinationsAndSelectors )
		{
			constexpr std::string_view fragments
			    = " {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, "
			      "%f2, "
			      "%f3}, ";
			const auto mxf4 = [ & ]( std::string_view scales )
			{
				return "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale."
				       "f32.e2m1."
				       "e2m1.f32.ue8m0"
				    + std::string( fragments ) + std::string( scales ) + ";";
			};
			expect_lift_error( mxf4( "%r6, {1, 0}, %r7, {0, 0}" ), "1",
			    "'mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1."
			    "e2m1."
			    "f32.ue8m0' requires byte-id-a in {0, 2}",
			    "sm_120a" );
			expect_lift_error( mxf4( "%r6, {0, 2}, %r7, {0, 0}" ), "2",
			    "'mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1."
			    "e2m1."
			    "f32.ue8m0' requires thread-id-a in {0, 1}",
			    "sm_120a" );
			expect_lift_error( mxf4( "127, {0, 0}, %r7, {0, 0}" ), "127",
			    "expected a 32-bit scale register", "sm_120a" );
			expect_lift_error( mxf4( "%r6, {%r8, 0}, %r7, {0, 0}" ), "%r8",
			    "expected a 16-bit integer or bit-size register", "sm_120a" );
			const std::string nvf4 = "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4."
			                         "block_scale.f32.e2m1.e2m1.f32.ue8m0"
			    + std::string( fragments ) + "%r6, {0, 0}, %r7, {0, 0};";
			expect_lift_error( nvf4,
			    ".sync.aligned.m16n8k64.row.col.kind::mxf4nvf4."
			    "block_scale.f32.e2m1.e2m1.f32.ue8m0",
			    "unsupported tensor-core instruction "
			    "'mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.f32."
			    "e2m1."
			    "e2m1.f32.ue8m0'",
			    "sm_120a" );
			const std::string sparse
			    = "mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4."
			      "block_scale.f32.e2m1.e2m1.f32.ue8m0 {%f0, %f1, %f2, %f3}, {%r0, "
			      "%r1, "
			      "%r2, %r3}, {%r4, %r5, %r6, %r7}, {%f0, %f1, %f2, %f3}, %r8, 0, %r9, "
			      "{0, 1}, %r10, {0, 3};";
			expect_lift_error( sparse,
			    "mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4."
			    "block_scale.f32.e2m1.e2m1.f32.ue8m0",
			    "'mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4."
			    "block_scale.f32.e2m1.e2m1.f32.ue8m0' requires target sm_120a or "
			    "sm_121a",
			    "sm_120f" );
		}

		TEST( TensorRender, SpellsTheIdenticalInstructionInAsm )
		{
			const auto output = emit_body(
			    "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, "
			    "%f3}, "
			    "{%r0, %r1}, {%r2}, {%f0, %f1, %f2, %f3};\n"
			    "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64.rz {%rd0, %rd1}, "
			    "{%rd2}, {%rd3}, "
			    "{%rd4, %rd5};\n"
			    "mma.sp.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r0, %r1}, "
			    "{%r2, %r3}, "
			    "{%r4, %r5}, {%r6, %r7}, %r8, 3;\n"
			    "ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%r0, %r1}, "
			    "[%r9+16];\n"
			    "stmatrix.sync.aligned.m8n8.x1.b16 [%rd0], {%r3};\n"
			    "movmatrix.sync.aligned.m8n8.trans.b16 %r4, %r5;\n"
			    "wmma.store.d.sync.aligned.col.m8n8k32.global.s32 [%rd1], {%r0, %r1}, "
			    "16;\n"
			    "wmma.load.a.sync.aligned.row.m8n8k4.f64 {%rd2}, [%rd1], %r7;" );
			const auto scaled = emit_body(
			    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1."
			    "e2m1."
			    "f32.ue8m0 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, "
			    "{%f0, "
			    "%f1, %f2, %f3}, %r6, {2, 1}, %r7, {%h, %h};\n"
			    "mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::"
			    "mxf4nvf4."
			    "block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%f0, %f1, %f2, "
			    "%f3}, "
			    "{%r0, %r1, %r2, %r3}, {%r4, %r5, %r6, %r7}, {%f0, %f1, %f2, %f3}, "
			    "%r8, 0, "
			    "%r9, {0, 1}, %r10, {0, 3};\n"
			    "ldmatrix.sync.aligned.m8n16.x2.shared.s8.s4 {%r0, %r1}, [%rd0];\n"
			    "ldmatrix.sync.aligned.m16n16.x1.trans.b8x16.b6x16_p32 {%r2, %r3}, "
			    "[%rd1];\n"
			    "stmatrix.sync.aligned.m16n8.x1.trans.shared::cta.b8 [%r9], {%r3};",
			    "sm_120a" );
			expect_contains(
			    scaled, "{%10, %11, %12, %13}, %14, {2, 1}, %15, {%16, %17};\" : " );
			expect_contains(
			    scaled, "\"r\"(kd_r6), \"r\"(kd_r7), \"h\"(kd_r28), \"h\"(kd_r28));" );
			expect_contains( scaled,
			    "asm "
			    "volatile(\"mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col."
			    "kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, "
			    "%1, "
			    "%2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, "
			    "%16, "
			    "0, %17, {0, 1}, %18, {0, 3};\"" );
			expect_contains( scaled,
			    "asm volatile(\"ldmatrix.sync.aligned.m8n16.x2.shared.s8.s4 {%0, %1}, "
			    "[%2];\" : \"=r\"(kd_r0), \"=r\"(kd_r1) : \"l\"(" );
			expect_contains( scaled,
			    "asm volatile(\"ldmatrix.sync.aligned.m16n16.x1.trans.b8x16.b6x16_p32 "
			    "{%0, %1}, [%2];\"" );
			expect_contains( scaled,
			    "asm volatile(\"stmatrix.sync.aligned.m16n8.x1.trans.shared::cta.b8 "
			    "[%0], "
			    "{%1};\"" );
			expect_contains( output,
			    "asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
			    "{%0, %1, %2, "
			    "%3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\" : \"=r\"(kd_r24), "
			    "\"=r\"(kd_r25), "
			    "\"=r\"(kd_r26), \"=r\"(kd_r27) : \"r\"(kd_r0), \"r\"(kd_r1), "
			    "\"r\"(kd_r2), "
			    "\"r\"(kd_r24), \"r\"(kd_r25), \"r\"(kd_r26), \"r\"(kd_r27));" );
			expect_contains( output,
			    "asm volatile(\"mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64.rz "
			    "{%0, %1}, "
			    "{%2}, {%3}, {%4, %5};\" : \"=l\"(kd_r16), \"=l\"(kd_r17) : "
			    "\"l\"(kd_r18), "
			    "\"l\"(kd_r19), \"l\"(kd_r20), \"l\"(kd_r21));" );
			expect_contains( output,
			    "{%2, %3}, {%4, %5}, {%6, %7}, %8, 3;\" : \"=r\"(kd_r0), \"=r\"(kd_r1) "
			    ": "
			    "\"r\"(kd_r2), \"r\"(kd_r3), \"r\"(kd_r4), \"r\"(kd_r5), \"r\"(kd_r6), "
			    "\"r\"(kd_r7), \"r\"(kd_r8));" );
			expect_contains( output,
			    "asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 "
			    "{%0, %1}, "
			    "[%2];\" : \"=r\"(kd_r0), \"=r\"(kd_r1) : \"l\"(" );
			expect_contains( output,
			    "asm volatile(\"stmatrix.sync.aligned.m8n8.x1.b16 [%0], {%1};\" : : "
			    "\"l\"(kd_r16), \"r\"(kd_r3) : \"memory\");" );
			expect_contains( output,
			    "asm volatile(\"movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\" : "
			    "\"=r\"(kd_r4) : \"r\"(kd_r5));" );
			expect_contains( output,
			    "asm volatile(\"wmma.store.d.sync.aligned.col.m8n8k32.global.s32 [%0], "
			    "{%1, "
			    "%2}, 16;\" : : \"l\"(kd_r17), \"r\"(kd_r0), \"r\"(kd_r1) : "
			    "\"memory\");" );
			expect_contains( output,
			    "asm volatile(\"wmma.load.a.sync.aligned.row.m8n8k4.f64 {%0}, [%1], "
			    "%2;\" : "
			    "\"=l\"(kd_r18) : \"l\"(kd_r17), \"r\"(kd_r7) : \"memory\");" );
		}
	}
}
