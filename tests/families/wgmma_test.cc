// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90a).
#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		// %r0-%r15, %f0-%f7, %h0-%h3, %s0-%s7, %rd0-%rd3, %fd, %p.
		constexpr std::string_view declarations
		    = ".reg .b32 %r<16>; .reg .f32 %f<8>; .reg .f16x2 %h<4>; .reg .s32 %s<8>;\n"
		      ".reg .b64 %rd<4>; .reg .f64 %fd; .reg .pred %p;\n";

		std::string module_text( std::string_view body, std::string_view target = "sm_90a",
		    std::string_view version = "9.5" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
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
		    std::string_view message, std::string_view target = "sm_90a",
		    std::string_view version = "9.5" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, target, version );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message, message );
			EXPECT_EQ( lifted.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( lifted.error().span.length, offending.size() );
		}

		std::string emit_body( std::string_view body )
		{
			const auto parsed = parse_module( module_text( body ) );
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

		TEST( WgmmaDecode, RecordsQualifiersFragmentsAndOperands )
		{
			const std::string_view body
			    = "wgmma.mma_async.sp.sync.aligned.m64n8k64.satfinite.s32.s8.u8 {%s0, "
			      "%s1, "
			      "%s2, %s3}, {%r0, %r1, %r2, %r3}, %rd1, %r4, 0, %p;\n"
			      "wgmma.mma_async.sync.aligned.m64n8k256.s32.b1.b1.and.popc {%s0, "
			      "%s1, %s2, "
			      "%s3}, %rd0, %rd1, 1;\n"
			      "wgmma.wait_group.sync.aligned 3;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 3u );

			const auto& sparse
			    = std::get<warpgroup_instruction>( instructions[ 0 ].operation );
			EXPECT_EQ( sparse.qualifiers.operation, warpgroup_operation::mma_async );
			EXPECT_TRUE( sparse.qualifiers.sparse );
			EXPECT_EQ( sparse.qualifiers.n, 8u );
			EXPECT_EQ( sparse.qualifiers.k, 64u );
			EXPECT_EQ(
			    sparse.qualifiers.saturation, warpgroup_saturation::after_shape );
			EXPECT_EQ( sparse.qualifiers.types[ 2 ], matrix_type::u8 );
			EXPECT_EQ( sparse.accumulators.size(), 4u );
			EXPECT_EQ( sparse.a_registers.size(), 4u );
			EXPECT_EQ( sparse.scalars.size(), 4u );

			const auto& bits
			    = std::get<warpgroup_instruction>( instructions[ 1 ].operation );
			EXPECT_TRUE( bits.qualifiers.and_popc );
			EXPECT_TRUE( bits.a_registers.empty() );
			EXPECT_EQ( bits.scalars.size(), 3u );

			const auto& wait
			    = std::get<warpgroup_instruction>( instructions[ 2 ].operation );
			EXPECT_EQ( wait.qualifiers.operation, warpgroup_operation::wait_group );
			EXPECT_EQ( wait.scalars.size(), 1u );
		}

		TEST( WgmmaDecode, RejectsQualifiersOutsideTheIsaOrder )
		{
			expect_parse_error( "wgmma.fence.aligned.sync;", ".aligned",
			    "unsupported modifier '.aligned'" );
			expect_parse_error(
			    "wgmma.fence;", "wgmma.fence", "expected '.sync' in 'wgmma.fence'" );
			expect_parse_error( "wgmma.arrive.sync.aligned;", ".arrive",
			    "unsupported modifier '.arrive'" );
			expect_parse_error( "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16.rn "
			                    "{%f0, %f1, %f2, %f3}, "
			                    "%rd0, %rd1, 1, 1, 1, 0, 0;",
			    ".rn", "unsupported modifier '.rn'" );
			expect_parse_error( "wgmma.mma_async.sync.aligned.m64n8.f32.f16.f16 {%f0, "
			                    "%f1, %f2, %f3}, %rd0, "
			                    "%rd1, 1, 1, 1, 0, 0;",
			    ".m64n8", "unsupported modifier '.m64n8'" );
			expect_parse_error( "wgmma.mma_async.sync.aligned.m64n8k256.s32.b1.b1.and "
			                    "{%s0, %s1, %s2, %s3}, %rd0, %rd1, 1;",
			    "wgmma.mma_async.sync.aligned.m64n8k256.s32.b1.b1.and",
			    "expected '.popc' in "
			    "'wgmma.mma_async.sync.aligned.m64n8k256.s32.b1.b1.and'" );
		}

		TEST( WgmmaLift, ChecksCombinationsTargetsAndVersions )
		{
			expect_lift_error( "wgmma.mma_async.sync.aligned.m64n40k32.s32.s8.s8 {%s0, "
			                   "%s1, %s2, %s3}, "
			                   "%rd0, %rd1, 1;",
			    ".mma_async.sync.aligned.m64n40k32.s32.s8.s8",
			    "unsupported wgmma instruction "
			    "'wgmma.mma_async.sync.aligned.m64n40k32.s32.s8.s8'" );
			expect_lift_error( "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.f16 "
			                   "{%f0, %f1, %f2, %f3}, "
			                   "%rd0, %rd1, 1, 1, 1, 0, 0;",
			    ".mma_async.sync.aligned.m64n8k16.f32.bf16.f16",
			    "unsupported wgmma instruction "
			    "'wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.f16'" );
			expect_lift_error( "wgmma.fence.sync.aligned;", "wgmma.fence.sync.aligned",
			    "'wgmma.fence.sync.aligned' requires target sm_90a", "sm_90" );
			expect_lift_error( "wgmma.commit_group.sync.aligned;",
			    "wgmma.commit_group.sync.aligned",
			    "'wgmma.commit_group.sync.aligned' requires target sm_90a", "sm_100a" );
			expect_lift_error( "wgmma.mma_async.sp.sync.aligned.m64n8k64.s32.s8.s8 "
			                   "{%s0, %s1, %s2, %s3}, "
			                   "%rd0, %rd1, %r0, 0, 1;",
			    "wgmma.mma_async.sp.sync.aligned.m64n8k64.s32.s8.s8",
			    "'wgmma.mma_async.sp.sync.aligned.m64n8k64.s32.s8.s8' requires PTX 8.2 "
			    "or "
			    "newer",
			    "sm_90a", "8.1" );
			expect_lift_error(
			    "wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.s8 {%s0, %s1, %s2, %s3}, "
			    "%rd0, %rd1, 1;",
			    "wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.s8",
			    "'wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.s8' requires PTX 8.4 or "
			    "newer",
			    "sm_90a", "8.3" );
		}

		TEST( WgmmaLift, ChecksFragmentsAndOperands )
		{
			constexpr std::string_view f16
			    = "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 ";
			const auto with = [ & ]( std::string_view operands )
			{ return std::string( f16 ) + std::string( operands ) + ";"; };
			expect_lift_error( with( "{%f0, %f1, %f2}, %rd0, %rd1, 1, 1, 1, 0, 0" ),
			    "{%f0, %f1, %f2}",
			    "'wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16' expects 4 "
			    "registers in "
			    "this fragment" );
			expect_lift_error(
			    with( "{%f0, %f1, %f2, %s3}, %rd0, %rd1, 1, 1, 1, 0, 0" ), "%s3",
			    "expected a .f32 or .b32 register" );
			expect_lift_error(
			    with( "{%f0, %f1, %f2, %f3}, {%f4, %f5, %f6, %f7}, %rd1, 1, 1, "
			          "1, 0" ),
			    "%f4", "expected a .f16x2 or .b32 register" );
			expect_lift_error( with( "{%f0, %f1, %f2, %f3}, %fd, %rd1, 1, 1, 1, 0, 0" ),
			    "%fd", "expected a 64-bit integer or bit-size register for a-desc" );
			expect_lift_error( with( "{%f0, %f1, %f2, %f3}, %rd0, 5, 1, 1, 1, 0, 0" ),
			    "5", "expected a 64-bit integer or bit-size register for b-desc" );
			expect_lift_error(
			    with( "{%f0, %f1, %f2, %f3}, %rd0, %rd1, 2, 1, 1, 0, 0" ), "2",
			    "'wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16' requires scale-d "
			    "in {0, "
			    "1}" );
			expect_lift_error(
			    with( "{%f0, %f1, %f2, %f3}, %rd0, %rd1, %r0, 1, 1, 0, 0" ), "%r0",
			    "expected a .pred register or 0 or 1 for scale-d" );
			expect_lift_error(
			    with( "{%f0, %f1, %f2, %f3}, %rd0, %rd1, %p, 0, 1, 1, 1" ), "0",
			    "'wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16' requires "
			    "imm-scale-a in "
			    "{-1, 1}" );
			expect_lift_error(
			    with( "{%f0, %f1, %f2, %f3}, %rd0, %rd1, %p, 1, 1, 2, 0" ), "2",
			    "'wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16' requires "
			    "imm-trans-a in "
			    "{0, 1}" );
			expect_lift_error(
			    with( "{%f0, %f1, %f2, %f3}, {%h0, %h1, %h2, %h3}, %rd1, %p, 1, "
			          "1, 0, 0" ),
			    "0",
			    "'wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16' expects 6 "
			    "operands after "
			    "the accumulator fragment" );
			expect_lift_error(
			    "wgmma.mma_async.sync.aligned.m64n8k8.f32.tf32.tf32 {%f0, %f1, "
			    "%f2, %f3}, {%f4, %f5, %f6, %f7}, %rd1, 1, 1, 1;",
			    "%f4", "expected a .b32 register" );
			expect_lift_error(
			    "wgmma.mma_async.sp.sync.aligned.m64n8k64.s32.s8.s8 {%s0, %s1, "
			    "%s2, %s3}, %rd0, %rd1, %r0, 1, %p;",
			    "1",
			    "'wgmma.mma_async.sp.sync.aligned.m64n8k64.s32.s8.s8' requires sp-sel "
			    "in {0}" );
			expect_lift_error(
			    "wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16 {%f0, %f1, "
			    "%f2, %f3}, %rd0, %rd1, %r0, 2, 1, 1, 1, 0, 0;",
			    "2",
			    "'wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.f16.f16' requires "
			    "sp-sel in {0, "
			    "1}" );
			expect_lift_error( "wgmma.wait_group.sync.aligned %r0;", "%r0",
			    "'wgmma.wait_group.sync.aligned' requires an integer constant in the "
			    "range "
			    "0..4294967295" );
		}

		TEST( WgmmaRender, SpellsTheIdenticalInstructionInAsm )
		{
			const auto output = emit_body(
			    "wgmma.fence.sync.aligned;\n"
			    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%f0, %f1, %f2, "
			    "%f3}, "
			    "%rd0, %rd1, %p, -1, 1, 1, 0;\n"
			    "@%p wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.u8.satfinite {%s0, "
			    "%s1, %s2, "
			    "%s3}, {%r0, %r1, %r2, %r3}, %rd1, 1;\n"
			    "wgmma.commit_group.sync.aligned;\n"
			    "wgmma.wait_group.sync.aligned 4294967295;" );
			expect_contains( output,
			    "asm volatile(\"wgmma.fence.sync.aligned;\" : : : \"memory\")" );
			expect_contains( output,
			    "asm volatile(\"{\\n\\t.reg .pred p;\\n\\tsetp.ne.b32 p, %6, 0;\\n\\t"
			    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, "
			    "%4, %5, "
			    "p, -1, 1, 1, 0;\\n}\" : \"+r\"(" );
			expect_contains( output,
			    "asm "
			    "volatile(\"wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.u8.satfinite "
			    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1;\" : \"+r\"(" );
			expect_contains( output,
			    "asm volatile(\"wgmma.commit_group.sync.aligned;\" : : : \"memory\")" );
			expect_contains( output,
			    "asm volatile(\"wgmma.wait_group.sync.aligned 4294967295;\" : : : "
			    "\"memory\")" );
		}
	}
}
