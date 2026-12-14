// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90+
// with multicast objects, which the test GPU does not support).
#include "ptx/instruction_table.hh"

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
		constexpr std::string_view declarations
		    = ".reg .b8 %c<8>; .reg .b16 %h<8>; .reg .b32 %r<8>; .reg .b64 %rd<8>;\n"
		      ".reg .f32 %f<4>; .reg .s32 %s<4>; .reg .pred %p;\n"
		      ".shared .align 16 .b8 buffer[256];\n";

		std::string module_text( std::string_view body, std::string_view target = "sm_90",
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
		    std::string_view message, std::string_view target = "sm_90",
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

		TEST( MultimemDecode, RecordsQualifiersAndOperands )
		{
			const std::string_view body
			    = "multimem.ld_reduce.acquire.gpu.global.add.acc::f32.v4.f16x2 {%r0, "
			      "%r1, %r2, "
			      "%r3}, [%rd0+16];\n"
			      "multimem.red.release.sys.add.u64 [%rd0], %rd1;\n"
			      "multimem.cp.reduce.async.bulk.relaxed.cta.global.shared::cta.bulk_"
			      "group.add."
			      "noftz.bf16 [%rd0], [buffer], 256;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 3u );
			const auto& load
			    = std::get<multimem_instruction>( instructions[ 0 ].operation );
			EXPECT_EQ( load.qualifiers.operation, multimem_operation::load_reduce );
			EXPECT_EQ( load.qualifiers.semantics, multimem_semantics::acquire );
			EXPECT_EQ( load.qualifiers.scope, multimem_scope::gpu );
			EXPECT_TRUE( load.qualifiers.global );
			EXPECT_EQ( load.qualifiers.accumulator, multimem_accumulator::f32 );
			EXPECT_EQ( load.qualifiers.vector, 4u );
			EXPECT_EQ( load.qualifiers.element, multimem_element::f16x2 );
			EXPECT_EQ( load.values.count, 4u );
			EXPECT_EQ( load.address.offset, 16 );
			const auto& reduce
			    = std::get<multimem_instruction>( instructions[ 1 ].operation );
			EXPECT_EQ( reduce.qualifiers.operation, multimem_operation::reduce );
			EXPECT_FALSE( reduce.qualifiers.global );
			const auto& bulk
			    = std::get<multimem_instruction>( instructions[ 2 ].operation );
			EXPECT_EQ( bulk.qualifiers.operation, multimem_operation::bulk_reduce );
			EXPECT_TRUE( bulk.qualifiers.no_flush );
			EXPECT_EQ( bulk.qualifiers.element, multimem_element::bf16 );
		}

		TEST( MultimemDecode, RejectsUnknownModifiersAndShapes )
		{
			expect_parse_error( "multimem.ld_reduce.global.add.u32.rn %r0, [%rd0];",
			    ".rn", "unsupported modifier '.rn'" );
			expect_parse_error(
			    "multimem.ld %r0, [%rd0];", ".ld", "unsupported modifier '.ld'" );
			expect_parse_error( "multimem.st.v2.f32 [%rd0], {%r0, %r1, %r2};",
			    "{%r0, %r1, %r2", "expected 2 vector elements" );
		}

		TEST( MultimemLift, AcceptsTheIsaCombinationsOnly )
		{
			// ptxas requires a scope with .relaxed/.acquire/.release and none with .weak.
			expect_lift_error( "multimem.ld_reduce.relaxed.global.add.u32 %r0, [%rd0];",
			    ".ld_reduce.relaxed.global.add.u32",
			    "unsupported multimem instruction "
			    "'multimem.ld_reduce.relaxed.global.add.u32'" );
			expect_lift_error( "multimem.st.weak.gpu.b32 [%rd0], %r0;",
			    ".st.weak.gpu.b32",
			    "unsupported multimem instruction 'multimem.st.weak.gpu.b32'" );
			// .min/.max exclude .f32/.f64; .f64 takes no vector; red has no .weak.
			expect_lift_error( "multimem.ld_reduce.min.f32 %r0, [%rd0];",
			    ".ld_reduce.min.f32",
			    "unsupported multimem instruction 'multimem.ld_reduce.min.f32'" );
			expect_lift_error( "multimem.st.v2.f64 [%rd0], {%rd1, %rd2};", ".st.v2.f64",
			    "unsupported multimem instruction 'multimem.st.v2.f64'" );
			expect_lift_error( "multimem.red.weak.add.u32 [%rd0], %r0;",
			    ".red.weak.add.u32",
			    "unsupported multimem instruction 'multimem.red.weak.add.u32'" );
			// .add.f16 bulk reductions require .noftz.
			expect_lift_error( "multimem.cp.reduce.async.bulk.global.shared::cta.bulk_"
			                   "group.add.f16 [%rd0], "
			                   "[buffer], 256;",
			    ".cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f16",
			    "unsupported multimem instruction "
			    "'multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.add."
			    "f16'" );
		}

		TEST( MultimemLift, ChecksVersionsTargetsAndOperands )
		{
			expect_lift_error( "multimem.st.global.b32 [%rd0], %r0;",
			    "multimem.st.global.b32",
			    "'multimem.st.global.b32' requires sm_90 or newer", "sm_89" );
			expect_lift_error( "multimem.ld_reduce.add.acc::f32.f16x2 %r0, [%rd0];",
			    "multimem.ld_reduce.add.acc::f32.f16x2",
			    "'multimem.ld_reduce.add.acc::f32.f16x2' requires PTX 8.2 or newer",
			    "sm_90", "8.1" );
			expect_lift_error(
			    "multimem.ld_reduce.add.v4.e4m3 {%c0, %c1, %c2, %c3}, [%rd0];",
			    "multimem.ld_reduce.add.v4.e4m3",
			    "'multimem.ld_reduce.add.v4.e4m3' requires target sm_100f, sm_101f, "
			    "sm_110f, "
			    "sm_120a or sm_121a",
			    "sm_120f" );
			expect_lift_error( "multimem.st.async.release.gpu.u32 [%rd0], %r0;",
			    "multimem.st.async.release.gpu.u32",
			    "'multimem.st.async.release.gpu.u32' requires sm_100 or newer" );
			expect_lift_error( "multimem.cp.async.bulk.weak.global.shared::cta.bulk_"
			                   "group [%rd0], [buffer], 256;",
			    "multimem.cp.async.bulk.weak.global.shared::cta.bulk_group",
			    "'multimem.cp.async.bulk.weak.global.shared::cta.bulk_group' requires "
			    "target "
			    "sm_90a, sm_100f or sm_110f",
			    "sm_120a" );
			expect_lift_error(
			    "multimem.ld_reduce.add.v4.e4m3 {%h0, %h1, %h2, %h3}, [%rd0];", "%h0",
			    "expected a 8-bit register", "sm_120a" );
			expect_lift_error( "multimem.ld_reduce.global.add.u32 %r0, [%r1];", "%r1",
			    "expected a 64-bit address register" );
			expect_lift_error( "multimem.cp.async.bulk.global.shared::cta.bulk_group "
			                   "[%rd0], [buffer], 24;",
			    "24", "bulk copy size must be a multiple of 16" );
		}

		TEST( MultimemLift, MarksEveryRuleDocDerived )
		{
			std::size_t count = 0;
			for ( const auto family : instruction_rules() )
			{
				for ( const auto& rule : family )
				{
					if ( rule.mnemonic.starts_with( "multimem." ) )
					{
						EXPECT_TRUE( rule.doc_derived ) << rule.mnemonic;
						++count;
					}
				}
			}
			EXPECT_EQ( count, 4234u );
		}

		TEST( MultimemRender, UsesLibcuxxForTheGlobalIntegerForms )
		{
			const auto output
			    = emit_body( "multimem.ld_reduce.weak.global.min.s64 %rd1, [%rd0];\n"
			                 "multimem.st.release.cta.global.b32 [%rd0], %r0;\n"
			                 "multimem.red.relaxed.gpu.global.add.s32 [%rd0], %r1;" );
			expect_contains( output, "#include <cuda/ptx>" );
			expect_contains( output,
			    "= cuda::ptx::multimem_ld_reduce(cuda::ptx::sem_weak, "
			    "cuda::ptx::op_min, "
			    "static_cast<const std::int64_t*>(__cvta_global_to_generic(" );
			expect_contains( output,
			    "cuda::ptx::multimem_st(cuda::ptx::sem_release, cuda::ptx::scope_cta, "
			    "static_cast<std::uint32_t*>(__cvta_global_to_generic(" );
			expect_contains( output,
			    "cuda::ptx::multimem_red(cuda::ptx::sem_relaxed, cuda::ptx::scope_gpu, "
			    "cuda::ptx::op_add, "
			    "static_cast<std::int32_t*>(__cvta_global_to_generic(" );
			expect_contains( output, "signed32(" );
		}

		TEST( MultimemRender, SpellsTheOtherFormsInAsm )
		{
			const auto output = emit_body(
			    "multimem.ld_reduce.add.u32 %r0, [%rd0];\n"
			    "multimem.st.relaxed.sys.global.v2.f32 [%rd0], {%f0, %f1};\n"
			    "@%p multimem.cp.async.bulk.global.shared::cta.bulk_group.cp_mask "
			    "[%rd0], [buffer], %r2, %h0;",
			    "sm_100" );
			expect_contains( output,
			    "asm volatile(\"multimem.ld_reduce.add.u32 %0, [%1];\" : \"=r\"(" );
			expect_contains( output,
			    "asm volatile(\"multimem.st.relaxed.sys.global.v2.f32 [%0], {%1, "
			    "%2};\" : : "
			    "\"l\"(" );
			expect_contains( output,
			    "asm "
			    "volatile(\"multimem.cp.async.bulk.global.shared::cta.bulk_group.cp_"
			    "mask "
			    "[%0], [%1], %2, %3;\"" );
			expect_contains( output, ": \"memory\")" );
		}

		TEST( MultimemRender, PassesFp8ElementsThroughByteRegisters )
		{
			const auto output
			    = emit_body( "multimem.ld_reduce.relaxed.gpu.global.add.acc::f16.v4."
			                 "e4m3 {%c0, %c1, %c2, "
			                 "%c3}, [%rd0];\n"
			                 "multimem.st.global.v4.e5m2 [%rd0], {%c0, %c1, %c2, %c3};",
			        "sm_120a" );
			expect_contains( output,
			    "asm volatile(\"{\\n\\t.reg .b8 %%km<4>;\\n\\t"
			    "multimem.ld_reduce.relaxed.gpu.global.add.acc::f16.v4.e4m3 {%%km0, "
			    "%%km1, "
			    "%%km2, %%km3}, [%4];\\n\\tcvt.u16.u8 %0, %%km0;" );
			expect_contains( output, "= static_cast<std::uint8_t>(" );
			expect_contains( output, "cvt.u8.u16 %%km0, %1;\\n\\t" );
			expect_contains( output, "\"h\"(static_cast<unsigned short>(" );
		}
	}
}
