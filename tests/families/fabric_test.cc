// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100+,
// sm_107f for the tensor forms, and CUDA Fabric Transport logical endpoints).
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
		      ".reg .s32 %s<8>; .reg .pred %p;\n"
		      ".shared .align 16 .b8 buffer[512]; .shared .align 8 .b64 bar;\n";

		std::string module_text( std::string_view body, std::string_view target = "sm_100",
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
		    std::string_view message, std::string_view target = "sm_100",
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

		std::string emit_body( std::string_view body, std::string_view target = "sm_100" )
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

		constexpr std::string_view put_prefix
		    = "fabric.try_put.async.shared::cta.mbarrier::"
		      "complete_tx::16B.mbarrier::report::fabric";

		TEST( FabricDecode, RecordsQualifiersAndOperands )
		{
			const std::string_view body
			    = "fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::"
			      "16B."
			      "mbarrier::report::fabric.counted::bytes.L2::cache_hint.relaxed.sys."
			      "b128 "
			      "[%r0, %rd0, %rd1], [buffer], 256, [bar], %rd2;\n"
			      "fabric.try_get.async.tensor.2d.shared::cta.tile.mbarrier::complete_"
			      "tx::bytes."
			      "mbarrier::report::fabric.override::global_address.override::global_"
			      "dim_stride."
			      "relaxed.sys.b128 [buffer], [%rd3, %r0, %rd0, {%h0, %h1}, {%r1}, "
			      "%h2, {%s0, "
			      "%s1}], [bar];\n"
			      "fabric.wait.sync_restrict::read 2;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 3u );
			const auto& put
			    = std::get<fabric_instruction>( instructions[ 0 ].operation );
			EXPECT_EQ( put.qualifiers.operation, fabric_operation::put );
			EXPECT_TRUE( put.qualifiers.multimem );
			EXPECT_TRUE( put.qualifiers.counted );
			EXPECT_TRUE( put.qualifiers.hinted );
			EXPECT_TRUE( put.handle.counter );
			EXPECT_TRUE( put.policy );
			const auto& get
			    = std::get<fabric_instruction>( instructions[ 1 ].operation );
			EXPECT_TRUE( get.qualifiers.tensor );
			EXPECT_EQ( get.qualifiers.dimensions, 2u );
			EXPECT_EQ( get.qualifiers.attribute, fabric_attribute::dimension_stride );
			EXPECT_EQ( get.tensor.sizes.count, 2u );
			EXPECT_EQ( get.tensor.lower_strides.count, 1u );
			EXPECT_TRUE( get.tensor.upper_stride );
			EXPECT_EQ( get.tensor.coordinates.count, 2u );
			const auto& wait
			    = std::get<fabric_instruction>( instructions[ 2 ].operation );
			EXPECT_EQ( wait.qualifiers.operation, fabric_operation::wait );
			EXPECT_FALSE( wait.qualifiers.wait_reads );
		}

		TEST( FabricDecode, RejectsUnknownModifiers )
		{
			expect_parse_error( "fabric.try_move.async [%r0, %rd0];", ".try_move",
			    "unsupported modifier '.try_move'" );
			expect_parse_error(
			    "fabric.try_get.async.tensor.1d.shared::cta.mbarrier::complete_tx::"
			    "bytes."
			    "mbarrier::report::fabric.override::global_address.override::global_"
			    "dim_stride."
			    "relaxed.sys.b128 [buffer], [%rd3, %r0, %rd0, {%s0}], [bar];",
			    ".override::global_dim_stride",
			    "unsupported modifier '.override::global_dim_stride'" );
			expect_parse_error(
			    "fabric.try_get.async.shared::cta.mbarrier::complete_tx::bytes."
			    "mbarrier::report::fabric.relaxed.gpu.b128 [buffer], [%r0, %rd0], "
			    "256, [bar];",
			    ".gpu", "unsupported modifier '.gpu'" );
		}

		TEST( FabricLift, AcceptsTheIsaCombinationsOnly )
		{
			// try_put completes with ::16B, .counted::bytes excludes .cp_mask.
			expect_lift_error(
			    "fabric.try_put.async.shared::cta.mbarrier::complete_tx::bytes."
			    "mbarrier::"
			    "report::fabric.relaxed.sys.b128 [%r0, %rd0], [buffer], 256, [bar];",
			    ".try_put.async.shared::cta.mbarrier::complete_tx::bytes.mbarrier::"
			    "report::"
			    "fabric.relaxed.sys.b128",
			    "unsupported fabric instruction "
			    "'fabric.try_put.async.shared::cta.mbarrier::"
			    "complete_tx::bytes.mbarrier::report::fabric.relaxed.sys.b128'" );
			expect_lift_error( std::string( put_prefix )
			        + ".counted::bytes.cp_mask.relaxed.sys.b128 [%r0, %rd0, %rd1], "
			          "[buffer], "
			          "256, [bar], %h0;",
			    std::string( put_prefix.substr( 6 ) )
			        + ".counted::bytes.cp_mask.relaxed.sys.b128",
			    "unsupported fabric instruction '" + std::string( put_prefix )
			        + ".counted::bytes.cp_mask.relaxed.sys.b128'" );
		}

		TEST( FabricLift, ChecksVersionsTargetsAndOperands )
		{
			expect_lift_error( "fabric.submit;", "fabric.submit",
			    "'fabric.submit' requires sm_100 or newer", "sm_90" );
			expect_lift_error( "fabric.submit.commit_group;",
			    "fabric.submit.commit_group",
			    "'fabric.submit.commit_group' requires PTX 9.5 or newer", "sm_100",
			    "9.4" );
			expect_lift_error( "fabric.try_get.async.tensor.1d.shared::cta.mbarrier::"
			                   "complete_tx::bytes."
			                   "mbarrier::report::fabric.override::global_address."
			                   "relaxed.sys.b128 [buffer], "
			                   "[%rd3, %r0, %rd0, {%s0}], [bar];",
			    "fabric.try_get.async.tensor.1d.shared::cta.mbarrier::complete_tx::"
			    "bytes."
			    "mbarrier::report::fabric.override::global_address.relaxed.sys.b128",
			    "'fabric.try_get.async.tensor.1d.shared::cta.mbarrier::complete_tx::"
			    "bytes."
			    "mbarrier::report::fabric.override::global_address.relaxed.sys.b128' "
			    "requires "
			    "target sm_107f",
			    "sm_120a" );
			expect_lift_error( "fabric.try_pullred.async.multimem.shared::cta.mbarrier:"
			                   ":complete_tx::bytes."
			                   "mbarrier::report::fabric.relaxed.sys.add.u32.sync "
			                   "[buffer], [%r0, %rd0], 256, "
			                   "[bar], 0xFFFF;",
			    "0xFFFF", "fabric.try_pullred requires the member mask 0xFFFFFFFF" );
			expect_lift_error( std::string( put_prefix )
			        + ".relaxed.sys.b128 [%rd0, %rd1], [buffer], 256, [bar];",
			    "%rd0", "expected a 32-bit integer or bit-size register" );
			expect_lift_error( std::string( put_prefix )
			        + ".relaxed.sys.b128 [%r0, %rd0], [buffer], 40, [bar];",
			    "40", "fabric copy size must be a multiple of 16" );
		}

		TEST( FabricLift, MarksEveryRuleDocDerived )
		{
			std::size_t count = 0;
			for ( const auto family : instruction_rules() )
			{
				for ( const auto& rule : family )
				{
					if ( rule.mnemonic.starts_with( "fabric." ) )
					{
						EXPECT_TRUE( rule.doc_derived ) << rule.mnemonic;
						++count;
					}
				}
			}
			EXPECT_EQ( count, 1454u );
		}

		TEST( FabricRender, UsesLibcuxxWrappersWhereTheySpellTheInstruction )
		{
			const auto output = emit_body( std::string( put_prefix )
			    + ".cp_mask.relaxed.sys.b128 [%r0, %rd0], [buffer], 256, [bar], %h0;\n"
			      "fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B."
			      "mbarrier::report::"
			      "fabric.counted::bytes.relaxed.sys.min.s64 [%r0, %rd0, %rd1], "
			      "[buffer], 256, "
			      "[bar];\n"
			      "fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B."
			      "mbarrier::report::"
			      "fabric.L2::cache_hint.relaxed.sys.cas.b128 [%r0, %rd0], [buffer], "
			      "[buffer+32], [bar], %rd2;\n"
			      "fabric.submit.op_restrict::fetching;\nfabric.wait.sync_restrict::"
			      "read 3;\n"
			      "fabric.wait.sync_restrict::reads;" );
			expect_contains( output,
			    "cuda::ptx::fabric_try_put_cp_mask(cuda::ptx::space_shared, "
			    "cuda::ptx::sem_relaxed, cuda::ptx::scope_sys, " );
			expect_contains( output,
			    "cuda::ptx::fabric_try_red_counted(cuda::ptx::op_min, "
			    "cuda::ptx::space_shared, " );
			expect_contains(
			    output, "static_cast<const std::int64_t*>(__cvta_shared_to_generic(" );
			expect_contains( output,
			    "cuda::ptx::fabric_try_atom_L2_cache_hint(cuda::ptx::space_shared, "
			    "cuda::ptx::sem_relaxed, cuda::ptx::scope_sys, cuda::ptx::op_cas, " );
			expect_contains( output, "static_cast<uint4*>(__cvta_shared_to_generic(" );
			expect_contains(
			    output, "cuda::ptx::fabric_submit_op_restrict_fetching()" );
			expect_contains( output, "cuda::ptx::fabric_wait(cuda::ptx::n32_t<3>{})" );
			expect_contains( output,
			    "asm volatile(\"fabric.wait.sync_restrict::reads;\" : : : "
			    "\"memory\")" );
		}

		TEST( FabricRender, SpellsTheOtherFormsInAsm )
		{
			const auto output = emit_body( "fabric.try_get.async.shared::cta.mbarrier::"
			                               "complete_tx::bytes.mbarrier::report::"
			                               "fabric.L2::cache_hint.relaxed.sys.b128 "
			                               "[buffer], [%r0, %rd0], 256, [bar], %rd2;\n"
			                               "fabric.try_pullred.async.multimem.shared::"
			                               "cta.mbarrier::complete_tx::bytes."
			                               "mbarrier::report::fabric.relaxed.sys.add."
			                               "acc::f16.e4m3.sync [buffer], [%r0, "
			                               "%rd0], 256, [bar], 0xFFFFFFFF;",
			    "sm_120a" );
			expect_contains( output,
			    "asm "
			    "volatile(\"fabric.try_get.async.shared::cta.mbarrier::complete_tx::"
			    "bytes."
			    "mbarrier::report::fabric.L2::cache_hint.relaxed.sys.b128 [%0], [%1, "
			    "%2], %3, "
			    "[%4], %5;\"" );
			expect_contains( output,
			    "relaxed.sys.add.acc::f16.e4m3.sync [%0], [%1, %2], %3, [%4], "
			    "4294967295;\"" );
		}

		TEST( FabricRender, SpellsTensorOperands )
		{
			const auto output = emit_body(
			    "fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::"
			    "complete_tx::"
			    "16B.mbarrier::report::fabric.counted::bytes.override::global_address."
			    "override::global_dim_stride.relaxed.sys.b128 [%rd3, %r0, %rd0, %rd1, "
			    "{%h0, "
			    "%h1}, {%r1}, %h2, {%s0, %s1}], [buffer], 256, [bar];\n"
			    "fabric.try_red.async.tensor.1d.shared::cta.mbarrier::complete_tx::16B."
			    "mbarrier::report::fabric.override::global_address.override::global_"
			    "dim."
			    "relaxed.sys.max [%rd3, %r0, %rd0, {%c0}, {%s0}], [buffer], 256, "
			    "[bar];",
			    "sm_107f" );
			expect_contains(
			    output, "cuda::ptx::fabric_try_put_tensor_multimem_counted_override(" );
			expect_contains( output, "fabric_array<std::uint16_t, 2>{" );
			expect_contains( output, "fabric_array<std::int32_t, 2>{" );
			expect_contains( output,
			    "relaxed.sys.max [%0, %1, %2, {%%km0}, {%4}], [%5], %6, [%7];" );
		}
	}
}
