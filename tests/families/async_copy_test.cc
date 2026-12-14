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
		// Variable indices: %p 0, %r 1, %rd 2, %h 3.
		constexpr std::string_view declarations
		    = ".reg .pred %p; .reg .b32 %r; .reg .b64 %rd; .reg .b16 %h;\n"
		      ".shared .align 16 .b8 window[64];\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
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
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, version, target );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message, message );
			EXPECT_EQ( lifted.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( lifted.error().span.length, offending.size() );
		}

		std::expected<ir::module, diagnostic> lift_body( std::string_view body,
		    std::string_view version = "9.5", std::string_view target = "sm_80" )
		{
			const auto parsed = parse_module( module_text( body, version, target ) );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			return lift( *parsed );
		}

		std::string emit_body( std::string_view body )
		{
			const auto lifted = lift_body( body );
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

		TEST( AsyncCopyDecode, DecodesCopiesGroupsAndArrivals )
		{
			const std::string_view body
			    = "cp.async.cg.shared::cta.global [%rd+16], [%rd], 16, %r;\n"
			      "cp.async.ca.shared.global [window], [%rd], 4, %p;\n"
			      "cp.async.wait_group 3;\n"
			      "cp.async.wait_all;\n"
			      "cp.async.mbarrier.arrive.noinc.shared.b64 [%r];";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 5u );

			const auto& wide = std::get<async_copy>( instructions[ 0 ].operation );
			EXPECT_TRUE( wide.global_level );
			EXPECT_TRUE( wide.cta_qualifier );
			EXPECT_EQ( wide.destination.offset, 16 );
			ASSERT_TRUE( wide.extra );
			EXPECT_TRUE( std::holds_alternative<register_id>( wide.extra->value ) );
			EXPECT_EQ( std::string_view( text ).substr(
			               wide.cache_span.offset, wide.cache_span.length ),
			    ".cg" );

			const auto& narrow = std::get<async_copy>( instructions[ 1 ].operation );
			EXPECT_FALSE( narrow.global_level );
			EXPECT_TRUE( std::holds_alternative<symbol_id>( narrow.destination.base ) );

			const auto& group
			    = std::get<async_copy_wait>( instructions[ 2 ].operation );
			ASSERT_TRUE( group.pending );
			EXPECT_EQ( std::get<immediate>( group.pending->value ).value, 3u );
			EXPECT_FALSE(
			    std::get<async_copy_wait>( instructions[ 3 ].operation ).pending );

			const auto& arrive
			    = std::get<async_copy_arrive>( instructions[ 4 ].operation );
			EXPECT_TRUE( arrive.no_increment );
			EXPECT_EQ( arrive.space, memory_space::shared );
			EXPECT_FALSE( arrive.cta_qualifier );
		}

		TEST( AsyncCopyDecode, LocatesUnsupportedModifiers )
		{
			expect_parse_error( "cp.async.ca.shared.global.L2::512B [%r], [%rd], 16;",
			    ".L2::512B", "unsupported modifier '.L2::512B'" );
			expect_parse_error( "cp.async.ca.shared.global.L2::256B.L2::cache_hint "
			                    "[%r], [%rd], 16, %rd;",
			    ".L2::cache_hint", "unsupported modifier '.L2::cache_hint'" );
			expect_parse_error( "cp.async.ca.shared::cluster.global [%r], [%rd], 16;",
			    ".shared::cluster", "unsupported modifier '.shared::cluster'" );
			expect_parse_error( "cp.async.cs.shared.global [%r], [%rd], 16;", ".cs",
			    "unsupported modifier '.cs'" );
			expect_parse_error(
			    "cp.async.wait_group %r;", "%r", "expected an integer literal" );
		}

		TEST( AsyncCopyLift, ChecksSizesAndOperands )
		{
			expect_lift_error( "cp.async.ca.shared.global [%r], [%rd], 2;", "2",
			    "cp-size must be the integer constant 4, 8 or 16" );
			expect_lift_error( "cp.async.cg.shared.global [%r], [%rd], 8;", "8",
			    "'.cg' requires a cp-size of 16" );
			expect_lift_error(
			    "cp.async.cg.shared.global.L2::cache_hint [%r], [%rd], 16, %r;", "%r",
			    "expected a 64-bit register" );
			expect_lift_error( "cp.async.ca.shared.global.L2::64B [%r], [%rd], 4;",
			    "cp.async.ca.shared.global.L2::64B",
			    "'cp.async.ca.shared.global.L2::64B' requires PTX 7.4 or newer",
			    "7.3" );
			expect_lift_error( "cp.async.ca.shared.global [%r], [%rd], 8, 9;", "9",
			    "src-size must not exceed cp-size" );
			expect_lift_error( "cp.async.ca.shared.global [%r], [%rd], 8, %h;", "%h",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "cp.async.ca.shared.global [%r], [%r], 8;", "%r",
			    "expected a 64-bit address register" );
			expect_lift_error( "cp.async.ca.shared.global [%r], [%rd], 4, %p;", "%p",
			    "cp.async ignore-src requires PTX 7.5 or newer", "7.4" );
			expect_lift_error( "cp.async.ca.shared::cta.global [%r], [%rd], 4;",
			    "cp.async.ca.shared::cta.global",
			    "'cp.async.ca.shared::cta.global' requires PTX 7.8 or newer", "7.7" );
			expect_lift_error( "cp.async.wait_all;", "cp.async.wait_all",
			    "'cp.async.wait_all' requires sm_80 or newer", "9.5", "sm_75" );
			expect_lift_error( "cp.async.mbarrier.arrive.b32 [%rd];",
			    "cp.async.mbarrier.arrive.b32",
			    "'cp.async.mbarrier.arrive.b32' does not support type .b32" );
			expect_lift_error( "cp.async.mbarrier.arrive.b64 [%r];", "%r",
			    "expected a 64-bit address register" );
		}

		TEST( AsyncCopyLift, LowersCopiesWithZeroFillSources )
		{
			const auto lifted
			    = lift_body( "cp.async.ca.shared.global [%r], [%rd], 8, 3;\n"
			                 "@%p cp.async.cg.shared.global [%r], [%rd], 16, %p;\n"
			                 "cp.async.wait_group 2;\n"
			                 "cp.async.mbarrier.arrive.shared::cta.b64 [%rd];" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 4u );

			const auto& sized
			    = std::get<ir::async_copy>( kernel.statements[ 0 ].operation );
			EXPECT_EQ( sized.size, 8u );
			EXPECT_FALSE( sized.global_level );
			ASSERT_TRUE( sized.source_size );
			EXPECT_EQ(
			    kernel.expressions[ sized.source_size->index ].type, ir::width::b32 );
			EXPECT_FALSE( sized.ignore_source );

			const auto& ignored
			    = std::get<ir::async_copy>( kernel.statements[ 1 ].operation );
			ASSERT_TRUE( kernel.statements[ 1 ].guard );
			EXPECT_TRUE( ignored.global_level );
			ASSERT_TRUE( ignored.ignore_source );
			EXPECT_EQ( kernel.expressions[ ignored.ignore_source->index ].type,
			    ir::width::b1 );

			EXPECT_EQ( std::get<ir::async_copy_wait>( kernel.statements[ 2 ].operation )
			               .pending,
			    2u );
			const auto& arrive
			    = std::get<ir::async_copy_arrive>( kernel.statements[ 3 ].operation );
			EXPECT_EQ( arrive.space, ir::address_space::shared );
			EXPECT_FALSE( arrive.no_increment );
		}

		TEST( AsyncCopyRender, UsesPipelinePrimitives )
		{
			const auto output
			    = emit_body( "cp.async.ca.shared.global [%r], [%rd], 4;\n"
			                 "cp.async.ca.shared.global [%r], [%rd], 8, 3;\n"
			                 "cp.async.cg.shared.global [%r], [%rd], 16, %r;\n"
			                 "@%p cp.async.ca.shared.global [%r], [%rd], 4, %p;\n"
			                 "cp.async.commit_group;\n"
			                 "cp.async.wait_group 1;\n"
			                 "cp.async.wait_group 12;\n"
			                 "cp.async.wait_all;\n"
			                 "cp.async.mbarrier.arrive.b64 [%rd];\n"
			                 "cp.async.mbarrier.arrive.noinc.shared.b64 [%r];" );
			expect_contains( output, "#include <cuda_pipeline_primitives.h>" );
			expect_contains( output, "#include <cuda/ptx>" );
			expect_contains( output,
			    "__pipeline_memcpy_async(static_cast<void*>(__cvta_shared_to_"
			    "generic(" );
			expect_contains(
			    output, "static_cast<const void*>(__cvta_global_to_generic(" );
			expect_contains( output, ")), 4);" );
			expect_contains( output, ")), 8, 5);" );
			expect_contains( output, ")), 16, 16u - kd_r1);" );
			expect_contains( output, ")), 4, kd_r0 ? 4 : 0);" );
			expect_contains( output, "    __pipeline_commit();" );
			expect_contains( output, "    __pipeline_wait_prior(1);" );
			expect_contains( output, "    __pipeline_wait_prior(8);" );
			expect_contains(
			    output, "    __pipeline_commit(), __pipeline_wait_prior(0);" );
			expect_contains( output,
			    "__pipeline_arrive_on(reinterpret_cast<std::uint64_t*>(kd_r2));" );
			expect_contains( output,
			    "cuda::ptx::cp_async_mbarrier_arrive_noinc(static_cast<std::uint64_t*>("
			    "__cvta_shared_to_generic(" );
		}

		// CUDA has no API for 16-byte .ca copies, cache policies or prefetch sizes.
		TEST( AsyncCopyRender, SpellsHintedCopiesInAsm )
		{
			const auto output = emit_body(
			    "cp.async.ca.shared.global [%r], [%rd], 16;\n"
			    "cp.async.ca.shared::cta.global.L2::cache_hint.L2::128B [%r], [%rd], "
			    "8, %r, %rd;\n"
			    "cp.async.cg.shared.global.L2::256B [%r], [%rd], 16, %p;" );
			expect_contains( output,
			    "asm volatile(\"cp.async.ca.shared.global [%0], [%1], 16;\" : : " );
			expect_contains( output,
			    "asm volatile(\"cp.async.ca.shared::cta.global.L2::cache_hint.L2::128B "
			    "[%0], "
			    "[%1], 8, %2, %3;\" : : " );
			expect_contains( output,
			    "asm volatile(\"{\\n\\t.reg .pred p;\\n\\tsetp.ne.u32 p, %2, 0;\\n\\t"
			    "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, p;\\n\\t}\" : : " );
		}
	}
}
