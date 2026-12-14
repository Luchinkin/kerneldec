#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <variant>

namespace kerneldec
{
	namespace
	{
		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %a, %b; .reg .b64 %x; .reg .pred %p;\n"
			    + std::string( body ) + "\n}\n";
		}

		void expect_error( const diagnostic& error, const std::string& text,
		    std::string_view context, std::string_view token, std::string_view message )
		{
			EXPECT_EQ( error.message, message ) << text;
			const auto found = text.rfind( context );
			ASSERT_NE( found, std::string::npos );
			EXPECT_EQ( error.span.offset, found + context.find( token ) ) << text;
			EXPECT_EQ( error.span.length, token.size() ) << text;
		}

		void expect_parse_error( std::string_view body, std::string_view context,
		    std::string_view message, std::string_view token = {} )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_error( parsed.error(), text, context,
			    token.empty() ? context : token, message );
		}

		void expect_lift_error( const std::string& text, std::string_view context,
		    std::string_view message, std::string_view token = {} )
		{
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_error( lifted.error(), text, context,
			    token.empty() ? context : token, message );
		}

		std::string emit( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		TEST( Control, DecodesUniformBranchesAndReturns )
		{
			const auto parsed = ptx::parse_module( module_text(
			    "@%p bra.uni done;\nbra next;\nnext:\nret.uni;\ndone:\nret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			EXPECT_TRUE( std::get<ptx::branch>( instructions[ 0 ].operation ).uniform );
			EXPECT_FALSE(
			    std::get<ptx::branch>( instructions[ 1 ].operation ).uniform );
			EXPECT_TRUE(
			    std::get<ptx::return_instruction>( instructions[ 2 ].operation )
			        .uniform );
			EXPECT_FALSE(
			    std::get<ptx::return_instruction>( instructions[ 3 ].operation )
			        .uniform );
			const auto output
			    = emit( "@%p bra.uni done;\nbra next;\nnext:\nret.uni;\ndone:\nret;" );
			EXPECT_NE(
			    output.find( "    if (kd_r3) goto kd_l1;\n    goto kd_l0;\nkd_l0:;\n"
			                 "    return;\nkd_l1:;\n    return;\n" ),
			    std::string::npos )
			    << output;
			expect_parse_error(
			    "bra.wide done;\ndone: ret;", ".wide", "unsupported modifier '.wide'" );
			expect_parse_error(
			    "ret.uni.uni;", ".uni;", "unsupported modifier '.uni'", ".uni" );
		}

		TEST( Control, SwitchesOverBranchTargetLists )
		{
			const auto text = module_text( "ts: .branchtargets first, second, first;\n"
			                               "@%p brx.idx.uni %a, ts;\nbrx.idx %b, ts;\n"
			                               "first:\nret;\nsecond:\nret;" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& kernel = parsed->entries.front();
			ASSERT_EQ( kernel.branch_targets.size(), 1u );
			ASSERT_EQ( kernel.branch_targets[ 0 ].labels.size(), 3u );
			EXPECT_EQ( kernel.branch_targets[ 0 ].labels[ 1 ].id, ptx::label_id{ 1 } );
			EXPECT_EQ( kernel.branch_targets[ 0 ].labels[ 2 ].id, ptx::label_id{ 0 } );
			const auto& indexed
			    = std::get<ptx::indexed_branch>( kernel.instructions[ 0 ].operation );
			EXPECT_TRUE( indexed.uniform );
			EXPECT_EQ( indexed.index.id, ptx::register_id{ 0 } );
			EXPECT_EQ( indexed.table, 0u );
			const auto output = emit( "ts: .branchtargets first, second, first;\n"
			                          "@%p brx.idx.uni %a, ts;\nbrx.idx %b, ts;\n"
			                          "first:\nret;\nsecond:\nret;" );
			EXPECT_NE( output.find(
			               "    if (kd_r3) switch (kd_r0) { case 0u: goto kd_l0; case "
			               "1u: goto kd_l1; case 2u: goto kd_l0; default: break; };\n"
			               "    switch (kd_r1) {" ),
			    std::string::npos )
			    << output;
		}

		TEST( Control, RejectsMalformedIndexedBranches )
		{
			expect_parse_error( "brx %a, ts;", "brx", "expected .idx in 'brx'" );
			expect_parse_error(
			    "brx.idx %a, missing;\nret;", "missing", "undefined symbol 'missing'" );
			expect_parse_error( "brx.idx %a, done;\ndone: ret;", "done;",
			    "symbol has the wrong operand kind", "done" );
			expect_parse_error( "ts: .branchtargets nowhere;\nret;", "nowhere",
			    "undefined symbol 'nowhere'" );
			const auto narrow = module_text(
			    "ts: .branchtargets done;\nbrx.idx %x, ts;\ndone: ret;" );
			expect_lift_error( narrow, "%x, ts",
			    "expected a 32-bit integer or bit-size register", "%x" );
			const auto old
			    = module_text( "ts: .branchtargets done;\nbrx.idx %a, ts;\ndone: ret;",
			        "5.0", "sm_30" );
			expect_lift_error(
			    old, "brx.idx %a", "'brx.idx' requires PTX 6.0 or newer", "brx.idx" );
		}

		TEST( Control, EmitsValidatedPragmasAndKeepsTheMaskWithItsLoad )
		{
			const auto output = emit( ".pragma \"mma_throughput\";\n"
			                          ".pragma \"enable_smem_spilling\";\n"
			                          ".pragma \"frequency 18446744073709551615\";\n"
			                          ".pragma \"used_bytes_mask 7\";\n"
			                          "@%p ld.global.u32 %a, [%x];\n"
			                          "and.b32 %a, %a, 0xffffff;\n"
			                          "ld.global.u32 %b, [%x+4];\nret;" );
			EXPECT_NE( output.find( R"(asm volatile(".pragma \"mma_throughput\";");)" ),
			    std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find( R"(asm volatile(".pragma \"enable_smem_spilling\";");)" ),
			    std::string::npos )
			    << output;
			EXPECT_EQ( output.find( "frequency" ), std::string::npos ) << output;
			EXPECT_NE(
			    output.find(
			        R"(asm volatile(".pragma \"used_bytes_mask 0x7\"; ld.global.u32 %0, [%1];")" ),
			    std::string::npos )
			    << output;
			EXPECT_EQ(
			    output.find( "used_bytes_mask" ), output.rfind( "used_bytes_mask" ) );
		}

		TEST( Control, ChecksPragmaVersionsAndTargets )
		{
			expect_lift_error( module_text( ".pragma \"frequency 32\"; ret;", "8.8" ),
			    "\"frequency 32\"", "'frequency' requires PTX 9.0 or newer" );
			expect_lift_error( module_text( ".pragma \"mma_throughput\"; ret;", "9.2" ),
			    "\"mma_throughput\"", "'mma_throughput' requires PTX 9.3 or newer" );
			constexpr auto spilling = ".pragma \"enable_smem_spilling\"; ret;";
			expect_lift_error( module_text( spilling, "8.8" ),
			    "\"enable_smem_spilling\"",
			    "'enable_smem_spilling' requires PTX 9.0 or newer" );
			expect_lift_error( module_text( spilling, "9.0", "sm_70" ),
			    "\"enable_smem_spilling\"",
			    "'enable_smem_spilling' requires sm_75 or newer" );
			constexpr auto masked
			    = ".pragma \"used_bytes_mask 0x7\";\n"
			      "ld.global.u32 %a, [%x]; and.b32 %a, %a, 0xffffff; ret;";
			expect_lift_error( module_text( masked, "8.2" ), "\"used_bytes_mask 0x7\"",
			    "'used_bytes_mask' requires PTX 8.3 or newer" );
			expect_lift_error( module_text( masked, "8.3", "sm_35" ),
			    "\"used_bytes_mask 0x7\"",
			    "'used_bytes_mask' requires sm_50 or newer" );
		}

		TEST( Control, RejectsIncompatibleSharedMemorySpillingModes )
		{
			constexpr auto pragma = "\"enable_smem_spilling\"";
			constexpr auto whole_program
			    = "'enable_smem_spilling' requires whole-program compilation";
			const std::string header
			    = ".version 9.5\n.target sm_80\n.address_size 64\n";
			const std::string entry
			    = ".visible .entry kernel() { .pragma \"enable_smem_spilling\";\n";
			expect_lift_error(
			    header + ".extern .func outside();\n" + entry + "call outside; ret; }",
			    pragma, whole_program );
			expect_lift_error( header + ".func recurse() { call recurse; ret; }\n"
			        + entry + "call recurse; ret; }",
			    pragma, whole_program );
			expect_lift_error( header + ".extern .shared .align 4 .b8 dynamic[];\n"
			        + entry + "st.shared.u32 [dynamic], 1; ret; }",
			    pragma,
			    "'enable_smem_spilling' cannot be combined with dynamic shared "
			    "memory" );
			expect_lift_error( module_text( ".pragma \"enable_smem_spilling\";\n"
			                                "setmaxnreg.dec.sync.aligned.u32 64; ret;",
			                       "9.5", "sm_120a" ),
			    pragma, "'enable_smem_spilling' cannot be combined with setmaxnreg" );
		}

		TEST( Control, ReadsWarpSizeAsTheConstant32 )
		{
			const auto output
			    = emit( "mov.u32 %a, WARP_SZ;\nadd.u32 %b, %a, WARP_SZ;\nret;" );
			EXPECT_NE(
			    output.find( "    kd_r0 = std::uint32_t{32u};\n" ), std::string::npos )
			    << output;
			EXPECT_NE( output.find( "    kd_r1 = kd_r0 + std::uint32_t{32u};\n" ),
			    std::string::npos )
			    << output;
			expect_parse_error( "WARP_SZ: ret;", "WARP_SZ", "expected a label name" );
		}
	}
}
