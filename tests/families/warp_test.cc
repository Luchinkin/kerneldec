#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <cstddef>
#include <expected>
#include <iterator>
#include <string>
#include <string_view>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		// Variable indices: %p 0, %q 1, %rd 2, %r 3, %s 4, %x 5.
		constexpr std::string_view registers
		    = ".reg .pred %p, %q; .reg .b64 %rd; .reg .b32 %r, %s; .reg .b64 %x;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u64 ptr) {\n"
			    + std::string( registers ) + std::string( body ) + "\n}";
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

		std::string_view span_text( const std::string& text, source_span span )
		{
			return std::string_view( text ).substr( span.offset, span.length );
		}

		TEST( WarpDecode, DecodesOptionalDestinationsNegationAndThreadCounts )
		{
			const std::string_view body = "shfl.sync.up.b32 %r|%q, %s, 1, 0, -1;\n"
			                              "shfl.sync.idx.b32 %r|_, %s, %r, %s, %r;\n"
			                              "vote.sync.ballot.b32 %r, !%p, %s;\n"
			                              "match.all.sync.b64 _|%q, %x, %s;\n"
			                              "bar.cta.sync %r, 64;\n"
			                              "barrier.sync.aligned 3;\n"
			                              "fence.gpu;";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 7u );

			const auto& up = std::get<shuffle>( instructions[ 0 ].operation );
			EXPECT_EQ( up.mode, shuffle_mode::up );
			EXPECT_EQ( up.type, ( scalar_type{ type_class::bit, 32 } ) );
			ASSERT_TRUE( up.in_range );
			EXPECT_EQ( span_text( text, up.in_range->span ), "%q" );
			EXPECT_EQ( span_text( text, up.control.span ), "0" );
			EXPECT_EQ( span_text( text, up.member_mask.span ), "-1" );

			const auto& index = std::get<shuffle>( instructions[ 1 ].operation );
			EXPECT_EQ( index.mode, shuffle_mode::index );
			EXPECT_FALSE( index.in_range );

			const auto& ballot = std::get<vote>( instructions[ 2 ].operation );
			EXPECT_EQ( ballot.mode, vote_mode::ballot );
			EXPECT_TRUE( ballot.negated );
			EXPECT_EQ( span_text( text, ballot.predicate.span ), "%p" );

			const auto& match = std::get<match_sync>( instructions[ 3 ].operation );
			EXPECT_TRUE( match.all );
			EXPECT_FALSE( match.destination );
			ASSERT_TRUE( match.predicate );
			EXPECT_EQ( span_text( text, match.predicate->span ), "%q" );

			const auto& counted = std::get<barrier_sync>( instructions[ 4 ].operation );
			EXPECT_EQ( counted.spelling, barrier_spelling::bar );
			EXPECT_TRUE( counted.cta );
			EXPECT_TRUE( counted.aligned );
			ASSERT_TRUE( counted.thread_count );
			EXPECT_EQ( span_text( text, counted.thread_count->span ), "64" );

			const auto& aligned = std::get<barrier_sync>( instructions[ 5 ].operation );
			EXPECT_EQ( aligned.spelling, barrier_spelling::barrier );
			EXPECT_TRUE( aligned.aligned );
			EXPECT_FALSE( aligned.thread_count );

			const auto& fence = std::get<memory_fence>( instructions[ 6 ].operation );
			EXPECT_EQ( fence.semantics, fence_semantics::unqualified );
			EXPECT_EQ( fence.scope, fence_scope::gpu );
		}

		TEST( WarpDecode, LocatesUnsupportedModifiersAndSinks )
		{
			struct example
			{
				std::string_view body;
				std::string_view offending;
				std::string_view message;
			};
			constexpr example examples[]{
			    { "bar.arrive 0;", ";", "expected ','" },
			    { "bar.arrive.aligned 0, 32;", ".aligned",
			        "unsupported modifier '.aligned'" },
			    { "bar.red.u32 %r, 0, %p;", "bar.red.u32",
			        "expected barrier reduction in 'bar.red.u32'" },
			    { "bar.red.xor.pred %p, 0, %q;", ".xor",
			        "unsupported modifier '.xor'" },
			    { "bar.red.popc.u32 %r, 0, 1;", "1", "expected a predicate register" },
			    { "elect.sync %r, -1;", "%r", "expected a '|' predicate destination" },
			    { "elect.sync %r|_, -1;", "_", "sink symbol '_' is not allowed here" },
			    { "elect.any %r|%p, -1;", ".any", "unsupported modifier '.any'" },
			    { "griddepcontrol;", "griddepcontrol",
			        "expected griddepcontrol action in 'griddepcontrol'" },
			    { "griddepcontrol.wait.launch_dependents;", ".launch_dependents",
			        "unsupported modifier '.launch_dependents'" },
			    { "bar.sync.aligned 0;", ".aligned",
			        "unsupported modifier '.aligned'" },
			    { "bar.warp.sync.aligned -1;", ".aligned",
			        "unsupported modifier '.aligned'" },
			    { "membar;", "membar", "expected membar level in 'membar'" },
			    { "fence.sc.acq_rel.gpu;", ".acq_rel",
			        "unsupported modifier '.acq_rel'" },
			    { "shfl.sync.b32 %r, %s, 1, 0, -1;", "shfl.sync.b32",
			        "expected shuffle mode in 'shfl.sync.b32'" },
			    { "shfl.sync.idx.b32 _|%p, %s, 1, 0, -1;", "_",
			        "sink symbol '_' is not allowed here" },
			    { "vote.sync.ballot.b32 _, %p, -1;", "_",
			        "sink symbol '_' is not allowed here" },
			    { "redux.sync.add.abs.u32 %r, %s, -1;", ".abs",
			        "unsupported modifier '.abs'" },
			    { "membar.proxy.global;", ".global", "unsupported modifier '.global'" },
			    { "fence.proxy.alias.acquire.gpu;", ".gpu",
			        "unsupported modifier '.gpu'" },
			    { "fence.proxy.bogus;", ".bogus", "unsupported modifier '.bogus'" },
			    { "fence.acquire.sync_restrict::shared::cta.cluster;",
			        ".sync_restrict::shared::cta",
			        "unsupported modifier '.sync_restrict::shared::cta'" },
			    { "fence.release.sync_restrict::shared::cluster.cluster;",
			        ".sync_restrict::shared::cluster",
			        "unsupported modifier '.sync_restrict::shared::cluster'" },
			    { "fence.proxy.async::generic.acquire.sync_restrict::shared::cta."
			      "cluster;",
			        ".sync_restrict::shared::cta",
			        "unsupported modifier '.sync_restrict::shared::cta'" },
			    { "fence.proxy.async::generic.release.sync_restrict::shared::cluster::"
			      "read."
			      "cta;",
			        ".cta", "unsupported modifier '.cta'" },
			    { "fence.mbarrier_init.acquire.cluster;", ".acquire",
			        "unsupported modifier '.acquire'" },
			    { "fence.alias.sync_restrict::read.release.gpu;", ".gpu",
			        "unsupported modifier '.gpu'" },
			    { "fence.proxy.generic::fabric.release.sys;", ".release",
			        "unsupported modifier '.release'" },
			    { "fence.sc.release.gpu;", ".release",
			        "unsupported modifier '.release'" },
			    { "pmevent.mask.all 1;", ".all", "unsupported modifier '.all'" },
			    { "setmaxnreg.inc.aligned.u32 64;", ".aligned",
			        "unsupported modifier '.aligned'" },
			    { "setmaxnreg.inc.sync.u32 64;", "setmaxnreg.inc.sync.u32",
			        "expected '.aligned' in 'setmaxnreg.inc.sync.u32'" },
			    { "mbarrier.check_layout.layout::v2.b64 %p, [%rd];", ".layout::v2",
			        "unsupported modifier '.layout::v2'" },
			    { "match.any.sync.b32 _, %s, -1;", "_",
			        "sink symbol '_' is not allowed here" },
			    { "match.all.sync.b32 _|_, %s, -1;", "_",
			        "at most one destination of 'match.all' may be the sink symbol "
			        "'_'" },
			    { "match.sync.any.b32 %r, %s, -1;", ".sync",
			        "unsupported modifier '.sync'" },
			    { "trap.x;", ".x", "unsupported modifier '.x'" },
			    { "exit.sync;", ".sync", "unsupported modifier '.sync'" },
			};
			for ( const auto& item : examples )
			{
				expect_parse_error( item.body, item.offending, item.message );
			}
		}

		TEST( WarpLift, EnforcesTypeTables )
		{
			constexpr std::string_view cases[]{ "redux.sync.min.b32 %r, %s, -1;",
			    "redux.sync.add.b32 %r, %s, -1;", "redux.sync.and.u32 %r, %s, -1;",
			    "redux.sync.add.f32 %r, %s, -1;", "redux.sync.min.abs.u32 %r, %s, -1;",
			    "redux.sync.max.NaN.s32 %r, %s, -1;", "vote.sync.all.b32 %r, %p, -1;",
			    "setmaxnreg.dec.sync.aligned.s32 64;",
			    "vote.sync.ballot.pred %p, %q, -1;",
			    "shfl.sync.idx.b64 %x, %x, 1, 0x1f, -1;",
			    "shfl.sync.down.u32 %r, %s, 1, 0x1f, -1;",
			    "match.any.sync.u32 %r, %s, -1;", "activemask.u32 %r;",
			    "nanosleep.s32 %r;" };
			for ( const auto body : cases )
			{
				const auto opcode = body.substr( 0, body.find( ' ' ) );
				const auto type = opcode.substr( opcode.rfind( '.' ) );
				expect_lift_error( body, opcode,
				    "'" + std::string( opcode ) + "' does not support type "
				        + std::string( type ) );
			}
		}

		TEST( WarpLift, ChecksOperandWidthsAndBarrierImmediates )
		{
			expect_lift_error(
			    "bar.sync 16;", "16", "barrier number must be in the range 0..15" );
			expect_lift_error(
			    "barrier.sync -1;", "-1", "barrier number must be in the range 0..15" );
			expect_lift_error( "bar.sync 1, 33;", "33",
			    "barrier thread count must be a multiple of the warp size" );
			expect_lift_error( "bar.sync %rd;", "%rd",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "shfl.sync.idx.b32 %r, %s, 1, 0x1f, %x;", "%x",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "match.any.sync.b64 %rd, %x, -1;", "%rd",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error(
			    "vote.sync.ballot.b32 %r, %r, -1;", "%r", "expected a .pred register" );
			expect_lift_error( "match.all.sync.b32 %r|%s, %r, -1;", "%s",
			    "expected a .pred register" );
			expect_lift_error( "bar.warp.sync 1.0;", "1.0",
			    "floating-point literals require a floating-point or bit-size "
			    "instruction "
			    "type" );
			EXPECT_TRUE(
			    lift_body( "bar.sync 15, 0; shfl.sync.idx.b32 %r, 0f3f800000, 1, "
			               "0x1f, -1;" ) );
		}

		TEST( WarpLift, AppliesVersionAndTargetNotes )
		{
			EXPECT_TRUE(
			    lift_body( "bar.sync 0; membar.gl; exit; trap;", "2.3", "sm_10" ) );
			expect_lift_error( "bar.sync %r;", "bar.sync",
			    "'bar.sync' requires sm_20 or newer", "2.3", "sm_10" );
			expect_lift_error( "bar.sync 1, 32;", "bar.sync",
			    "'bar.sync' requires sm_20 or newer", "2.3", "sm_10" );
			expect_lift_error( "membar.sys;", "membar.sys",
			    "'membar.sys' requires sm_20 or newer", "2.3", "sm_10" );
			expect_lift_error(
			    "brkpt;", "brkpt", "'brkpt' requires sm_11 or newer", "2.3", "sm_10" );
			expect_lift_error( "barrier.sync 0;", "barrier.sync",
			    "'barrier.sync' requires PTX 6.0 or newer", "5.0", "sm_30" );
			expect_lift_error( "barrier.sync 0;", "barrier.sync",
			    "'barrier.sync' requires sm_30 or newer", "6.0", "sm_20" );
			expect_lift_error( "bar.cta.sync 0;", "bar.cta.sync",
			    "'bar.cta.sync' requires PTX 7.8 or newer", "7.7", "sm_80" );
			expect_lift_error( "fence.sc.gpu;", "fence.sc.gpu",
			    "'fence.sc.gpu' requires sm_70 or newer", "6.0", "sm_62" );
			expect_lift_error( "shfl.sync.up.b32 %r, %s, 1, 0, -1;", "shfl.sync.up.b32",
			    "'shfl.sync.up.b32' requires PTX 6.0 or newer", "5.0", "sm_30" );
			expect_lift_error( "activemask.b32 %r;", "activemask.b32",
			    "'activemask.b32' requires PTX 6.2 or newer", "6.1", "sm_70" );
			expect_lift_error( "nanosleep.u32 %r;", "nanosleep.u32",
			    "'nanosleep.u32' requires sm_70 or newer", "6.3", "sm_62" );
			expect_lift_error( "match.any.sync.b32 %r, %s, -1;", "match.any.sync.b32",
			    "'match.any.sync.b32' requires sm_70 or newer", "6.0", "sm_62" );
			expect_lift_error( "redux.sync.add.u32 %r, %s, -1;", "redux.sync.add.u32",
			    "'redux.sync.add.u32' requires sm_80 or newer", "7.0", "sm_75" );
		}

		TEST( WarpLift, LowersToStatementsKeepingGuards )
		{
			const auto lifted = lift_body( "@%p shfl.sync.up.b32 %r|%q, %s, 1, 0, -1;\n"
			                               "vote.sync.all.pred %q, !%p, %s;\n"
			                               "match.all.sync.b32 %r, %s, %s;\n"
			                               "redux.sync.min.s32 %r, %s, -1;\n"
			                               "@!%q exit;\n"
			                               "membar.gl;\n"
			                               "fence.cta;\n"
			                               "bar.sync 0;\n"
			                               "barrier.sync %r, %s;" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 9u );

			const auto& guarded = kernel.statements[ 0 ];
			ASSERT_TRUE( guarded.guard );
			EXPECT_EQ( guarded.guard->predicate.index, 0u );
			const auto& shuffle = std::get<ir::warp_shuffle>( guarded.operation );
			EXPECT_EQ( shuffle.mode, ir::shuffle_mode::up );
			EXPECT_EQ( shuffle.destination.index, 3u );
			ASSERT_TRUE( shuffle.in_range );
			EXPECT_EQ( shuffle.in_range->index, 1u );
			EXPECT_EQ( std::get<ir::constant>(
			               kernel.expressions[ shuffle.mask.index ].operation )
			               .value,
			    0xffffffffu );

			const auto& vote
			    = std::get<ir::warp_vote>( kernel.statements[ 1 ].operation );
			EXPECT_EQ( vote.mode, ir::vote_mode::all );
			EXPECT_TRUE( std::holds_alternative<ir::bitwise_not>(
			    kernel.expressions[ vote.predicate.index ].operation ) );

			const auto& match
			    = std::get<ir::warp_match>( kernel.statements[ 2 ].operation );
			EXPECT_TRUE( match.all );
			EXPECT_TRUE( match.destination );
			EXPECT_FALSE( match.all_equal );

			EXPECT_EQ(
			    std::get<ir::warp_reduce>( kernel.statements[ 3 ].operation ).operation,
			    ir::warp_reduction::signed_minimum );

			ASSERT_TRUE( kernel.statements[ 4 ].guard );
			EXPECT_TRUE( kernel.statements[ 4 ].guard->negated );
			EXPECT_TRUE( std::holds_alternative<ir::return_statement>(
			    kernel.statements[ 4 ].operation ) );

			const auto& membar
			    = std::get<ir::memory_fence>( kernel.statements[ 5 ].operation );
			EXPECT_EQ( membar.order, ir::fence_order::sequentially_consistent );
			EXPECT_EQ( membar.scope, ir::fence_scope::device );
			const auto& fence
			    = std::get<ir::memory_fence>( kernel.statements[ 6 ].operation );
			EXPECT_EQ( fence.order, ir::fence_order::acquire_release );
			EXPECT_EQ( fence.scope, ir::fence_scope::block );

			EXPECT_TRUE(
			    std::get<ir::barrier>( kernel.statements[ 7 ].operation ).aligned );
			const auto& named
			    = std::get<ir::barrier>( kernel.statements[ 8 ].operation );
			EXPECT_FALSE( named.aligned );
			EXPECT_TRUE( named.count );
		}

		TEST( WarpRender, UsesBarrierFenceAndControlIntrinsics )
		{
			const auto output = emit_body( "bar.sync 0;\n"
			                               "barrier.sync 0;\n"
			                               "barrier.sync.aligned %r;\n"
			                               "bar.sync 1, 64;\n"
			                               "bar.warp.sync -1;\n"
			                               "membar.cta;\n"
			                               "fence.sc.gpu;\n"
			                               "membar.sys;\n"
			                               "fence.acq_rel.cta;\n"
			                               "fence.gpu;\n"
			                               "fence.acq_rel.sys;\n"
			                               "@%p trap;\n"
			                               "brkpt;\n"
			                               "nanosleep.u32 42;\n"
			                               "@!%p exit;" );
			for ( const auto* expected :
			    { "    __syncthreads();\n", "    __barrier_sync(std::uint32_t{0u});\n",
			        "    __barrier_sync(kd_r3);\n",
			        "    __barrier_sync_count(std::uint32_t{1u}, "
			        "std::uint32_t{64u});\n",
			        "    __syncwarp(std::uint32_t{4294967295u});\n",
			        "    __threadfence_block();\n", "    __threadfence();\n",
			        "    __threadfence_system();\n",
			        "    __nv_atomic_thread_fence(__NV_ATOMIC_ACQ_REL, "
			        "__NV_THREAD_SCOPE_BLOCK);\n",
			        "    __nv_atomic_thread_fence(__NV_ATOMIC_ACQ_REL, "
			        "__NV_THREAD_SCOPE_DEVICE);\n",
			        "    __nv_atomic_thread_fence(__NV_ATOMIC_ACQ_REL, "
			        "__NV_THREAD_SCOPE_SYSTEM);\n",
			        "    if (kd_r0) __trap();\n", "    __brkpt();\n",
			        "    __nanosleep(std::uint32_t{42u});\n",
			        "    if (!kd_r0) return;\n" } )
			{
				expect_contains( output, expected );
			}
		}

		TEST( WarpRender, MapsCanonicalShufflesToIntrinsics )
		{
			const auto output
			    = emit_body( "shfl.sync.down.b32 %r, %s, 1, 0x1f, -1;\n"
			                 "shfl.sync.up.b32 %r, %s, %r, 0x1800, %s;\n"
			                 "shfl.sync.bfly.b32 %r, %s, 33, 0x181f, -1;\n"
			                 "shfl.sync.idx.b32 %r, %s, %r, 0x1f1f, %s;" );
			expect_contains( output,
			    "kd_r3 = __shfl_down_sync(std::uint32_t{4294967295u}, kd_r4, "
			    "std::uint32_t{1u});" );
			expect_contains(
			    output, "kd_r3 = __shfl_up_sync(kd_r4, kd_r4, kd_r3, 8);" );
			expect_contains( output,
			    "kd_r3 = __shfl_xor_sync(std::uint32_t{4294967295u}, kd_r4, 1, 8);" );
			expect_contains( output,
			    "kd_r3 = __shfl_sync(kd_r4, kd_r4, static_cast<int>(kd_r3 & 31u), "
			    "1);" );
			EXPECT_EQ( output.find( "kd_shfl_" ), std::string::npos );
		}

		TEST( WarpRender, UsesExactHelpersForOtherShuffleControls )
		{
			const auto output
			    = emit_body( "shfl.sync.up.b32 %r, %s, 1, 0x1f, -1;\n"
			                 "shfl.sync.idx.b32 %r|%q, %s, %r, 0x1f, %s;\n"
			                 "shfl.sync.down.b32 %r, %s, %r, %s, %s;" );
			expect_contains( output,
			    "kd_r3 = kd_shfl_up(std::uint32_t{4294967295u}, kd_r4, "
			    "std::uint32_t{1u}, "
			    "std::uint32_t{31u}, kd_laneid(), nullptr);" );
			expect_contains( output,
			    "kd_r3 = kd_shfl_idx(kd_r4, kd_r4, kd_r3, std::uint32_t{31u}, "
			    "kd_laneid(), "
			    "&kd_r1);" );
			expect_contains( output,
			    "kd_r3 = kd_shfl_down(kd_r4, kd_r4, kd_r3, kd_r4, kd_laneid(), "
			    "nullptr);" );
			expect_contains(
			    output, "    const bool valid = lane >= offset + bound;\n" );
			expect_contains( output,
			    "    const std::uint32_t source = (lane & segment) | (offset & "
			    "~segment);\n" );
			EXPECT_EQ( output.find( "kd_shfl_bfly" ), std::string::npos );
		}

		TEST( WarpRender, SpellsVotesReductionsAndMatches )
		{
			const auto output = emit_body( "vote.sync.all.pred %q, !%p, %s;\n"
			                               "vote.sync.uni.pred %q, %p, -1;\n"
			                               "vote.sync.ballot.b32 %r, %p, %s;\n"
			                               "activemask.b32 %r;\n"
			                               "redux.sync.add.s32 %r, %s, %s;\n"
			                               "redux.sync.max.s32 %r, %s, %s;\n"
			                               "redux.sync.min.u32 %r, %s, %s;\n"
			                               "redux.sync.xor.b32 %r, %s, %s;\n"
			                               "match.any.sync.b64 %r, %x, %s;\n"
			                               "@%p match.all.sync.b32 %r|%q, %s, %s;\n"
			                               "match.all.sync.b64 _|%q, %x, %s;" );
			for ( const auto* expected :
			    { "kd_r1 = __all_sync(kd_r4, !kd_r0) != 0;",
			        "kd_r1 = __uni_sync(std::uint32_t{4294967295u}, kd_r0) != 0;",
			        "kd_r3 = __ballot_sync(kd_r4, kd_r0);", "kd_r3 = __activemask();",
			        "kd_r3 = __reduce_add_sync(kd_r4, kd_r4);",
			        "kd_r3 = static_cast<std::uint32_t>(__reduce_max_sync(kd_r4, "
			        "kd_warp_signed32(kd_r4)));",
			        "kd_r3 = __reduce_min_sync(kd_r4, kd_r4);",
			        "kd_r3 = __reduce_xor_sync(kd_r4, kd_r4);",
			        "kd_r3 = __match_any_sync(kd_r4, static_cast<unsigned long "
			        "long>(kd_r5));",
			        "if (kd_r0) { int kd_matched{}; kd_r3 = __match_all_sync(kd_r4, "
			        "kd_r4, "
			        "&kd_matched); kd_r1 = kd_matched != 0; };",
			        "{ int kd_matched{}; static_cast<void>(__match_all_sync(kd_r4, "
			        "static_cast<unsigned long long>(kd_r5), &kd_matched)); kd_r1 = "
			        "kd_matched != 0; };",
			        "static __device__ inline int kd_warp_signed32(std::uint32_t x)" } )
			{
				expect_contains( output, expected );
			}
		}

		std::string emit_at(
		    std::string_view body, std::string_view version, std::string_view target )
		{
			const auto lifted = lift_body( body, version, target );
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

		TEST( WarpDecode, DecodesArrivalsReductionsElectionsAndGridControl )
		{
			const std::string_view body
			    = "bar.cta.arrive %r, 64;\n"
			      "barrier.arrive.aligned 1, %s;\n"
			      "bar.red.popc.u32 %r, 0, !%p;\n"
			      "barrier.cta.red.and.aligned.pred %q, 0, 64, %p;\n"
			      "elect.sync _|%q, %s;\n"
			      "griddepcontrol.wait;";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 6u );

			const auto& arrive
			    = std::get<barrier_arrive>( instructions[ 0 ].operation );
			EXPECT_EQ( arrive.spelling, barrier_spelling::bar );
			EXPECT_TRUE( arrive.cta );
			EXPECT_TRUE( arrive.aligned );
			EXPECT_EQ( span_text( text, arrive.thread_count.span ), "64" );
			const auto& named = std::get<barrier_arrive>( instructions[ 1 ].operation );
			EXPECT_EQ( named.spelling, barrier_spelling::barrier );
			EXPECT_TRUE( named.aligned );
			EXPECT_FALSE( named.cta );

			const auto& count = std::get<barrier_reduce>( instructions[ 2 ].operation );
			EXPECT_EQ( count.operation, barrier_reduction::population_count );
			EXPECT_EQ(
			    count.type, ( scalar_type{ type_class::unsigned_integer, 32 } ) );
			EXPECT_TRUE( count.negated );
			EXPECT_FALSE( count.thread_count );
			EXPECT_EQ( span_text( text, count.predicate.span ), "%p" );
			const auto& all = std::get<barrier_reduce>( instructions[ 3 ].operation );
			EXPECT_EQ( all.operation, barrier_reduction::all );
			EXPECT_TRUE( all.aligned );
			EXPECT_FALSE( all.negated );
			ASSERT_TRUE( all.thread_count );
			EXPECT_EQ( span_text( text, all.thread_count->span ), "64" );

			const auto& elect = std::get<elect_sync>( instructions[ 4 ].operation );
			EXPECT_FALSE( elect.destination );
			EXPECT_EQ( span_text( text, elect.elected.span ), "%q" );
			EXPECT_TRUE(
			    std::get<grid_dependency_control>( instructions[ 5 ].operation ).wait );
		}

		TEST( WarpLift, ChecksArrivalsReductionsAndElectionOperands )
		{
			expect_lift_error( "bar.arrive 16, 32;", "16",
			    "barrier number must be in the range 0..15" );
			expect_lift_error( "bar.arrive 1, 0;", "0",
			    "barrier thread count must be a non-zero multiple of the warp size" );
			expect_lift_error( "barrier.arrive 1, 48;", "48",
			    "barrier thread count must be a non-zero multiple of the warp size" );
			expect_lift_error( "bar.red.popc.u32 %r, 16, %p;", "16",
			    "barrier number must be in the range 0..15" );
			expect_lift_error( "barrier.red.or.pred %q, 3, 48, %p;", "48",
			    "barrier thread count must be a multiple of the warp size" );
			EXPECT_TRUE(
			    lift_body( "bar.red.popc.u32 %r, 1, %p; bar.red.or.pred %q, %r, %p; "
			               "bar.red.and.pred %q, 0, 64, %p;" ) );
			expect_lift_error( "bar.red.popc.u32 %q, 0, %p;", "%q",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error(
			    "bar.red.and.pred %r, 0, %p;", "%r", "expected a .pred register" );
			expect_lift_error(
			    "bar.red.or.pred %q, 0, %r;", "%r", "expected a .pred register" );
			expect_lift_error( "bar.red.popc.b32 %r, 0, %p;", "bar.red.popc.b32",
			    "'bar.red.popc.b32' does not support type .b32" );
			expect_lift_error( "elect.sync %rd|%p, -1;", "%rd",
			    "expected a 32-bit integer or bit-size register", "9.5", "sm_90" );
			expect_lift_error( "elect.sync %r|%p, %rd;", "%rd",
			    "expected a 32-bit integer or bit-size register", "9.5", "sm_90" );
		}

		TEST( WarpLift, AppliesArrivalReductionElectionAndGridNotes )
		{
			expect_lift_error( "bar.arrive 0, 32;", "bar.arrive",
			    "'bar.arrive' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "bar.red.popc.u32 %r, 0, %p;", "bar.red.popc.u32",
			    "'bar.red.popc.u32' requires sm_20 or newer", "2.3", "sm_13" );
			expect_lift_error( "bar.cta.arrive 0, 32;", "bar.cta.arrive",
			    "'bar.cta.arrive' requires PTX 7.8 or newer", "7.7", "sm_80" );
			expect_lift_error( "barrier.arrive 0, 32;", "barrier.arrive",
			    "'barrier.arrive' requires PTX 6.0 or newer", "5.0", "sm_30" );
			expect_lift_error( "barrier.red.or.aligned.pred %q, 0, %p;",
			    "barrier.red.or.aligned.pred",
			    "'barrier.red.or.aligned.pred' requires sm_30 or newer", "6.0",
			    "sm_20" );
			expect_lift_error( "barrier.cta.red.popc.aligned.u32 %r, 0, %p;",
			    "barrier.cta.red.popc.aligned.u32",
			    "'barrier.cta.red.popc.aligned.u32' requires PTX 7.8 or newer", "7.7",
			    "sm_80" );
			expect_lift_error( "elect.sync %r|%p, -1;", "elect.sync",
			    "'elect.sync' requires sm_90 or newer" );
			expect_lift_error( "elect.sync _|%p, -1;", "elect.sync",
			    "'elect.sync' requires PTX 8.0 or newer", "7.8", "sm_90" );
			expect_lift_error( "griddepcontrol.wait;", "griddepcontrol.wait",
			    "'griddepcontrol.wait' requires sm_90 or newer" );
			expect_lift_error( "griddepcontrol.launch_dependents;",
			    "griddepcontrol.launch_dependents",
			    "'griddepcontrol.launch_dependents' requires sm_90 or newer", "7.8",
			    "sm_89" );
			EXPECT_TRUE( lift_body(
			    "bar.arrive %r, %s; bar.red.or.pred %q, 0, %p;", "2.3", "sm_20" ) );
			EXPECT_TRUE(
			    lift_body( "elect.sync %r|%p, %s; griddepcontrol.launch_dependents;",
			        "8.0", "sm_90" ) );
		}

		TEST( WarpLift, LowersArrivalsReductionsElectionsAndGridControl )
		{
			const auto lifted = lift_body( "barrier.cta.arrive %r, 96;\n"
			                               "@%p bar.red.popc.u32 %r, 0, !%q;\n"
			                               "barrier.red.or.aligned.pred %q, 0, %p;\n"
			                               "elect.sync %r|%q, %s;\n"
			                               "elect.sync _|%p, -1;\n"
			                               "griddepcontrol.launch_dependents;",
			    "9.5", "sm_90" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 6u );

			const auto& arrive
			    = std::get<ir::barrier_arrive>( kernel.statements[ 0 ].operation );
			EXPECT_FALSE( arrive.aligned );
			EXPECT_EQ( std::get<ir::constant>(
			               kernel.expressions[ arrive.count.index ].operation )
			               .value,
			    96u );

			ASSERT_TRUE( kernel.statements[ 1 ].guard );
			const auto& count
			    = std::get<ir::barrier_reduce>( kernel.statements[ 1 ].operation );
			EXPECT_EQ( count.operation, ir::barrier_reduction::population_count );
			EXPECT_EQ( count.destination.index, 3u );
			EXPECT_TRUE( std::holds_alternative<ir::bitwise_not>(
			    kernel.expressions[ count.predicate.index ].operation ) );
			const auto& any
			    = std::get<ir::barrier_reduce>( kernel.statements[ 2 ].operation );
			EXPECT_EQ( any.operation, ir::barrier_reduction::any );
			EXPECT_EQ( any.destination.index, 1u );

			const auto& elect
			    = std::get<ir::warp_elect>( kernel.statements[ 3 ].operation );
			ASSERT_TRUE( elect.destination );
			EXPECT_EQ( elect.destination->index, 3u );
			EXPECT_EQ( elect.elected.index, 1u );
			EXPECT_FALSE( std::get<ir::warp_elect>( kernel.statements[ 4 ].operation )
			        .destination );
			EXPECT_FALSE(
			    std::get<ir::grid_dependency>( kernel.statements[ 5 ].operation )
			        .wait );
		}

		TEST( WarpRender, SpellsArrivalsReductionsElectionsAndGridControl )
		{
			const auto output = emit_at( "bar.arrive 1, 64;\n"
			                             "barrier.cta.arrive %r, %s;\n"
			                             "bar.red.popc.u32 %r, 0, %p;\n"
			                             "@%q bar.cta.red.and.pred %q, 0, !%p;\n"
			                             "barrier.red.or.aligned.pred %p, 0, %q;\n"
			                             "elect.sync %r|%p, %s;\n"
			                             "elect.sync _|%q, -1;\n"
			                             "griddepcontrol.wait;\n"
			                             "griddepcontrol.launch_dependents;",
			    "9.5", "sm_90" );
			for ( const auto* expected :
			    { "    asm volatile(\"barrier.arrive.aligned %0, %1;\" :: "
			      "\"r\"(std::uint32_t{1u}), \"r\"(std::uint32_t{64u}) : "
			      "\"memory\");\n",
			        "    asm volatile(\"barrier.arrive %0, %1;\" :: \"r\"(kd_r3), "
			        "\"r\"(kd_r4) : \"memory\");\n",
			        "    kd_r3 = "
			        "static_cast<std::uint32_t>(__syncthreads_count(kd_r0));\n",
			        "    if (kd_r1) kd_r1 = __syncthreads_and(!kd_r0) != 0;\n",
			        "    kd_r0 = __syncthreads_or(kd_r1) != 0;\n",
			        "\n#include <cuda/ptx>\n",
			        "    { const bool kd_elected = cuda::ptx::elect_sync(kd_r4); kd_r0 "
			        "= "
			        "kd_elected; kd_r3 = "
			        "static_cast<std::uint32_t>(__ffs(__ballot_sync(kd_r4, "
			        "kd_elected)) - 1); };\n",
			        "    { const bool kd_elected = "
			        "cuda::ptx::elect_sync(std::uint32_t{4294967295u}); kd_r1 = "
			        "kd_elected; "
			        "};\n",
			        "    cudaGridDependencySynchronize();\n",
			        "    cudaTriggerProgrammaticLaunchCompletion();\n" } )
			{
				expect_contains( output, expected );
			}
			EXPECT_EQ( emit_body( "bar.arrive 0, 32;" ).find( "cuda/ptx" ),
			    std::string::npos );
		}

		TEST( WarpDecode, DecodesSpecialFencesEventsRegisterLimitsAndLayouts )
		{
			const std::string_view body
			    = "fence.proxy.alias;\n"
			      "fence.proxy.alias.release.sys;\n"
			      "membar.proxy.async;\n"
			      "fence.mbarrier_init.release.cluster;\n"
			      "fence.proxy.async::generic.release.sync_restrict::shared::cluster::"
			      "read."
			      "cluster;\n"
			      "fence.proxy.fabric::generic.alias.acquire.sys;\n"
			      "fence.alias.sync_restrict::read.release.sys;\n"
			      "fence.release.cluster;\n"
			      "pmevent.mask 0xff;\n"
			      "setmaxnreg.inc.sync.aligned.u32 96;\n"
			      "mbarrier.check_layout.layout::v1.shared::cta.b64 %p, [%r];\n"
			      "redux.sync.max.abs.NaN.f32 %r, %s, -1;\n"
			      "barrier.cta.red.or.pred %q, 2, 64, !%p;";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 13u );
			constexpr special_fence_kind kinds[]{ special_fence_kind::proxy_alias,
			    special_fence_kind::proxy_alias_release,
			    special_fence_kind::membar_proxy_async,
			    special_fence_kind::mbarrier_init,
			    special_fence_kind::async_generic_release_shared_cluster_read,
			    special_fence_kind::fabric_generic_acquire,
			    special_fence_kind::alias_read_release };
			for ( std::size_t index = 0; index < std::size( kinds ); ++index )
			{
				EXPECT_EQ(
				    std::get<special_fence>( instructions[ index ].operation ).kind,
				    kinds[ index ] );
			}
			const auto& fence = std::get<memory_fence>( instructions[ 7 ].operation );
			EXPECT_EQ( fence.semantics, fence_semantics::release );
			EXPECT_EQ( fence.scope, fence_scope::cluster );
			const auto& event
			    = std::get<performance_event>( instructions[ 8 ].operation );
			EXPECT_TRUE( event.mask );
			EXPECT_EQ( span_text( text, event.value.span ), "0xff" );
			const auto& limit = std::get<register_limit>( instructions[ 9 ].operation );
			EXPECT_TRUE( limit.increase );
			EXPECT_EQ( span_text( text, limit.count.span ), "96" );
			const auto& layout
			    = std::get<mbarrier_layout_check>( instructions[ 10 ].operation );
			EXPECT_TRUE( layout.v1 );
			EXPECT_EQ( layout.space, memory_space::shared );
			EXPECT_EQ( span_text( text, layout.destination.span ), "%p" );
			const auto& reduce = std::get<reduce_sync>( instructions[ 11 ].operation );
			EXPECT_EQ( reduce.operation, warp_reduction::maximum );
			EXPECT_TRUE( reduce.absolute );
			EXPECT_TRUE( reduce.nan );
			EXPECT_EQ( reduce.type, ( scalar_type{ type_class::floating_point, 32 } ) );
			const auto& unaligned
			    = std::get<barrier_reduce>( instructions[ 12 ].operation );
			EXPECT_FALSE( unaligned.aligned );
			EXPECT_TRUE( unaligned.cta );
			EXPECT_TRUE( unaligned.negated );
			ASSERT_TRUE( unaligned.thread_count );
			EXPECT_EQ( span_text( text, unaligned.thread_count->span ), "64" );
		}

		TEST( WarpLift, AppliesSpecialFenceEventAndRegisterLimitNotes )
		{
			expect_lift_error( "fence.proxy.alias;", "fence.proxy.alias",
			    "'fence.proxy.alias' requires PTX 7.5 or newer", "7.4", "sm_80" );
			expect_lift_error( "fence.proxy.alias;", "fence.proxy.alias",
			    "'fence.proxy.alias' requires sm_70 or newer", "7.5", "sm_60" );
			EXPECT_TRUE( lift_body( "membar.proxy.alias;", "7.5", "sm_60" ) );
			expect_lift_error( "membar.proxy.async;", "membar.proxy.async",
			    "'membar.proxy.async' requires sm_90 or newer", "8.0", "sm_80" );
			expect_lift_error( "fence.acquire.gpu;", "fence.acquire.gpu",
			    "'fence.acquire.gpu' requires PTX 8.6 or newer", "8.5", "sm_90" );
			expect_lift_error( "fence.release.cluster;", "fence.release.cluster",
			    "'fence.release.cluster' requires sm_90 or newer", "8.6", "sm_80" );
			expect_lift_error( "fence.mbarrier_init.release.cluster;",
			    "fence.mbarrier_init.release.cluster",
			    "'fence.mbarrier_init.release.cluster' requires sm_90 or newer", "8.0",
			    "sm_89" );
			expect_lift_error( "fence.proxy.alias.acquire.sys;",
			    "fence.proxy.alias.acquire.sys",
			    "'fence.proxy.alias.acquire.sys' requires PTX 9.4 or newer", "9.3",
			    "sm_90" );
			expect_lift_error( "fence.alias.sync_restrict::read.release.sys;",
			    "fence.alias.sync_restrict::read.release.sys",
			    "'fence.alias.sync_restrict::read.release.sys' requires PTX 9.5 or "
			    "newer",
			    "9.4", "sm_90" );
			expect_lift_error( "fence.proxy.generic::fabric.alias.release.sys;",
			    "fence.proxy.generic::fabric.alias.release.sys",
			    "'fence.proxy.generic::fabric.alias.release.sys' requires sm_100 or "
			    "newer",
			    "9.5", "sm_90" );
			expect_lift_error( "pmevent.mask 1;", "pmevent.mask",
			    "'pmevent.mask' requires PTX 3.0 or newer", "2.3", "sm_20" );
			EXPECT_TRUE( lift_body( "pmevent 15; pmevent.mask 0;", "3.0", "sm_20" ) );
			expect_lift_error(
			    "mbarrier.check_layout.layout::v0.shared::cta.b64 %p, [%r];",
			    "mbarrier.check_layout.layout::v0.shared::cta.b64",
			    "'mbarrier.check_layout.layout::v0.shared::cta.b64' requires PTX 9.3 "
			    "or "
			    "newer",
			    "9.2", "sm_90" );
			for ( const auto target :
			    { "sm_90a", "sm_100a", "sm_103f", "sm_120a", "sm_120f" } )
			{
				EXPECT_TRUE( lift_body(
				    "setmaxnreg.inc.sync.aligned.u32 64;", "9.5", target ) )
				    << target;
			}
			for ( const auto target : { "sm_90", "sm_120", "sm_100" } )
			{
				const auto limited = lift_body(
				    "setmaxnreg.dec.sync.aligned.u32 64;", "9.5", target );
				ASSERT_FALSE( limited ) << target;
				EXPECT_TRUE( limited.error().message.starts_with(
				    "'setmaxnreg.dec.sync.aligned.u32' requires target " ) )
				    << limited.error().message;
			}
			for ( const auto target : { "sm_100a", "sm_100f", "sm_103a" } )
			{
				EXPECT_TRUE( lift_body(
				    "redux.sync.min.NaN.f32 %r, %s, -1;", "9.5", target ) )
				    << target;
			}
			for ( const auto target : { "sm_120a", "sm_120f", "sm_100" } )
			{
				const auto lifted
				    = lift_body( "redux.sync.max.f32 %r, %s, -1;", "9.5", target );
				ASSERT_FALSE( lifted ) << target;
				EXPECT_TRUE( lifted.error().message.starts_with(
				    "'redux.sync.max.f32' requires target " ) )
				    << lifted.error().message;
			}
		}

		TEST( WarpLift, ChecksEventRegisterCountAndLayoutOperands )
		{
			expect_lift_error(
			    "pmevent 16;", "16", "pmevent index must be in the range 0..15" );
			expect_lift_error( "pmevent.mask 0x10000;", "0x10000",
			    "pmevent mask must be in the range 0..0xffff" );
			expect_lift_error(
			    "pmevent %r;", "%r", "pmevent requires an immediate operand" );
			for ( const auto* count : { "16", "264", "100" } )
			{
				const auto body = "setmaxnreg.dec.sync.aligned.u32 "
				    + std::string( count ) + ";";
				expect_lift_error( body, count,
				    "register count must be a multiple of 8 in the range 24..256",
				    "9.5", "sm_120a" );
			}
			expect_lift_error( "setmaxnreg.inc.sync.aligned.u32 %r;", "%r",
			    "setmaxnreg requires an immediate register count", "9.5", "sm_120a" );
			EXPECT_TRUE( lift_body( "setmaxnreg.inc.sync.aligned.u32 24; "
			                        "setmaxnreg.dec.sync.aligned.u32 256;",
			    "9.5", "sm_120a" ) );
			expect_lift_error( "mbarrier.check_layout.layout::v0.b64 %s, [%rd];", "%s",
			    "expected a .pred register", "9.5", "sm_90" );
		}

		TEST( WarpLift, LowersSpecialFencesEventsLimitsLayoutsAndFloatReductions )
		{
			const auto lifted
			    = lift_body( "fence.proxy.fabric::fabric.alias.release.sys;\n"
			                 "fence.acquire.cluster;\n"
			                 "pmevent 9;\n"
			                 "setmaxnreg.dec.sync.aligned.u32 0x28;\n"
			                 "mbarrier.check_layout.layout::v0.b64 %q, [%rd];\n"
			                 "redux.sync.min.abs.f32 %r, %s, -1;\n"
			                 "@%p barrier.cta.red.popc.u32 %r, %s, 96, !%q;\n"
			                 "barrier.red.and.aligned.pred %p, 0, %q;",
			        "9.5", "sm_100a" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 8u );
			EXPECT_EQ(
			    std::get<ir::special_fence>( kernel.statements[ 0 ].operation ).kind,
			    ir::special_fence_kind::fabric_fabric_release );
			const auto& fence
			    = std::get<ir::memory_fence>( kernel.statements[ 1 ].operation );
			EXPECT_EQ( fence.order, ir::fence_order::acquire );
			EXPECT_EQ( fence.scope, ir::fence_scope::cluster );
			const auto& event
			    = std::get<ir::performance_event>( kernel.statements[ 2 ].operation );
			EXPECT_FALSE( event.mask );
			EXPECT_EQ( event.value, 9u );
			const auto& limit
			    = std::get<ir::register_limit>( kernel.statements[ 3 ].operation );
			EXPECT_FALSE( limit.increase );
			EXPECT_EQ( limit.count, 40u );
			const auto& layout = std::get<ir::mbarrier_layout_check>(
			    kernel.statements[ 4 ].operation );
			EXPECT_FALSE( layout.v1 );
			EXPECT_EQ( layout.destination.index, 1u );
			EXPECT_EQ( layout.space, ir::address_space::generic );
			const auto& reduce
			    = std::get<ir::warp_reduce>( kernel.statements[ 5 ].operation );
			EXPECT_EQ( reduce.operation, ir::warp_reduction::float_minimum );
			EXPECT_TRUE( reduce.absolute );
			EXPECT_FALSE( reduce.nan );
			ASSERT_TRUE( kernel.statements[ 6 ].guard );
			const auto& counted
			    = std::get<ir::barrier_reduce>( kernel.statements[ 6 ].operation );
			ASSERT_TRUE( counted.spelling );
			EXPECT_TRUE( counted.spelling->named );
			EXPECT_TRUE( counted.spelling->cta );
			EXPECT_FALSE( counted.spelling->aligned );
			EXPECT_TRUE( counted.spelling->negated );
			ASSERT_TRUE( counted.spelling->count );
			EXPECT_FALSE( std::holds_alternative<ir::bitwise_not>(
			    kernel.expressions[ counted.predicate.index ].operation ) );
			EXPECT_FALSE(
			    std::get<ir::barrier_reduce>( kernel.statements[ 7 ].operation )
			        .spelling );
		}

		TEST( WarpRender, SpellsSpecialFencesEventsLimitsLayoutsAndFloatReductions )
		{
			const auto output
			    = emit_at( "fence.proxy.alias;\n"
			               "membar.proxy.alias;\n"
			               "fence.mbarrier_init.release.cluster;\n"
			               "fence.proxy.async::generic.release.sync_restrict::"
			               "shared::cta.cluster;\n"
			               "fence.release.cluster;\n"
			               "fence.acquire.sys;\n"
			               "pmevent 7;\n"
			               "pmevent.mask 0xff;\n"
			               "setmaxnreg.dec.sync.aligned.u32 40;\n"
			               "mbarrier.check_layout.layout::v1.shared::cta.b64 "
			               "%p, [%r];\n"
			               "redux.sync.max.abs.NaN.f32 %r, %s, -1;\n"
			               "@%q barrier.cta.red.popc.u32 %r, 5, %s, !%p;\n"
			               "barrier.red.and.pred %q, %r, %p;",
			        "9.5", "sm_100a" );
			for ( const auto* expected :
			    { "\n#include <cuda/ptx>\n", "    cuda::ptx::fence_proxy_alias();\n",
			        "    asm volatile(\"membar.proxy.alias;\" ::: \"memory\");\n",
			        "    cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, "
			        "cuda::ptx::scope_cluster);\n",
			        "    cuda::ptx::fence_proxy_async_generic_sync_restrict("
			        "cuda::ptx::sem_release, cuda::ptx::space_shared, "
			        "cuda::ptx::scope_cluster);\n",
			        "    __nv_atomic_thread_fence(__NV_ATOMIC_RELEASE, "
			        "__NV_THREAD_SCOPE_CLUSTER);\n",
			        "    __nv_atomic_thread_fence(__NV_ATOMIC_ACQUIRE, "
			        "__NV_THREAD_SCOPE_SYSTEM);\n",
			        "    __prof_trigger(7);\n",
			        "    asm volatile(\"pmevent.mask 255;\");\n",
			        "    cuda::ptx::setmaxnreg_dec(cuda::ptx::n32_t<40>{});\n",
			        "    kd_r0 = "
			        "cuda::ptx::mbarrier_check_layout(cuda::ptx::layout_v1, ",
			        "    asm volatile(\"redux.sync.max.abs.NaN.f32 %0, %1, %2;\" : "
			        "\"=r\"(kd_r3) : \"r\"(kd_r4), "
			        "\"n\"(std::uint32_t{4294967295u}));\n",
			        "    if (kd_r1) asm volatile(\"{ .reg .pred kd_p; setp.ne.u32 "
			        "kd_p, %3, "
			        "0; barrier.cta.red.popc.u32 %0, %1, %2, !kd_p; }\" : "
			        "\"=r\"(kd_r3) : "
			        "\"n\"(std::uint32_t{5u}), \"r\"(kd_r4), "
			        "\"r\"(static_cast<std::uint32_t>(kd_r0)) : \"memory\");\n",
			        "    { std::uint32_t kd_reduced; asm volatile(\"{ .reg .pred kd_p, "
			        "kd_d; "
			        "setp.ne.u32 kd_p, %2, 0; barrier.red.and.pred kd_d, %1, kd_p; "
			        "selp.u32 %0, 1, 0, kd_d; }\" : \"=r\"(kd_reduced) : \"r\"(kd_r3), "
			        "\"r\"(static_cast<std::uint32_t>(kd_r0)) : \"memory\"); kd_r1 = "
			        "kd_reduced != 0; };\n" } )
			{
				expect_contains( output, expected );
			}
		}
	}
}
