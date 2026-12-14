// Multicast arrivals: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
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
		// Variable indices: %p 0, %r 1, %rd 2, %s 3, %q 4.
		constexpr std::string_view declarations
		    = ".reg .pred %p; .reg .b32 %r; .reg .b64 %rd, %s; .reg .b16 %q;\n"
		      ".shared .align 8 .b64 bar;\n";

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

		std::string emit_body( std::string_view body, std::string_view target = "sm_80" )
		{
			const auto lifted = lift_body( body, "9.5", target );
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

		TEST( MbarrierDecode, DecodesOperationsSpacesAndSinks )
		{
			const std::string_view body
			    = "mbarrier.init.shared::cta.b64 [bar], 12;\n"
			      "mbarrier.arrive.b64 _, [%rd];\n"
			      "mbarrier.arrive_drop.noComplete.shared.b64 %s, "
			      "[%r], %r;\n"
			      "mbarrier.test_wait.parity.shared.b64 %p, [%r], 1;\n"
			      "mbarrier.try_wait.shared::cta.b64 %p, [%rd], %s, "
			      "%r;\n"
			      "mbarrier.pending_count.b64 %r, %s;";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 6u );

			const auto& init = std::get<mbarrier_init>( instructions[ 0 ].operation );
			EXPECT_EQ( init.space, memory_space::shared );
			EXPECT_TRUE( init.cta_qualifier );
			EXPECT_TRUE( std::holds_alternative<symbol_id>( init.barrier.base ) );

			const auto& sink = std::get<mbarrier_arrive>( instructions[ 1 ].operation );
			EXPECT_EQ( sink.space, memory_space::generic );
			EXPECT_FALSE( sink.state );
			EXPECT_FALSE( sink.drop );
			EXPECT_FALSE( sink.count );

			const auto& drop = std::get<mbarrier_arrive>( instructions[ 2 ].operation );
			EXPECT_TRUE( drop.drop );
			EXPECT_TRUE( drop.no_complete );
			ASSERT_TRUE( drop.state );
			EXPECT_EQ( drop.state->id.index, 3u );
			EXPECT_TRUE( drop.count );

			const auto& parity
			    = std::get<mbarrier_test_wait>( instructions[ 3 ].operation );
			EXPECT_TRUE( parity.parity );
			EXPECT_FALSE( parity.blocking );
			EXPECT_FALSE( parity.time_hint );

			const auto& blocking
			    = std::get<mbarrier_test_wait>( instructions[ 4 ].operation );
			EXPECT_TRUE( blocking.blocking );
			EXPECT_TRUE( blocking.time_hint );

			EXPECT_TRUE( std::holds_alternative<mbarrier_pending_count>(
			    instructions[ 5 ].operation ) );
		}

		TEST( MbarrierDecode, LocatesUnsupportedModifiers )
		{
			expect_parse_error( "mbarrier.arrive.release.cluster.shared::cta."
			                    "multicast::cluster::32b.b64 "
			                    "_, [%r], 1, %r;",
			    ".multicast::cluster::32b",
			    "unsupported modifier '.multicast::cluster::32b'" );
			expect_parse_error(
			    "mbarrier.arrive.noComplete.shared::cluster.b64 _, [%r], 1;",
			    ".shared::cluster", "unsupported modifier '.shared::cluster'" );
			expect_parse_error( "mbarrier.arrive_drop.noComplete.release.cta."
			                    "shared::cluster.b64 _, [%r], 1;",
			    ".shared::cluster", "unsupported modifier '.shared::cluster'" );
			expect_parse_error( "mbarrier.arrive.multicast::cluster::32b.b64 _, [%rd];",
			    ";", "expected ','" );
			expect_parse_error( "mbarrier.arrive_drop.expect_tx.shared::cluster."
			                    "multicast::cluster::32b.b64 _, [%r], 32;",
			    ";", "expected ','" );
			expect_parse_error( "mbarrier.arrive.release.shared.b64 %s, [%r];",
			    ".shared", "unsupported modifier '.shared'" );
			expect_parse_error( "mbarrier.init.layout::v0.shared.b64 [%r], 1;",
			    ".layout::v0", "unsupported modifier '.layout::v0'" );
			expect_parse_error( "mbarrier.test_wait.shared::cluster.b64 %p, [%r], %s;",
			    ".shared::cluster", "unsupported modifier '.shared::cluster'" );
			expect_parse_error(
			    "mbarrier.test_wait.phase_type::primary.shared.b64 %p, [%r], %s;",
			    ".phase_type::primary", "unsupported modifier '.phase_type::primary'" );
			expect_parse_error( "mbarrier.test_wait.shared.b64 _, [%r], %s;", "_",
			    "sink symbol '_' is not allowed here" );
		}

		TEST( MbarrierDecode, DecodesTransactionsAndQualifiers )
		{
			const std::string_view body
			    = "mbarrier.expect_tx.relaxed.cluster.shared::cluster.b64 [%r], 16;\n"
			      "mbarrier.complete_tx.b64 [%rd], %r;\n"
			      "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %s, [%r], "
			      "32;\n"
			      "mbarrier.arrive_drop.relaxed.cluster.shared::cluster.b64 _, [%r];\n"
			      "mbarrier.try_wait.parity.acquire.cluster.shared.b64 %p, [%r], %r;";
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 5u );

			const auto& expect
			    = std::get<mbarrier_transaction>( instructions[ 0 ].operation );
			EXPECT_FALSE( expect.complete );
			EXPECT_EQ( expect.order.semantics, barrier_semantics::relaxed );
			EXPECT_EQ( expect.order.scope, barrier_scope::cluster );
			EXPECT_EQ( expect.space, memory_space::shared );
			EXPECT_TRUE( expect.cluster_space );
			EXPECT_EQ( expect.order.span.offset, text.find( ".relaxed.cluster" ) );
			EXPECT_EQ( expect.order.span.length,
			    std::string_view( ".relaxed.cluster" ).size() );

			const auto& complete
			    = std::get<mbarrier_transaction>( instructions[ 1 ].operation );
			EXPECT_TRUE( complete.complete );
			EXPECT_EQ( complete.order.semantics, barrier_semantics::implied );
			EXPECT_EQ( complete.space, memory_space::generic );

			const auto& arrive
			    = std::get<mbarrier_arrive>( instructions[ 2 ].operation );
			EXPECT_TRUE( arrive.expect_tx );
			EXPECT_FALSE( arrive.no_complete );
			EXPECT_TRUE( arrive.cta_qualifier );
			EXPECT_EQ( arrive.order.semantics, barrier_semantics::release );
			EXPECT_TRUE( arrive.count );

			const auto& drop = std::get<mbarrier_arrive>( instructions[ 3 ].operation );
			EXPECT_TRUE( drop.drop );
			EXPECT_TRUE( drop.cluster_space );
			EXPECT_FALSE( drop.state );
			EXPECT_FALSE( drop.count );

			const auto& wait
			    = std::get<mbarrier_test_wait>( instructions[ 4 ].operation );
			EXPECT_EQ( wait.order.semantics, barrier_semantics::acquire );
			EXPECT_EQ( wait.order.scope, barrier_scope::cluster );
			EXPECT_TRUE( wait.parity );
		}

		TEST( MbarrierLift, AppliesTypesCountsAndTargetNotes )
		{
			expect_lift_error( "mbarrier.init.shared.b32 [%r], 1;",
			    "mbarrier.init.shared.b32",
			    "'mbarrier.init.shared.b32' does not support type .b32" );
			expect_lift_error( "mbarrier.init.shared.b64 [%r], 0;", "0",
			    "mbarrier count must be in the range 1..1048575" );
			expect_lift_error( "mbarrier.init.shared.b64 [%r], 1048576;", "1048576",
			    "mbarrier count must be in the range 1..1048575" );
			expect_lift_error( "mbarrier.arrive.shared.b64 %s, [%r], 2;",
			    "mbarrier.arrive.shared.b64",
			    "'mbarrier.arrive.shared.b64' requires sm_90 or newer" );
			expect_lift_error( "mbarrier.arrive.shared.b64 %r, [bar];", "%r",
			    "expected a 64-bit register" );
			expect_lift_error( "mbarrier.test_wait.shared.b64 %r, [bar], %s;", "%r",
			    "expected a .pred register" );
			expect_lift_error( "mbarrier.pending_count.b64 %q, %s;", "%q",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "mbarrier.init.b64 [%r], 1;", "%r",
			    "expected a 64-bit address register" );
			expect_lift_error( "mbarrier.arrive.shared.b64 _, [%r];",
			    "mbarrier.arrive.shared.b64",
			    "'mbarrier.arrive.shared.b64' requires PTX 7.1 or newer", "7.0" );
			expect_lift_error( "mbarrier.test_wait.parity.shared.b64 %p, [%r], 0;",
			    "mbarrier.test_wait.parity.shared.b64",
			    "'mbarrier.test_wait.parity.shared.b64' requires PTX 7.1 or newer",
			    "7.0" );
			expect_lift_error( "mbarrier.inval.shared::cta.b64 [%r];",
			    "mbarrier.inval.shared::cta.b64",
			    "'mbarrier.inval.shared::cta.b64' requires PTX 7.8 or newer", "7.7" );
			expect_lift_error( "mbarrier.try_wait.shared.b64 %p, [%r], %s;",
			    "mbarrier.try_wait.shared.b64",
			    "'mbarrier.try_wait.shared.b64' requires sm_90 or newer" );
			expect_lift_error( "mbarrier.pending_count.b64 %r, %s;",
			    "mbarrier.pending_count.b64",
			    "'mbarrier.pending_count.b64' requires sm_80 or newer", "9.5",
			    "sm_75" );
		}

		TEST( MbarrierLift, ChecksQualifiersSpacesAndTransactionCounts )
		{
			expect_lift_error( "mbarrier.arrive.acquire.cta.shared.b64 %s, [%r];",
			    ".acquire.cta", "unsupported mbarrier memory semantics", "9.5",
			    "sm_90" );
			expect_lift_error(
			    "mbarrier.test_wait.release.cta.shared.b64 %p, [%r], %s;",
			    ".release.cta", "unsupported mbarrier memory semantics" );
			expect_lift_error( "mbarrier.expect_tx.release.cta.shared.b64 [%r], 16;",
			    ".release.cta", "unsupported mbarrier memory semantics", "9.5",
			    "sm_90" );
			expect_lift_error( "mbarrier.arrive.shared::cluster.b64 _, [%r];",
			    "mbarrier.arrive.shared::cluster.b64",
			    "'mbarrier.arrive.shared::cluster.b64' requires PTX 8.0 or newer",
			    "7.8", "sm_90" );
			expect_lift_error(
			    "mbarrier.arrive_drop.release.cta.shared::cluster.b64 _, [%r];",
			    "mbarrier.arrive_drop.release.cta.shared::cluster.b64",
			    "'mbarrier.arrive_drop.release.cta.shared::cluster.b64' requires sm_90 "
			    "or newer" );
			expect_lift_error(
			    "mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%r], 2;",
			    "mbarrier.arrive.relaxed.cta.shared::cluster.b64",
			    "'mbarrier.arrive.relaxed.cta.shared::cluster.b64' requires PTX 8.6 or "
			    "newer",
			    "8.5", "sm_90" );
			expect_lift_error( "mbarrier.arrive.shared::cluster.b64 _, [%r], 0;", "0",
			    "mbarrier count must be in the range 1..1048575", "8.0", "sm_90" );
			expect_lift_error(
			    "mbarrier.arrive.noComplete.relaxed.cta.shared.b64 %s, [%r], 1;",
			    ".relaxed.cta", "unsupported mbarrier qualifier combination", "9.5",
			    "sm_90" );
			expect_lift_error(
			    "mbarrier.arrive.release.cluster.shared::cluster.b64 %s, [%r];", "%s",
			    "an arrive-on of a .shared::cluster mbarrier requires the sink '_'",
			    "9.5", "sm_90" );
			expect_lift_error( "mbarrier.expect_tx.shared.b64 [%r], 1048576;",
			    "1048576", "mbarrier tx-count must be in the range 0..1048575", "9.5",
			    "sm_90" );
			expect_lift_error( "mbarrier.arrive.expect_tx.shared.b64 _, [%r], 1048576;",
			    "1048576", "mbarrier tx-count must be in the range 0..1048575", "9.5",
			    "sm_90" );
			expect_lift_error( "mbarrier.arrive.relaxed.cta.shared.b64 %s, [%r];",
			    "mbarrier.arrive.relaxed.cta.shared.b64",
			    "'mbarrier.arrive.relaxed.cta.shared.b64' requires PTX 8.6 or newer",
			    "8.5", "sm_90" );
			expect_lift_error( "mbarrier.arrive.release.cluster.shared.b64 %s, [%r];",
			    "mbarrier.arrive.release.cluster.shared.b64",
			    "'mbarrier.arrive.release.cluster.shared.b64' requires sm_90 or "
			    "newer" );
			expect_lift_error( "mbarrier.arrive.release.cta.shared.b64 %s, [%r];",
			    "mbarrier.arrive.release.cta.shared.b64",
			    "'mbarrier.arrive.release.cta.shared.b64' requires PTX 8.0 or newer",
			    "7.8" );
			expect_lift_error( "mbarrier.expect_tx.shared.b64 [%r], 16;",
			    "mbarrier.expect_tx.shared.b64",
			    "'mbarrier.expect_tx.shared.b64' requires sm_90 or newer" );
			expect_lift_error( "mbarrier.arrive.expect_tx.shared.b64 %s, [%r], %q;",
			    "%q", "expected a 32-bit integer or bit-size register", "9.5",
			    "sm_90" );
		}

		TEST( MbarrierLift, ChecksMulticastTargetSinkAndMask )
		{
			expect_lift_error(
			    "mbarrier.arrive.multicast::cluster::32b.b64 _, [%rd], 1;",
			    "mbarrier.arrive.multicast::cluster::32b.b64",
			    "'mbarrier.arrive.multicast::cluster::32b.b64' requires PTX 9.4 or "
			    "newer",
			    "9.3", "sm_90" );
			expect_lift_error(
			    "mbarrier.arrive.multicast::cluster::32b.b64 _, [%rd], 1;",
			    "mbarrier.arrive.multicast::cluster::32b.b64",
			    "'mbarrier.arrive.multicast::cluster::32b.b64' requires target sm_107f",
			    "9.4", "sm_120f" );
			expect_lift_error(
			    "mbarrier.arrive.multicast::cluster::32b.b64 %s, [%rd], 1;", "%s",
			    "a multicast arrival requires the sink '_'", "9.4", "sm_107f" );
			expect_lift_error( "mbarrier.arrive_drop.expect_tx.shared::cluster."
			                   "multicast::cluster::32b.b64 _, [%r], 0, %q;",
			    "%q", "expected a 32-bit integer or bit-size register", "9.4",
			    "sm_107f" );
			expect_lift_error(
			    "mbarrier.arrive_drop.multicast::cluster::32b.b64 _, [%rd], 0, 1;", "0",
			    "mbarrier count must be in the range 1..1048575", "9.4", "sm_107f" );
		}

		TEST( MbarrierLift, SeparatesMulticastMaskFromOptionalCount )
		{
			const auto lifted = lift_body(
			    "mbarrier.arrive.multicast::cluster::32b.b64 _, [%rd], 0x80000000;\n"
			    "mbarrier.arrive_drop.expect_tx.relaxed.cta.shared::cluster."
			    "multicast::cluster::32b.b64 _, [%r], 0, %r;",
			    "9.4", "sm_107f" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& statements = lifted->kernels.front().statements;
			ASSERT_EQ( statements.size(), 2u );
			const auto& single
			    = std::get<ir::mbarrier_arrive>( statements[ 0 ].operation );
			EXPECT_TRUE( single.cta_mask );
			EXPECT_FALSE( single.count );
			EXPECT_FALSE( single.cluster );
			const auto& tx = std::get<ir::mbarrier_arrive>( statements[ 1 ].operation );
			EXPECT_TRUE( tx.cta_mask );
			EXPECT_TRUE( tx.count );
			EXPECT_TRUE( tx.expect_tx );
			EXPECT_TRUE( tx.cluster );
			EXPECT_EQ( tx.order.scope, ir::barrier_scope::cta );
			EXPECT_EQ( tx.order.semantics, ir::barrier_semantics::relaxed );
		}

		TEST( MbarrierLift, LowersTransactionsAndQualifiers )
		{
			const auto lifted = lift_body(
			    "mbarrier.expect_tx.relaxed.cluster.shared::cluster.b64 [%r], 16;\n"
			    "mbarrier.complete_tx.b64 [%rd], %r;\n"
			    "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %s, [%r], 32;\n"
			    "mbarrier.arrive_drop.relaxed.cluster.shared::cluster.b64 _, [%r];\n"
			    "mbarrier.try_wait.parity.acquire.cluster.shared.b64 %p, [%r], %r;",
			    "9.5", "sm_90" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 5u );

			const auto& expect = std::get<ir::mbarrier_transaction>(
			    kernel.statements[ 0 ].operation );
			EXPECT_FALSE( expect.complete );
			EXPECT_TRUE( expect.cluster );
			EXPECT_EQ( expect.space, ir::address_space::shared );
			EXPECT_EQ( expect.order.semantics, ir::barrier_semantics::relaxed );
			EXPECT_EQ( expect.order.scope, ir::barrier_scope::cluster );
			EXPECT_EQ( kernel.expressions[ expect.count.index ].type, ir::width::b32 );

			const auto& complete = std::get<ir::mbarrier_transaction>(
			    kernel.statements[ 1 ].operation );
			EXPECT_TRUE( complete.complete );
			EXPECT_EQ( complete.space, ir::address_space::generic );
			EXPECT_EQ( complete.order.semantics, ir::barrier_semantics::implied );

			const auto& arrive
			    = std::get<ir::mbarrier_arrive>( kernel.statements[ 2 ].operation );
			EXPECT_TRUE( arrive.expect_tx );
			ASSERT_TRUE( arrive.state );
			ASSERT_TRUE( arrive.count );
			EXPECT_EQ( arrive.order.semantics, ir::barrier_semantics::release );

			const auto& drop
			    = std::get<ir::mbarrier_arrive>( kernel.statements[ 3 ].operation );
			EXPECT_TRUE( drop.drop );
			EXPECT_TRUE( drop.cluster );
			EXPECT_FALSE( drop.state );
			EXPECT_FALSE( drop.count );

			const auto& wait = std::get<ir::assign>( kernel.statements[ 4 ].operation );
			const auto& test = std::get<ir::mbarrier_test_wait>(
			    kernel.expressions[ wait.value.index ].operation );
			EXPECT_TRUE( test.blocking );
			EXPECT_EQ( test.order.semantics, ir::barrier_semantics::acquire );
			EXPECT_EQ( test.order.scope, ir::barrier_scope::cluster );
		}

		TEST( MbarrierLift, LowersToStatementsAndExpressions )
		{
			const auto lifted
			    = lift_body( "mbarrier.init.shared.b64 [bar], %r;\n"
			                 "@%p mbarrier.arrive_drop.b64 %s, [%rd];\n"
			                 "mbarrier.arrive.noComplete.shared.b64 _, [%r], 3;\n"
			                 "mbarrier.test_wait.parity.b64 %p, [%rd], %r;\n"
			                 "mbarrier.pending_count.b64 %r, %s;\n"
			                 "mbarrier.inval.shared::cta.b64 [%rd];" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 6u );

			const auto& init
			    = std::get<ir::mbarrier_init>( kernel.statements[ 0 ].operation );
			EXPECT_EQ( init.space, ir::address_space::shared );
			EXPECT_EQ( kernel.expressions[ init.count.index ].type, ir::width::b32 );

			const auto& drop
			    = std::get<ir::mbarrier_arrive>( kernel.statements[ 1 ].operation );
			ASSERT_TRUE( kernel.statements[ 1 ].guard );
			EXPECT_TRUE( drop.drop );
			EXPECT_EQ( drop.space, ir::address_space::generic );
			ASSERT_TRUE( drop.state );
			EXPECT_EQ( drop.state->index, 3u );
			EXPECT_FALSE( drop.count );

			const auto& counted
			    = std::get<ir::mbarrier_arrive>( kernel.statements[ 2 ].operation );
			EXPECT_FALSE( counted.state );
			ASSERT_TRUE( counted.count );

			const auto& wait = std::get<ir::assign>( kernel.statements[ 3 ].operation );
			EXPECT_EQ( wait.destination.index, 0u );
			const auto& complete = kernel.expressions[ wait.value.index ];
			EXPECT_EQ( complete.type, ir::width::b1 );
			const auto& test = std::get<ir::mbarrier_test_wait>( complete.operation );
			EXPECT_TRUE( test.parity );
			EXPECT_EQ( kernel.expressions[ test.phase.index ].type, ir::width::b32 );

			const auto& pending
			    = std::get<ir::assign>( kernel.statements[ 4 ].operation );
			EXPECT_EQ( kernel.expressions[ pending.value.index ].type, ir::width::b32 );
			EXPECT_TRUE( std::holds_alternative<ir::mbarrier_pending_count>(
			    kernel.expressions[ pending.value.index ].operation ) );

			EXPECT_TRUE( std::holds_alternative<ir::mbarrier_invalidate>(
			    kernel.statements[ 5 ].operation ) );
		}

		TEST( MbarrierRender, UsesBarrierPrimitivesAndPtxWrappers )
		{
			const auto output
			    = emit_body( "mbarrier.init.shared.b64 [%r], 4;\n"
			                 "mbarrier.arrive.shared.b64 %s, [%r];\n"
			                 "mbarrier.arrive_drop.b64 _, [%rd];\n"
			                 "mbarrier.arrive.noComplete.shared.b64 %s, [%r], 2;\n"
			                 "mbarrier.arrive_drop.noComplete.shared.b64 %s, "
			                 "[%r], %r;\n"
			                 "mbarrier.test_wait.shared.b64 %p, [%r], %s;\n"
			                 "mbarrier.test_wait.parity.shared.b64 %p, [%r], %r;\n"
			                 "mbarrier.pending_count.b64 %r, %s;\n"
			                 "mbarrier.inval.shared.b64 [%r];" );
			expect_contains( output, "#include <cuda_awbarrier_primitives.h>" );
			expect_contains( output, "#include <cuda/ptx>" );
			const std::string barrier
			    = "static_cast<std::uint64_t*>(__cvta_shared_to_generic(";
			expect_contains( output, "__mbarrier_init(" + barrier );
			expect_contains( output, ")), std::uint32_t{4u});" );
			expect_contains( output, "kd_r3 = __mbarrier_arrive(" + barrier );
			expect_contains( output,
			    "    "
			    "__mbarrier_arrive_and_drop(reinterpret_cast<std::uint64_t*>(kd_r2))"
			    ";" );
			expect_contains(
			    output, "kd_r3 = cuda::ptx::mbarrier_arrive_no_complete(" + barrier );
			expect_contains( output,
			    "kd_r3 = cuda::ptx::mbarrier_arrive_drop_no_complete(" + barrier );
			expect_contains( output, "kd_r0 = __mbarrier_test_wait(" + barrier );
			expect_contains(
			    output, "kd_r0 = cuda::ptx::mbarrier_test_wait_parity(" + barrier );
			expect_contains( output, "kd_r1 = __mbarrier_token_pending_count(kd_r3);" );
			expect_contains( output, "__mbarrier_inval(" + barrier );
		}

		TEST( MbarrierRender, SpellsTryWaitWithTimeHints )
		{
			const auto output
			    = emit_body( "mbarrier.try_wait.shared.b64 %p, [%r], %s;\n"
			                 "mbarrier.try_wait.parity.b64 %p, [%rd], %r, 1000;",
			        "sm_90" );
			expect_contains( output,
			    "kd_r0 = cuda::ptx::mbarrier_try_wait(static_cast<std::uint64_t*>("
			    "__cvta_shared_to_generic(" );
			expect_contains( output,
			    "kd_r0 = "
			    "cuda::ptx::mbarrier_try_wait_parity(reinterpret_cast<std::uint64_t*>("
			    "kd_r2), kd_r1, std::uint32_t{1000u});" );
		}

		TEST( MbarrierRender, PreservesCtaScopeInClusterWindow )
		{
			const auto output = emit_body(
			    "mbarrier.arrive.shared::cluster.b64 _, [%rd];\n"
			    "mbarrier.arrive_drop.release.cta.shared::cluster.b64 _, [%rd], %r;\n"
			    "mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%rd], "
			    "0;",
			    "sm_90" );
			expect_contains( output,
			    "asm volatile(\"mbarrier.arrive.shared::cluster.b64 "
			    "_, [%0];\" :: \"l\"(kd_r2) : \"memory\")" );
			expect_contains( output,
			    "mbarrier.arrive_drop.release.cta.shared::cluster.b64 "
			    "_, [%0], %1;\" :: \"l\"(kd_r2), \"r\"(kd_r1)" );
			expect_contains( output,
			    "mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 "
			    "_, [%0], %1;\" :: \"l\"(kd_r2), \"r\"(std::uint32_t{0u})" );
		}

		TEST( MbarrierRender, PreservesMulticastSpaceOrderAndArity )
		{
			const auto output = emit_body(
			    "mbarrier.arrive.multicast::cluster::32b.b64 _, [%rd], %r;\n"
			    "mbarrier.arrive_drop.expect_tx.release.cta.shared::cluster."
			    "multicast::cluster::32b.b64 _, [%rd], 32, %r;\n"
			    "mbarrier.arrive.release.cluster.shared::cluster."
			    "multicast::cluster::32b.b64 _, [%rd], 2, %r;\n"
			    "mbarrier.arrive_drop.expect_tx.relaxed.cluster.shared::cluster."
			    "multicast::cluster::32b.b64 _, [%rd], 64, %r;",
			    "sm_107f" );
			expect_contains( output,
			    "mbarrier.arrive.multicast::cluster::32b.b64 "
			    "_, [%0], %1;\" :: \"l\"(kd_r2), \"r\"(kd_r1)" );
			expect_contains( output,
			    "mbarrier.arrive_drop.expect_tx.release.cta.shared::cluster."
			    "multicast::cluster::32b.b64 _, [%0], %1, %2;\" :: "
			    "\"l\"(kd_r2), \"r\"(std::uint32_t{32u}), \"r\"(kd_r1)" );
			expect_contains( output,
			    "cuda::ptx::mbarrier_arrive_multicast_32b("
			    "cuda::ptx::sem_release, cuda::ptx::scope_cluster, " );
			expect_contains( output,
			    "cuda::ptx::mbarrier_arrive_drop_expect_tx_multicast("
			    "cuda::ptx::sem_relaxed, cuda::ptx::scope_cluster, " );
		}

		TEST( MbarrierRender, SpellsQualifiedArrivalsAndTransactions )
		{
			const auto output = emit_body(
			    "mbarrier.arrive.release.cta.shared.b64 %s, [%r];\n"
			    "mbarrier.arrive.relaxed.cluster.shared::cta.b64 %s, [%r], %r;\n"
			    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%r];\n"
			    "mbarrier.arrive.shared.b64 %s, [%r], 3;\n"
			    "mbarrier.arrive_drop.shared.b64 _, [%r], 3;\n"
			    "mbarrier.arrive_drop.release.cta.shared.b64 %s, [%r];\n"
			    "mbarrier.arrive_drop.relaxed.cta.shared.b64 %s, [%r];\n"
			    "mbarrier.arrive.expect_tx.shared.b64 %s, [%r], 64;\n"
			    "mbarrier.arrive_drop.expect_tx.relaxed.cluster.shared::cluster.b64 _, "
			    "[%r], %r;\n"
			    "mbarrier.arrive.noComplete.release.cta.shared.b64 %s, [%r], 2;\n"
			    "mbarrier.expect_tx.shared.b64 [%r], 16;\n"
			    "mbarrier.complete_tx.relaxed.cluster.b64 [%rd], %r;\n"
			    "mbarrier.test_wait.acquire.cta.shared.b64 %p, [%r], %s;\n"
			    "mbarrier.try_wait.parity.relaxed.cluster.shared.b64 %p, [%r], %r, "
			    "100;",
			    "sm_90" );
			const std::string barrier = "static_cast<std::uint64_t*>(__cvta_shared_to_"
			                            "generic(static_cast<std::uint64_t>(kd_r1)))";
			const auto release_cta = "cuda::ptx::sem_release, cuda::ptx::scope_cta, ";
			expect_contains( output,
			    "kd_r3 = cuda::ptx::mbarrier_arrive(" + std::string( release_cta )
			        + "cuda::ptx::space_shared, " + barrier + ");" );
			expect_contains( output,
			    "kd_r3 = cuda::ptx::mbarrier_arrive(cuda::ptx::sem_relaxed, "
			    "cuda::ptx::scope_cluster, cuda::ptx::space_shared, "
			        + barrier + ", kd_r1);" );
			expect_contains( output,
			    "    cuda::ptx::mbarrier_arrive(cuda::ptx::sem_release, "
			    "cuda::ptx::scope_cluster, cuda::ptx::space_cluster, "
			        + barrier + ");" );
			expect_contains( output,
			    "kd_r3 = cuda::ptx::mbarrier_arrive(" + barrier
			        + ", std::uint32_t{3u});" );
			expect_contains( output,
			    "    cuda::ptx::mbarrier_arrive_drop(" + std::string( release_cta )
			        + "cuda::ptx::space_shared, " + barrier + ", std::uint32_t{3u});" );
			expect_contains(
			    output, "kd_r3 = __mbarrier_arrive_and_drop(" + barrier + ");" );
			expect_contains( output,
			    "kd_r3 = cuda::ptx::mbarrier_arrive_drop(cuda::ptx::sem_relaxed, "
			    "cuda::ptx::scope_cta, cuda::ptx::space_shared, "
			        + barrier + ", 1u);" );
			expect_contains( output,
			    "kd_r3 = cuda::ptx::mbarrier_arrive_expect_tx("
			        + std::string( release_cta ) + "cuda::ptx::space_shared, " + barrier
			        + ", std::uint32_t{64u});" );
			expect_contains( output,
			    "    cuda::ptx::mbarrier_arrive_drop_expect_tx(cuda::ptx::sem_relaxed, "
			    "cuda::ptx::scope_cluster, cuda::ptx::space_cluster, "
			        + barrier + ", kd_r1);" );
			expect_contains( output,
			    "kd_r3 = cuda::ptx::mbarrier_arrive_no_complete(" + barrier
			        + ", std::uint32_t{2u});" );
			expect_contains( output,
			    "    cuda::ptx::mbarrier_expect_tx(cuda::ptx::sem_relaxed, "
			    "cuda::ptx::scope_cta, cuda::ptx::space_shared, "
			        + barrier + ", std::uint32_t{16u});" );
			expect_contains( output,
			    "    cuda::ptx::mbarrier_complete_tx(cuda::ptx::sem_relaxed, "
			    "cuda::ptx::scope_cluster, cuda::ptx::space_cluster, "
			    "reinterpret_cast<std::uint64_t*>(kd_r2), kd_r1);" );
			expect_contains( output,
			    "kd_r0 = cuda::ptx::mbarrier_test_wait(cuda::ptx::sem_acquire, "
			    "cuda::ptx::scope_cta, "
			        + barrier + ", kd_r3);" );
			expect_contains( output,
			    "kd_r0 = cuda::ptx::mbarrier_try_wait_parity(cuda::ptx::sem_relaxed, "
			    "cuda::ptx::scope_cluster, "
			        + barrier + ", kd_r1, std::uint32_t{100u});" );
		}
	}
}
