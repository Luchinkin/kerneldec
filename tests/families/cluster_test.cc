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
		// Variable indices: %p 0, %r 1, %s 2, %rd 3, %q 4, %h 5.
		constexpr std::string_view declarations
		    = ".reg .pred %p; .reg .b32 %r, %s; .reg .b64 %rd, %q; .reg .b16 %h;\n"
		      ".shared .align 8 .b8 cells[64];\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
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
			if ( !message.empty() )
			{
				EXPECT_EQ( parsed.error().message, message );
			}
			EXPECT_EQ( parsed.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( parsed.error().span.length, offending.size() );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, version, target );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted );
			if ( !message.empty() )
			{
				EXPECT_EQ( lifted.error().message, message );
			}
			EXPECT_EQ( lifted.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( lifted.error().span.length, offending.size() );
		}

		std::expected<ir::module, diagnostic> lift_body( std::string_view body,
		    std::string_view version = "9.5", std::string_view target = "sm_90" )
		{
			const auto parsed = parse_module( module_text( body, version, target ) );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			return lift( *parsed );
		}

		std::string emit_body( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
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

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST( ClusterDecode, DecodesBarriersFencesAndAddressing )
		{
			const std::string_view body = "barrier.cluster.arrive.relaxed.aligned;\n"
			                              "barrier.cluster.wait.acquire;\n"
			                              "fence.sc.cluster;\n"
			                              "mapa.shared::cluster.u32 %r, cells, %s;\n"
			                              "getctarank.u64 %r, %rd;\n"
			                              "cvta.to.shared::cluster.u64 %rd, %q;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 6u );
			const auto& arrive
			    = std::get<cluster_barrier>( instructions[ 0 ].operation );
			EXPECT_EQ( arrive.operation, cluster_barrier_operation::arrive_relaxed );
			EXPECT_TRUE( arrive.aligned );
			const auto& wait = std::get<cluster_barrier>( instructions[ 1 ].operation );
			EXPECT_EQ( wait.operation, cluster_barrier_operation::wait_acquire );
			EXPECT_FALSE( wait.aligned );
			EXPECT_EQ( std::get<cluster_fence>( instructions[ 2 ].operation ).semantics,
			    fence_semantics::sequentially_consistent );
			const auto& map = std::get<map_address>( instructions[ 3 ].operation );
			EXPECT_TRUE( map.shared_window );
			EXPECT_TRUE( std::holds_alternative<symbol_id>( map.source.value ) );
			EXPECT_FALSE( std::get<cluster_rank_query>( instructions[ 4 ].operation )
			        .shared_window );
			EXPECT_FALSE(
			    std::get<cluster_address_conversion>( instructions[ 5 ].operation )
			        .to_generic );
		}

		TEST( ClusterDecode, DecodesClusterAccesses )
		{
			const std::string_view body
			    = "ld.relaxed.gpu.shared::cluster.s8 %r, [%r+4];\n"
			      "st.shared::cluster.v2.u32 [%r], {%r, %s};\n"
			      "ld.acquire.cluster.global.u64 %rd, [%q];\n"
			      "atom.acq_rel.cluster.shared::cluster.cas.b32 %r, [%r], %s, %r;\n"
			      "red.release.sys.shared::cluster.min.s64 [%r], %rd;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 5u );
			const auto& load = std::get<cluster_load>( instructions[ 0 ].operation );
			EXPECT_EQ( load.state_space, cluster_space::shared_cluster );
			EXPECT_EQ( load.order, cluster_order::relaxed );
			EXPECT_EQ( load.scope, cluster_scope::gpu );
			EXPECT_EQ( load.address.offset, 4 );
			const auto& store = std::get<cluster_store>( instructions[ 1 ].operation );
			EXPECT_EQ( store.count, 2 );
			const auto& ordered = std::get<cluster_load>( instructions[ 2 ].operation );
			EXPECT_EQ( ordered.state_space, cluster_space::global );
			EXPECT_EQ( ordered.order, cluster_order::acquire );
			EXPECT_EQ( ordered.scope, cluster_scope::cluster );
			const auto& exchange
			    = std::get<cluster_atomic>( instructions[ 3 ].operation );
			EXPECT_EQ( exchange.operation, cluster_atomic_operation::compare_exchange );
			EXPECT_EQ( exchange.order, cluster_order::acquire_release );
			ASSERT_TRUE( exchange.compare );
			const auto& reduction
			    = std::get<cluster_atomic>( instructions[ 4 ].operation );
			EXPECT_TRUE( reduction.reduction );
			EXPECT_EQ( reduction.scope, cluster_scope::system );
		}

		TEST( ClusterDecode, DistinguishesAsyncAddressSpacesAndSemantics )
		{
			const auto parsed = parse_module( module_text(
			    "st.async.weak.mbarrier::complete_tx::bytes.b32 [%rd], %s, [%q];\n"
			    "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.inc.u32 "
			    "[%rd], %r, [%q];\n"
			    "st.async.sys.release.global.u32 [%rd], %r;\n"
			    "red.async.mmio.release.sys.add.s64 [%q], %rd;",
			    "8.7", "sm_100" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 4u );
			const auto& store = std::get<async_store>( instructions[ 0 ].operation );
			EXPECT_EQ( store.route, async_route::generic_cluster );
			EXPECT_TRUE( store.weak );
			EXPECT_EQ( std::get<async_reduce>( instructions[ 1 ].operation ).route,
			    async_route::generic_cluster );
			const auto& release = std::get<async_store>( instructions[ 2 ].operation );
			EXPECT_EQ( release.route, async_route::release_sys );
			EXPECT_TRUE( release.global );
			const auto& mmio = std::get<async_reduce>( instructions[ 3 ].operation );
			EXPECT_EQ( mmio.route, async_route::mmio_release_sys );
			EXPECT_FALSE( mmio.global );
		}

		TEST( ClusterDecode, RejectsMixedAsyncRoutes )
		{
			expect_parse_error(
			    "st.async.mmio.release.gpu.global.u32 [%rd], %r;", ".gpu", {} );
			expect_parse_error(
			    "red.async.mmio.release.gpu.add.u64 [%rd], %q;", ".gpu", {} );
			expect_parse_error( "st.async.release.sys.shared::cluster.u32 [%rd], %r;",
			    ".shared::cluster", {} );
			expect_parse_error(
			    "red.async.relaxed.cluster.add.u32 [%rd], %r, [%q];", ".add", {} );
			expect_parse_error(
			    "red.async.release.sys.global.min.u32 [%rd], %r;", ".min", {} );
		}

		TEST( ClusterDecode, RejectsUnsupportedModifiers )
		{
			expect_parse_error(
			    "barrier.cluster.sync;", ".sync", "unsupported modifier '.sync'" );
			expect_parse_error( "barrier.cluster.arrive.acquire;", ".acquire",
			    "unsupported modifier '.acquire'" );
			expect_parse_error(
			    "ld.relaxed.cluster.shared::cluster.cg.v2.u32 {%r, %s}, [%r];", ".cg",
			    "unsupported modifier '.cg'" );
			expect_parse_error( "st.volatile.shared::cluster.cs.u32 [%r], %s;", ".cs",
			    "unsupported modifier '.cs'" );
			expect_parse_error( "st.shared::cluster.wb.release.sys.u32 [%r], %s;",
			    ".release", "unsupported modifier '.release'" );
			expect_parse_error( "ld.weak.shared::cluster.wt.u32 %r, [%s];", ".wt",
			    "unsupported modifier '.wt'" );
			expect_parse_error( "st.shared::cluster.ca.u32 [%r], %s;", ".ca",
			    "unsupported modifier '.ca'" );
			expect_parse_error( "ld.shared::cluster.ca.cs.u32 %r, [%s];", ".cs",
			    "unsupported modifier '.cs'" );
			expect_parse_error( "ld.relaxed.cluster.local.u32 %r, [%r];", ".local",
			    "unsupported modifier '.local'" );
			expect_parse_error( "red.acquire.shared::cluster.add.u32 [%r], %s;",
			    ".acquire", "unsupported modifier '.acquire'" );
			expect_parse_error( "red.shared::cluster.exch.b32 [%r], %s;", ".exch",
			    "unsupported modifier '.exch'" );
			expect_parse_error( "ld.mmio.relaxed.sys.shared::cluster.u32 %r, [%r];",
			    ".mmio", "unsupported modifier '.mmio'" );
			expect_parse_error( "red.async.relaxed.cluster.shared::cluster.mbarrier::"
			                    "complete_tx::bytes.cas.b32 "
			                    "[%r], %s, [%r];",
			    ".cas", "unsupported modifier '.cas'" );
		}

		TEST( ClusterLift, ChecksTypesVersionsAndTargets )
		{
			expect_lift_error( "barrier.cluster.arrive;", "barrier.cluster.arrive",
			    "'barrier.cluster.arrive' requires sm_90 or newer", "9.5", "sm_80" );
			expect_lift_error( "barrier.cluster.arrive.release;",
			    "barrier.cluster.arrive.release",
			    "'barrier.cluster.arrive.release' requires PTX 8.0 or newer", "7.8" );
			expect_lift_error( "mapa.b32 %r, %r, %s;", "mapa.b32",
			    "'mapa.b32' does not support type .b32" );
			expect_lift_error( "getctarank.shared::cluster.b64 %r, %rd;",
			    "getctarank.shared::cluster.b64",
			    "'getctarank.shared::cluster.b64' does not support type .b64" );
			expect_lift_error( "mapa.u32 %r, %rd, %s;", "%rd",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "atom.shared::cluster.min.f32 %r, [%r], %s;",
			    "atom.shared::cluster.min.f32",
			    "'atom.shared::cluster.min.f32' does not support type .f32" );
			expect_lift_error( "atom.shared::cluster.add.s64 %rd, [%r], %q;",
			    "atom.shared::cluster.add.s64",
			    "'atom.shared::cluster.add.s64' does not support type .s64" );
			expect_lift_error( "ld.shared::cluster.v4.u64 {%rd, %q, %rd, %q}, [%r];",
			    "ld.shared::cluster.v4.u64",
			    "'ld.shared::cluster.v4.u64' does not support type .u64" );
			expect_lift_error(
			    "st.async.shared::cluster.mbarrier::complete_tx::bytes.b16 "
			    "[%r], %h, [%s];",
			    "st.async.shared::cluster.mbarrier::complete_tx::bytes.b16",
			    "'st.async.shared::cluster.mbarrier::complete_tx::bytes.b16' does not "
			    "support "
			    "type .b16" );
			expect_lift_error( "ld.shared::cluster.u32 %p, [%r];", "%p",
			    "expected an integer or bit-size register of at least 32 bits" );
			expect_lift_error( "mapa.shared::cluster.u32 %r, %rd, %s;", "%rd",
			    "expected a 32-bit integer or bit-size register" );
		}

		TEST( ClusterLift, ChecksAsyncVersionsTargetsAndSourceWidths )
		{
			expect_lift_error( "st.async.release.gpu.global.b32 [%rd], %r;",
			    "st.async.release.gpu.global.b32", {}, "8.6", "sm_100" );
			expect_lift_error( "red.async.release.sys.add.u32 [%rd], %s;",
			    "red.async.release.sys.add.u32", {}, "8.6", "sm_100" );
			expect_lift_error( "st.async.mmio.release.sys.u16 [%rd], %h;",
			    "st.async.mmio.release.sys.u16", {}, "8.7", "sm_90" );
			expect_lift_error( "red.async.release.gpu.global.add.u64 [%rd], %q;",
			    "red.async.release.gpu.global.add.u64", {}, "8.7", "sm_90" );
			expect_lift_error(
			    ".reg .b128 %w; "
			    "st.async.mbarrier::complete_tx::bytes.b128 [%rd], %w, [%q];",
			    "st.async.mbarrier::complete_tx::bytes.b128", {}, "9.1" );
			expect_lift_error(
			    "st.async.release.sys.b8 [%rd], %h;", "%h", {}, "8.7", "sm_100" );
			expect_lift_error(
			    "red.async.release.sys.add.s64 [%rd], %r;", "%r", {}, "8.7", "sm_100" );
			expect_lift_error( ".reg .b128 %w; st.async.release.sys.b128 [%rd], %w;",
			    "st.async.release.sys.b128", {}, "9.5", "sm_100" );
			expect_lift_error( "red.async.release.gpu.add.f32 [%rd], %r;",
			    "red.async.release.gpu.add.f32", {}, "8.7", "sm_100" );
			expect_lift_error( "red.async.relaxed.cluster.mbarrier::complete_tx::bytes."
			                   "add.s64 [%rd], %q, [%rd];",
			    "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.s64", {} );
		}

		TEST( ClusterLift, PreservesVectorOrdersAndCacheOperators )
		{
			const auto lifted = lift_body(
			    "ld.relaxed.cluster.shared::cluster.v2.u32 {%r, %s}, [%rd];\n"
			    "st.weak.shared::cluster.wt.v2.u32 [%rd+8], {%r, %s};" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& statements = lifted->kernels.front().statements;
			ASSERT_EQ( statements.size(), 2u );
			const auto& load = std::get<ir::cluster_load>( statements[ 0 ].operation );
			EXPECT_EQ( load.order, ir::cluster_order::relaxed );
			EXPECT_EQ( load.scope, ir::cluster_scope::cluster );
			EXPECT_EQ( load.count, 2 );
			EXPECT_EQ( load.destinations[ 1 ].index, 2u );
			const auto& store
			    = std::get<ir::cluster_store>( statements[ 1 ].operation );
			EXPECT_EQ( store.order, ir::cluster_order::weak );
			EXPECT_EQ( store.cache, ir::cluster_cache::wt );
			EXPECT_EQ( store.count, 2 );
		}

		TEST( ClusterLift, KeepsWideClusterScopeDistinctFromTheClusterWindow )
		{
			constexpr std::string_view body
			    = ".reg .b128 %w; ld.acquire.cluster.shared::cta.b128 {%w}, [%r]; "
			      "st.release.cluster.global.b128 [%rd], {%w};";
			expect_lift_error( body, "ld.acquire.cluster.shared::cta.b128",
			    "'ld.acquire.cluster.shared::cta.b128' requires PTX 8.3 or newer",
			    "8.2" );
			expect_lift_error( body, "ld.acquire.cluster.shared::cta.b128",
			    "'ld.acquire.cluster.shared::cta.b128' requires sm_90 or newer", "8.3",
			    "sm_80" );
			const auto output = emit_body( body, "8.3", "sm_90" );
			expect_contains( output, "ld.acquire.cluster.shared::cta.b128 b128_value" );
			expect_contains( output, "st.release.cluster.global.b128 [" );
		}

		TEST( ClusterLift, ChecksWideWindowVersion )
		{
			expect_lift_error( "ld.shared::cluster.ca.b128 %rd, [%r];",
			    "ld.shared::cluster.ca.b128",
			    "'ld.shared::cluster.ca.b128' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error(
			    ".reg .b128 %w; st.release.sys.shared::cluster.b128 [%r], %w;",
			    "st.release.sys.shared::cluster.b128",
			    "'st.release.sys.shared::cluster.b128' requires PTX 8.4 or newer",
			    "8.3" );
		}

		TEST( ClusterLift, ChecksWideAtomicOperandAndScopeGates )
		{
			const std::string regs = ".reg .b128 %a, %b;\n";
			expect_lift_error( regs + "atom.shared::cluster.exch.b128 %a, [%r], %b;",
			    "atom.shared::cluster.exch.b128",
			    "'atom.shared::cluster.exch.b128' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error(
			    regs + "atom.release.sys.shared::cluster.cas.b128 %a, [%r], %a, %b;",
			    "atom.release.sys.shared::cluster.cas.b128",
			    "'atom.release.sys.shared::cluster.cas.b128' requires PTX 8.4 or newer",
			    "8.3" );
			expect_lift_error(
			    regs + "atom.shared::cluster.cas.b128 %a, [%r], %rd, %b;", "%rd", "" );
			expect_lift_error( regs + "atom.shared::cluster.cas.b128 %a, [%r], %b, 1;",
			    "1", "expected a .b128 register" );
			expect_lift_error( regs + "atom.shared::cluster.add.b128 %a, [%r], %b;",
			    "atom.shared::cluster.add.b128", "" );
		}

		TEST( ClusterRender, PreservesWideAtomicOperandsAndDiscardedResult )
		{
			const auto output
			    = emit_body( ".reg .b128 %x, %y;\n"
			                 "@%p atom.acq_rel.cluster.shared::cluster.cas.b128 %x, "
			                 "[%r+16], %x, %y;\n"
			                 "atom.relaxed.sys.shared::cluster.exch.b128 _, [%rd], -1;",
			        "8.4" );
			expect_contains( output, "atom.acq_rel.cluster.shared::cluster.cas.b128 " );
			expect_contains(
			    output, "atom.relaxed.sys.shared::cluster.exch.b128 _, [" );
			expect_contains( output, "mov.b128 {%0, %1}" );
		}

		TEST( ClusterRender, PreservesDiscardedAtomInsteadOfReducing )
		{
			const auto output = emit_body(
			    "atom.acquire.cluster.shared::cluster.add.u32 _, [%r], %s;\n"
			    "atom.shared::cluster.cas.b64 _, [%r], %rd, %q;\n"
			    "atom.shared::cluster.add.noftz.f16 _, [%r], %h;\n"
			    "red.shared::cluster.add.u32 [%r], %s;" );
			expect_contains(
			    output, "atom.acquire.cluster.shared::cluster.add.u32 _, [%0], %1;" );
			expect_contains( output, "atom.shared::cluster.cas.b64 _, [%0], %1, %2;" );
			expect_contains(
			    output, "atom.shared::cluster.add.noftz.f16 _, [%0], %1;" );
			expect_contains( output, "red.shared::cluster.add.u32 [%0], %1;" );
		}

		TEST( ClusterLift, LowersAddressingToClusterNodes )
		{
			const auto lifted
			    = lift_body( "mapa.shared::cluster.u64 %rd, %q, 3;\n"
			                 "getctarank.shared::cluster.u32 %r, cells;\n"
			                 "isspacep.shared::cluster %p, %rd;\n"
			                 "mapa.u32 %r, %s, %r;\n"
			                 "getctarank.shared::cluster.u64 %r, cells;" );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 5u );
			const auto value = [ & ]( std::size_t index ) -> const ir::expression&
			{
				const auto& assign
				    = std::get<ir::assign>( kernel.statements[ index ].operation );
				return kernel.expressions[ assign.value.index ];
			};
			const auto& map = std::get<ir::cluster_map>( value( 0 ).operation );
			EXPECT_TRUE( map.shared_window );
			EXPECT_EQ( value( 0 ).type, ir::width::b64 );
			const auto& window_rank
			    = std::get<ir::cluster_rank>( value( 1 ).operation );
			EXPECT_TRUE( window_rank.shared_window );
			EXPECT_EQ( window_rank.address_type, ir::width::b32 );
			EXPECT_EQ( value( 2 ).type, ir::width::b1 );
			EXPECT_TRUE( std::holds_alternative<ir::cluster_space_test>(
			    value( 2 ).operation ) );
			EXPECT_FALSE(
			    std::get<ir::cluster_map>( value( 3 ).operation ).shared_window );
			EXPECT_EQ( value( 3 ).type, ir::width::b32 );
			EXPECT_EQ( std::get<ir::cluster_rank>( value( 4 ).operation ).address_type,
			    ir::width::b64 );
		}

		TEST( ClusterRender, SpellsClusterOperations )
		{
			const auto output = emit_body( "mov.u32 %r, %cluster_ctaid.y;\n"
			                               "mov.pred %p, %is_explicit_cluster;\n"
			                               "barrier.cluster.arrive.release;\n"
			                               "barrier.cluster.wait.aligned;\n"
			                               "fence.cluster;\n"
			                               "mapa.u64 %rd, %q, %s;\n"
			                               "mapa.shared::cluster.u32 %r, %r, %s;\n"
			                               "getctarank.shared::cluster.u32 %r, %s;\n"
			                               "getctarank.u64 %r, %rd;\n"
			                               "cvta.shared::cluster.u64 %rd, %q;\n"
			                               "isspacep.shared::cluster %p, %rd;\n"
			                               "ld.acquire.cluster.global.u32 %r, [%rd];\n"
			                               "st.release.cluster.shared.u32 [%r], %s;\n"
			                               "mapa.u32 %r, %s, %r;\n"
			                               "getctarank.u32 %r, %s;\n"
			                               "getctarank.shared::cluster.u64 %r, %rd;" );
			expect_contains( output, "cuda::ptx::get_sreg_cluster_ctaid_y()" );
			expect_contains( output, "cuda::ptx::get_sreg_is_explicit_cluster()" );
			expect_contains(
			    output, "cuda::ptx::barrier_cluster_arrive(cuda::ptx::sem_release)" );
			expect_contains( output,
			    "asm volatile(\"barrier.cluster.wait.aligned;\" ::: \"memory\")" );
			expect_contains( output,
			    "__nv_atomic_thread_fence(__NV_ATOMIC_ACQ_REL, "
			    "__NV_THREAD_SCOPE_CLUSTER)" );
			expect_contains( output, "__cluster_map_shared_rank(" );
			expect_contains( output, "asm(\"mapa.shared::cluster.u32 %0, %1, %2;\"" );
			expect_contains( output,
			    "cuda::ptx::getctarank(cuda::ptx::space_cluster, "
			    "__cvta_shared_to_generic(" );
			expect_contains( output, "__cluster_query_shared_rank(" );
			expect_contains( output, "asm(\"cvta.shared::cluster.u64 %0, %1;\"" );
			expect_contains( output, "__isClusterShared(" );
			expect_contains(
			    output, "__NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_CLUSTER)" );
			expect_contains( output,
			    "__nv_atomic_store_n(static_cast<std::uint32_t*>("
			    "__cvta_shared_to_generic(" );
			expect_contains( output, "asm(\"mapa.u32 %0, %1, %2;\"" );
			expect_contains( output, "asm(\"getctarank.u32 %0, %1;\"" );
			expect_contains( output, "asm(\"getctarank.shared::cluster.u64 %0, %1;\"" );
		}

		TEST( ClusterRender, KeepsWindowVectorsAndWideScalarsIntact )
		{
			const auto output = emit_body(
			    ".reg .b128 %w; .reg .b32 %x, %y;\n"
			    "ld.weak.shared::cluster.lu.v4.s8 {%r, %s, %x, %y}, [%rd];\n"
			    "st.release.cluster.shared::cluster.v2.b32 [%rd], {%r, %s};\n"
			    "ld.volatile.shared::cluster.v2.u64 {%rd, %q}, [%r];\n"
			    "ld.acquire.sys.shared::cluster.b128 %w, [%s];\n"
			    "st.shared::cluster.wb.b128 [%s], %w;" );
			expect_contains(
			    output, "ld.weak.shared::cluster.lu.v4.s8 {%0, %1, %2, %3}, [%4];" );
			expect_contains(
			    output, "st.release.cluster.shared::cluster.v2.b32 [%0], {%1, %2};" );
			expect_contains(
			    output, "ld.volatile.shared::cluster.v2.u64 {%0, %1}, [%2];" );
			expect_contains(
			    output, "ld.acquire.sys.shared::cluster.b128 b128_value, [%2];" );
			expect_contains( output, "st.shared::cluster.wb.b128 [%0], b128_value;" );
		}

		TEST( ClusterRender, SpellsSharedClusterAccessesAsIdenticalAsm )
		{
			const auto output = emit_body(
			    "ld.relaxed.gpu.shared::cluster.s8 %r, [%r+4];\n"
			    "ld.shared::cluster.v2.u32 {%r, %s}, [%rd];\n"
			    "st.volatile.shared::cluster.u8 [%r], %h;\n"
			    "atom.acq_rel.cluster.shared::cluster.cas.b32 %r, [%r], %s, %r;\n"
			    "red.shared::cluster.add.u64 [%r], %rd;\n"
			    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 "
			    "[%r], %s, [%r];\n"
			    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 "
			    "[%r], {%r, %s}, [%r];\n"
			    "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::"
			    "bytes.min.s32 [%r], %s, [%r];" );
			expect_contains( output,
			    "asm volatile(\"ld.relaxed.gpu.shared::cluster.s8 %0, [%1];\"" );
			expect_contains(
			    output, "asm volatile(\"ld.shared::cluster.v2.u32 {%0, %1}, [%2];\"" );
			expect_contains(
			    output, "asm volatile(\"st.volatile.shared::cluster.u8 [%0], %1;\"" );
			expect_contains( output,
			    "asm volatile(\"atom.acq_rel.cluster.shared::cluster.cas.b32 %0, [%1], "
			    "%2, %3;\"" );
			expect_contains(
			    output, "asm volatile(\"red.shared::cluster.add.u64 [%0], %1;\"" );
			expect_contains(
			    output, "cuda::ptx::st_async(static_cast<std::uint32_t*>(" );
			expect_contains( output,
			    "asm "
			    "volatile(\"st.async.shared::cluster.mbarrier::complete_tx::bytes.v2."
			    "u32 "
			    "[%0], {%1, %2}, [%3];\"" );
			expect_contains( output,
			    "cuda::ptx::red_async(cuda::ptx::op_min, "
			    "static_cast<std::int32_t*>(" );
		}

		TEST( ClusterRender, KeepsGenericAsyncAddressesAndCompletion )
		{
			const auto output = emit_body(
			    "st.async.weak.mbarrier::complete_tx::bytes.v2.b32 [%rd], {%r, %s}, "
			    "[%q];\n"
			    "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.xor.b32 "
			    "[%rd], %r, [%q];",
			    "8.1" );
			expect_contains( output,
			    "st.async.weak.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, "
			    "[%3];" );
			expect_contains( output,
			    "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.xor.b32 "
			    "[%0], %1, [%2];" );
			EXPECT_EQ( output.find( "__cvta_shared_to_generic" ), std::string::npos );
		}

		TEST( ClusterLift, RejectsWideAsyncLiteralsWithShortCompletion )
		{
			constexpr auto message
			    = "st.async.b128 requires a register: a literal completes only 8 bytes";
			expect_lift_error(
			    "st.async.shared::cluster.mbarrier::complete_tx::bytes.b128 "
			    "[%r], -1, [%s];",
			    "-1", message );
			expect_lift_error( "st.async.weak.mbarrier::complete_tx::bytes.b128 "
			                   "[%rd], 0, [%q];",
			    "0", message );
		}

		TEST( ClusterRender, StagesWideAsyncStoresInsideGuard )
		{
			const auto output = emit_body(
			    ".reg .b128 %w;\n"
			    "@%p st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b128 "
			    "[%r], %w, [%s];\n"
			    "st.async.mbarrier::complete_tx::bytes.b128 [%rd], %w, [%q];",
			    "9.2" );
			expect_contains(
			    output, "if (kd_r0) { const ulonglong2 kd_value = kd_r6;" );
			expect_contains( output,
			    "mov.b128 b128_value, {%1, %2}; st.async.weak.shared::cluster."
			    "mbarrier::complete_tx::bytes.b128 [%0], b128_value, [%3];" );
			expect_contains( output,
			    "st.async.mbarrier::complete_tx::bytes.b128 "
			    "[%0], b128_value, [%3];" );
			expect_contains( output, "\"l\"(kd_value.x), \"l\"(kd_value.y), \"l\"(" );
		}

		TEST( ClusterRender, PreservesReleaseScopeAndExactByteRegisters )
		{
			const auto output
			    = emit_body( ".reg .b8 %byte;\n"
			                 "@!%p st.async.mmio.release.sys.global.u8 [%rd], %byte;\n"
			                 "st.async.release.gpu.b8 [%q], 7;\n"
			                 "st.async.sys.release.global.s16 [%rd], %h;\n"
			                 "red.async.mmio.release.sys.add.s64 [%rd], %q;\n"
			                 "@%p red.async.release.gpu.global.add.u32 [%rd], %r;\n"
			                 "red.async.release.sys.add.s32 [%q], %s;",
			        "8.7", "sm_100" );
			expect_contains( output,
			    "if (!kd_r0) asm volatile(\"{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; "
			    "st.async.mmio.release.sys.global.u8 [%0], lo; }\"" );
			expect_contains( output, "st.async.release.gpu.b8 [%0], lo; }\"" );
			expect_contains( output, "st.async.release.sys.global.s16 [%0], %1;\"" );
			expect_contains( output, "red.async.mmio.release.sys.add.s64 [%0], %1;\"" );
			expect_contains( output,
			    "if (kd_r0) asm volatile(\"red.async.release.gpu.global.add.u32 [%0], "
			    "%1;\"" );
			expect_contains( output, "red.async.release.sys.add.s32 [%0], %1;\"" );
			EXPECT_EQ( output.find( "mbarrier" ), std::string::npos );
		}

		std::string directive_module( std::string_view directives, std::string_view target,
		    std::string_view version = "9.5" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n"
			    + std::string( directives ) + "\n{\nret;\n}\n";
		}

		std::expected<std::string, diagnostic> emit_directives(
		    std::string_view directives, std::string_view target = "sm_90" )
		{
			const auto parsed = parse_module( directive_module( directives, target ) );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			const auto lifted = lift( *parsed );
			if ( !lifted )
			{
				return std::unexpected( lifted.error() );
			}
			return cuda::emit_cuda( *lifted );
		}

		TEST( ClusterDirectives, SpellsClusterDimsAndClusterRankBounds )
		{
			const auto dims
			    = emit_directives( ".explicitcluster\n.reqnctapercluster 2, 1, 2" );
			ASSERT_TRUE( dims ) << dims.error().message;
			expect_contains(
			    *dims, "__global__ void __cluster_dims__(2, 1, 2) kernel(" );
			const auto implicit_shape = emit_directives( ".explicitcluster" );
			ASSERT_TRUE( implicit_shape ) << implicit_shape.error().message;
			expect_contains(
			    *implicit_shape, "__global__ void __cluster_dims__() kernel(" );
			const auto rank = emit_directives( ".maxntid 128\n.maxclusterrank 4" );
			ASSERT_TRUE( rank ) << rank.error().message;
			expect_contains(
			    *rank, "__global__ void __launch_bounds__(128, 0, 4) kernel(" );
		}

		constexpr auto cluster_grid
		    = ".blocksareclusters\n.reqntid 8, 2, 2\n.reqnctapercluster 2, 1, 1";

		TEST( ClusterDirectives, PreservesBothBlockSizeTuplesAtPtxNine )
		{
			const auto text = directive_module( cluster_grid, "sm_90", "9.0" );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			ASSERT_EQ( parsed->entries.size(), 1u );
			const auto& performance = parsed->entries.front().performance;
			ASSERT_TRUE( performance.blocks_are_clusters );
			const auto span = *performance.blocks_are_clusters;
			EXPECT_EQ( text.substr( span.offset, span.length ), ".blocksareclusters" );
			EXPECT_FALSE( performance.explicit_cluster );
			const auto lifted = lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted ) << emitted.error().message;
			expect_contains( *emitted,
			    "__global__ void __block_size__((8, 2, 2), (2, 1, 1)) kernel(" );
			EXPECT_EQ( emitted->find( "__cluster_dims__" ), std::string::npos );
			EXPECT_EQ( emitted->find( "__launch_bounds__" ), std::string::npos );
		}

		TEST( ClusterDirectives, CombinesBlockSizeWithOccupancyOrRegisterLimits )
		{
			const auto bounds = emit_directives(
			    ".reqntid 4, 8, 1\n.explicitcluster\n"
			    ".reqnctapercluster 1, 1, 2\n.blocksareclusters\n.minnctapersm 2" );
			ASSERT_TRUE( bounds ) << bounds.error().message;
			expect_contains( *bounds,
			    "__launch_bounds__(32, 2) __block_size__((4, 8, 1), (1, 1, 2)) "
			    "kernel(" );
			EXPECT_EQ( bounds->find( "__cluster_dims__" ), std::string::npos );
			const auto registers
			    = emit_directives( std::string( cluster_grid ) + "\n.maxnreg 64" );
			ASSERT_TRUE( registers ) << registers.error().message;
			expect_contains( *registers,
			    "__maxnreg__(64) __block_size__((8, 2, 2), (2, 1, 1)) kernel(" );
		}

		TEST( ClusterDirectives, RejectsInvalidClusterGridContractsAtLift )
		{
			const auto reject =
			    []( std::string_view directives, std::string_view message,
			        std::string_view target = "sm_90", std::string_view version = "9.0",
			        std::string_view offending = ".blocksareclusters" )
			{
				SCOPED_TRACE( directives );
				const auto text = directive_module( directives, target, version );
				const auto parsed = parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = lift( *parsed );
				ASSERT_FALSE( lifted );
				EXPECT_EQ( lifted.error().message, message );
				EXPECT_EQ( lifted.error().span.offset, text.find( offending ) );
			};
			constexpr auto missing = "'.blocksareclusters' requires '.reqntid' and "
			                         "'.reqnctapercluster'";
			reject( ".blocksareclusters\n.reqnctapercluster 2, 1, 1", missing );
			reject( ".blocksareclusters\n.reqntid 8, 2, 2", missing );
			reject( std::string( cluster_grid ) + "\n.maxclusterrank 2",
			    "'.blocksareclusters' and '.maxclusterrank' cannot both be specified",
			    "sm_90", "9.0", ".maxclusterrank" );
			reject( cluster_grid, "'.blocksareclusters' requires PTX 9.0 or newer",
			    "sm_90", "8.8" );
			reject(
			    cluster_grid, "'.blocksareclusters' requires sm_90 or newer", "sm_80" );
		}

		TEST( ClusterDirectives, RejectsDuplicateAndDeviceFunctionClusterGrids )
		{
			const auto text = directive_module(
			    std::string( cluster_grid ) + "\n.blocksareclusters", "sm_90" );
			const auto duplicate = parse_module( text );
			ASSERT_FALSE( duplicate );
			EXPECT_EQ(
			    duplicate.error().span.offset, text.rfind( ".blocksareclusters" ) );
			const auto function = parse_module(
			    ".version 9.0\n.target sm_90\n.address_size 64\n.func f()\n"
			    ".blocksareclusters\n{ ret; }\n.visible .entry kernel() { ret; }\n" );
			ASSERT_TRUE( function ) << function.error().message;
			const auto lifted = lift( *function );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message,
			    "'.blocksareclusters' is only allowed on kernels" );
		}

		TEST( ClusterDirectives, RejectsDirectivesWithoutAnExactSpelling )
		{
			const auto expect_error
			    = []( std::string_view directives, std::string_view message,
			          std::string_view target = "sm_90" )
			{
				const auto emitted = emit_directives( directives, target );
				ASSERT_FALSE( emitted ) << directives;
				EXPECT_EQ( emitted.error().message, message );
			};
			expect_error( ".reqnctapercluster 2",
			    "'.reqnctapercluster' without '.explicitcluster' is unsupported" );
			expect_error( ".maxclusterrank 4",
			    "'.maxclusterrank' without a thread limit is unsupported" );
			expect_error( ".explicitcluster",
			    "'.explicitcluster' requires sm_90 or newer", "sm_80" );
		}
	}
}
