#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include "ptx/instruction_table.hh"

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
		// Variable indices: %p 0, %r 1, %rd 2, %h 3, %x 4, %y 5.
		constexpr std::string_view declarations = ".reg .pred %p; .reg .b32 %r; .reg .b64 "
		                                          "%rd; .reg .b16 %h; .reg .s32 %x, %y;\n"
		                                          ".shared .align 128 .b8 buf[256];\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_100" )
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
		    std::string_view target = "sm_100" )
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

		TEST( BulkLift, ReadsAlignedTensorMapsFromKernelParameters )
		{
			const auto text
			    = ".version 9.5\n.target sm_120a\n.address_size 64\n"
			      ".visible .entry probe(.param .align 64 .b8 maps[256]) {\n"
			      ".reg .pred %p;\n"
			      "prefetch.param.tensormap [maps];\n"
			      "tensormap.query.alloc_class_large.param::entry.b1024 %p, "
			      "[maps+128];\n"
			      "ret;\n}";
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_TRUE( lifted->kernels.front().parameters.front().grid_constant );
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output, "__grid_constant__" );
			expect_contains( *output, "tensormap.query.alloc_class_large.param.b1024" );
			expect_contains( *output, "__cvta_generic_to_grid_constant(" );
			const auto misaligned = parse_module(
			    ".version 9.5\n.target sm_90\n.address_size 64\n"
			    ".visible .entry probe(.param .align 64 .b8 maps[256]) {\n"
			    "prefetch.param.tensormap [maps+8];\nret;\n}" );
			ASSERT_TRUE( misaligned ) << misaligned.error().message;
			const auto rejected = lift( *misaligned );
			ASSERT_FALSE( rejected );
			EXPECT_EQ( rejected.error().message,
			    "tensor map requires a 64-byte-aligned parameter address" );
			expect_lift_error(
			    "tensormap.query.alloc_class_large.param.b1024 %p, [ptr];", "ptr",
			    "parameter load is outside the declared parameter", "9.5", "sm_120a" );
			expect_lift_error(
			    "tensormap.query.alloc_class_large.const.b1024 %p, [%r];", "%r",
			    "expected a 64-bit address register", "9.5", "sm_120a" );
			expect_parse_error( "tensormap.replace.tile.rank.const.b1024.b32 [%rd], 1;",
			    ".const", "unsupported modifier '.const'" );
		}

		TEST( BulkDecode, DecodesRoutesReductionsAndTensors )
		{
			const std::string_view body = "cp.async.bulk.shared::cluster.global."
			                              "mbarrier::complete_tx::bytes [buf], "
			                              "[%rd], 32, [%r];\n"
			                              "cp.async.bulk.global.shared::cta.bulk_group."
			                              "cp_mask [%rd], [%r], %r, %h;\n"
			                              "cp.reduce.async.bulk.global.shared::cta."
			                              "bulk_group.add.noftz.bf16 [%rd], "
			                              "[%r], 16;\n"
			                              "cp.async.bulk.wait_group.read 2;\n"
			                              "fence.proxy.async.shared::cluster;\n"
			                              "cp.async.bulk.tensor.2d.global.shared::cta."
			                              "tile.bulk_group [%rd, {%x, %y}], "
			                              "[%r];\n"
			                              "cp.async.bulk.prefetch.tensor.1d.L2.global."
			                              "L2::cache_hint [%rd, {%x}], %rd;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 7u );

			const auto& copy = std::get<bulk_copy>( instructions[ 0 ].operation );
			EXPECT_EQ( copy.route, bulk_route::cluster_from_global );
			EXPECT_TRUE( std::holds_alternative<symbol_id>( copy.destination.base ) );
			ASSERT_TRUE( copy.barrier );
			EXPECT_FALSE( copy.byte_mask );

			const auto& masked = std::get<bulk_copy>( instructions[ 1 ].operation );
			EXPECT_EQ( masked.route, bulk_route::global_from_cta );
			EXPECT_FALSE( masked.barrier );
			EXPECT_TRUE( masked.byte_mask );

			const auto& reduce = std::get<bulk_reduce>( instructions[ 2 ].operation );
			EXPECT_EQ( reduce.operation, bulk_reduction::add );
			EXPECT_TRUE( reduce.no_flush );
			EXPECT_EQ( reduce.type, ( scalar_type{ type_class::brain_float, 16 } ) );

			EXPECT_TRUE( std::get<bulk_wait>( instructions[ 3 ].operation ).read );
			const auto& fence = std::get<proxy_fence>( instructions[ 4 ].operation );
			EXPECT_EQ( fence.space, memory_space::shared );
			EXPECT_TRUE( fence.cluster );

			const auto& store = std::get<tensor_copy>( instructions[ 5 ].operation );
			EXPECT_EQ( store.dimensions, 2u );
			EXPECT_EQ( store.mode, tensor_mode::tile );
			EXPECT_EQ( store.route, bulk_route::global_from_cta );
			EXPECT_EQ( store.tensor.coordinates.count, 2u );
			EXPECT_FALSE( store.barrier );

			const auto& prefetch
			    = std::get<tensor_prefetch>( instructions[ 6 ].operation );
			EXPECT_EQ( prefetch.dimensions, 1u );
			EXPECT_EQ( prefetch.mode, tensor_mode::implicit_tile );
			EXPECT_TRUE( prefetch.policy );
		}

		TEST( BulkDecode, LocatesUnsupportedModifiers )
		{
			expect_parse_error(
			    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
			    ".multicast::cluster [%r], [%rd], 16, [%r], %h;",
			    ".multicast::cluster", "unsupported modifier '.multicast::cluster'" );
			expect_parse_error(
			    "cp.async.bulk.shared::cluster.shared::cta.mbarrier::"
			    "complete_tx::bytes.L2::cache_hint [%r], [%r], 16, [%r], %rd;",
			    ".L2::cache_hint", "unsupported modifier '.L2::cache_hint'" );
			expect_parse_error(
			    "cp.async.bulk.shared::cluster.global.mbarrier::"
			    "complete_tx::bytes.ignore_oob [%r], [%rd], 16, 1, 2, [%r];",
			    ".ignore_oob", "unsupported modifier '.ignore_oob'" );
			expect_parse_error( "cp.async.bulk.tensor.6d.global.shared::cta.bulk_group "
			                    "[%rd, {%x}], [%r];",
			    ".6d", "unsupported modifier '.6d'" );
			expect_parse_error( "cp.reduce.async.bulk.shared::cluster.shared::cta."
			                    "mbarrier::complete_tx::bytes.L2::cache_hint"
			                    ".add.u32 [%r], [%r], 16, [%r], %rd;",
			    ".L2::cache_hint", "unsupported modifier '.L2::cache_hint'" );
			expect_parse_error(
			    "cp.async.bulk.wait_group.read.sync_restrict::proxy::async 0;",
			    ".sync_restrict::proxy::async",
			    "unsupported modifier '.sync_restrict::proxy::async'" );
			expect_parse_error( "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group "
			                    "[%rd, {%x}], [%r];",
			    "{%x}", "expected 2 vector elements" );
			expect_parse_error(
			    "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4."
			    "mbarrier::complete_tx::bytes [%r], [%rd, {%x, %y}], [%r];",
			    "{%x, %y}", "expected 5 vector elements" );
			expect_parse_error( "st.bulk.weak.global [%rd], 64, 0;", ".global",
			    "unsupported modifier '.global'" );
			expect_parse_error(
			    "tensormap.replace.tile.global_address.shared.b1024.b64 [%r], %rd;",
			    ".shared", "unsupported modifier '.shared'" );
		}

		TEST( BulkDecode, DecodesWaveSixForms )
		{
			const std::string_view body
			    = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
			      ".multicast::cluster::16b.L2::cache_hint [%r], [%rd], 16, [%r], %h, "
			      "%rd;\n"
			      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes."
			      "ignore_oob "
			      "[%r], [%rd], 32, 3, %r, [%r];\n"
			      "cp.reduce.async.bulk.relaxed.cluster.global.shared::cta.bulk_group"
			      ".L2::cache_hint.min.s32 [%rd], [%r], 16, %rd;\n"
			      "cp.async.bulk.tensor.3d.shared::cta.global.im2col.mbarrier::"
			      "complete_tx::"
			      "bytes [%r], [%rd, {%x, %y, %x}], [%r], {%h};\n"
			      "st.bulk.weak.shared::cta [%r], 64, 0;\n"
			      "tensormap.replace.tile.box_dim.global.b1024.b32 [%rd], 1, %r;\n"
			      "fence.proxy.tensormap::generic.acquire.gpu [%rd], 128;\n"
			      "cp.reduce.async.bulk.relaxed.cluster.shared::cluster.shared::cta"
			      ".mbarrier::complete_tx::bytes.min.s32 [%r], [%r], 16, [%r];";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 8u );
			const auto& multicast = std::get<bulk_copy>( instructions[ 0 ].operation );
			EXPECT_EQ( multicast.multicast, bulk_multicast::cluster_16b );
			EXPECT_TRUE( multicast.cta_mask );
			EXPECT_TRUE( multicast.policy );
			const auto& ignored = std::get<bulk_copy>( instructions[ 1 ].operation );
			EXPECT_TRUE( ignored.ignore_oob );
			EXPECT_TRUE(
			    ignored.ignore_left && ignored.ignore_right && ignored.barrier );
			const auto& reduce = std::get<bulk_reduce>( instructions[ 2 ].operation );
			EXPECT_EQ( reduce.route, bulk_route::global_from_cta );
			EXPECT_EQ( reduce.scope, atomic_scope::cluster );
			EXPECT_TRUE( reduce.hinted && reduce.policy );
			const auto& im2col = std::get<tensor_copy>( instructions[ 3 ].operation );
			EXPECT_EQ( im2col.mode, tensor_mode::im2col );
			EXPECT_EQ( im2col.im2col.count, 1u );
			EXPECT_TRUE( std::get<bulk_store>( instructions[ 4 ].operation ).weak );
			const auto& replace
			    = std::get<tensormap_replace>( instructions[ 5 ].operation );
			EXPECT_EQ( replace.field, tensormap_field::box_dim );
			EXPECT_EQ( replace.space, memory_space::global );
			EXPECT_TRUE( replace.ordinal && replace.value );
			EXPECT_TRUE(
			    std::get<tensormap_fence>( instructions[ 6 ].operation ).acquire );
			const auto& cluster = std::get<bulk_reduce>( instructions[ 7 ].operation );
			EXPECT_EQ( cluster.route, bulk_route::cluster_from_cta );
			EXPECT_EQ( cluster.scope, atomic_scope::cluster );
			EXPECT_TRUE( cluster.barrier );
			EXPECT_FALSE( cluster.hinted );
		}

		TEST( BulkLift, AppliesWaveSixTargetsAndOperands )
		{
			expect_lift_error(
			    "tensormap.replace.tile.rank.shared::cta.b1024.b32 [%r], %r;",
			    "tensormap.replace.tile.rank.shared::cta.b1024.b32",
			    "'tensormap.replace.tile.rank.shared::cta.b1024.b32' requires target "
			    "sm_90a, sm_100a, sm_101a, sm_110a, sm_120a, sm_100f, sm_110f or "
			    "sm_120f",
			    "9.5", "sm_120" );
			expect_lift_error(
			    "tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 "
			    "[%r], 4;",
			    "4", "swizzle_mode 4 requires PTX 8.8 and target sm_103a or sm_107a",
			    "9.5", "sm_120a" );
			expect_lift_error( "tensormap.replace.tile.box_dim.shared::cta.b1024.b32 "
			                   "[%r], 5, %r;",
			    "5", "the tensor-map field ordinal must be an integer in [0, 4]", "9.5",
			    "sm_120a" );
			// ptxas only assembles 64-bit address registers for tensormap.query.
			expect_lift_error(
			    "tensormap.query.alloc_class_large.shared::cta.b1024 %p, [%r];", "%r",
			    "expected a 64-bit address register", "9.5", "sm_120a" );
			expect_lift_error(
			    "st.bulk [%rd], 64, 1;", "1", "st.bulk requires an initval of 0" );
			expect_lift_error( "st.bulk [%rd], 20, 0;", "20",
			    "st.bulk size must be a multiple of 8 up to 16777216" );
			expect_lift_error(
			    "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic"
			    ".release.gpu.sync.aligned [%rd], [%r], 64;",
			    "64", "tensormap.cp_fenceproxy requires a size of 128" );
			expect_lift_error(
			    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
			    ".ignore_oob [%r], [%rd], 32, 16, 0, [%r];",
			    "16", "ignored byte counts must lie in [0, 15]" );
			expect_lift_error(
			    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
			    ".mbarrier::report::disabled [%r], [%rd], 16, [%r];",
			    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
			    ".mbarrier::report::disabled",
			    "'cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
			    ".mbarrier::report::disabled' requires target sm_107f" );
			expect_lift_error(
			    "cp.async.bulk.tensor.1d.shared::cta.global.im2col.mbarrier::"
			    "complete_tx::bytes [%r], [%rd, {%x}], [%r];",
			    "[%rd, {%x}]", "the load mode does not support .1d tensors" );
		}

		TEST( BulkDecode, LocatesTensorOverrideGrammarErrors )
		{
			const std::string prefix = "cp.async.bulk.prefetch.tensor.2d.L2.global";
			expect_parse_error(
			    prefix + ".override::global_dim_stride [%rd, {%x, %y}];",
			    ".override::global_dim_stride",
			    "unsupported modifier '.override::global_dim_stride'" );
			const auto address = prefix + ".override::global_address";
			expect_parse_error(
			    address + ".override::global_dim [%rd, %rd, {%h}, {0, 0}];",
			    ".override::global_dim",
			    "unsupported modifier '.override::global_dim'" );
			expect_parse_error( "cp.async.bulk.tensor.1d.global.shared::cta.bulk_group."
			                    "override::global_address.override::global_dim_stride "
			                    "[%rd, %rd, {%h}, {0}], [%r];",
			    ".override::global_dim_stride",
			    "unsupported modifier '.override::global_dim_stride'" );
			const auto attributes = address + ".override::global_dim_stride ";
			expect_parse_error( attributes + "[%rd, %rd, {%h}, {%r}, %h, {0, 0}];",
			    "{%h}", "expected 2 vector elements" );
			expect_parse_error( "cp.async.bulk.prefetch.tensor.3d.L2.global.override::"
			                    "global_address.override::global_dim_stride "
			                    "[%rd, %rd, {%h, %h, %h}, {%r}, %h, {0, 0, 0}];",
			    "{%r}", "expected 2 vector elements" );
		}

		TEST( BulkLift, ChecksTensorOverrideTargetsModesAndOperands )
		{
			const std::string name = "cp.async.bulk.prefetch.tensor.2d.L2.global"
			                         ".override::global_address";
			const auto body = name + " [%rd, %rd, {%x, %y}];";
			expect_lift_error( body, name, "'" + name + "' requires PTX 9.4 or newer",
			    "9.3", "sm_100" );
			expect_lift_error( body, name, "'" + name + "' requires target sm_107f",
			    "9.5", "sm_120a" );
			expect_lift_error( name + " [%rd, %r, {%x, %y}];", "%r",
			    "expected a 64-bit register", "9.4", "sm_107f" );
			const auto attributes = name + ".override::global_dim_stride ";
			expect_lift_error( attributes + "[%rd, %rd, {%x, %y}, {%r}, %h, {0, 0}];",
			    "%x", "tensor sizes require 8-bit or 16-bit registers", "9.4",
			    "sm_107f" );
			expect_lift_error( ".reg .b8 %v;\n" + attributes
			        + "[%rd, %rd, {%h, %v}, {%r}, %h, {0, 0}];",
			    "%v", "expected a 16-bit register", "9.4", "sm_107f" );
			expect_lift_error( attributes + "[%rd, %rd, {%h, %h}, {%rd}, %h, {0, 0}];",
			    "%rd", "expected a 32-bit register", "9.4", "sm_107f" );
			expect_lift_error( attributes + "[%rd, %rd, {%h, %h}, {%x}, %r, {0, 0}];",
			    "%r", "expected a 16-bit register", "9.4", "sm_107f" );
			expect_lift_error( attributes + "[%rd, %rd, {%h, %h}, {%x}, %h, {0, 7}];",
			    "7", "tensor attribute overrides require zero coordinates", "9.4",
			    "sm_107f" );
			constexpr std::string_view message
			    = "tensor attribute overrides require tile "
			      "mode and either no multicast or "
			      ".multicast::cluster::32b";
			for ( const std::string mask :
			    { ".multicast::cluster", ".multicast::cluster::16b" } )
			{
				expect_lift_error( "cp.async.bulk.tensor.1d.shared::cluster.global."
				                   "mbarrier::complete_tx::bytes"
				        + mask
				        + ".override::global_address.override::global_dim "
				          "[%r], [%rd, %rd, {%h}, {0}], [%r], %h;",
				    ".override::global_dim", message, "9.4", "sm_107f" );
			}
			expect_lift_error(
			    "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add."
			    "im2col_no_offs.bulk_group.override::global_address."
			    "override::global_dim_stride "
			    "[%rd, %rd, {%h, %h, %h}, {%r, %r}, %h, {0, 0, 0}], [%r];",
			    ".override::global_dim_stride", message, "9.4", "sm_107f" );
		}

		TEST( BulkRender, PreservesTensorOverridesAndOperandOrder )
		{
			const auto parsed = parse_module( module_text(
			    ".reg .b8 %v;\n"
			    "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::"
			    "complete_tx::bytes"
			    ".mbarrier::report::validity::per_element::ff.multicast::cluster::32b"
			    ".cta_group::2.L2::cache_hint.override::global_address.override::"
			    "global_dim_stride "
			    "[%r], [%rd, %rd, {%v, %v, %v, %v, %v}, {%x, %y, %x, %y}, %h, "
			    "{0, 0, 0, 0, 0}], [%r], %x, %rd;\n"
			    "cp.reduce.async.bulk.tensor.1d.global.shared::cta.min.bulk_group."
			    "override::global_address.override::global_dim [%rd, %rd, {%h}, {0}], "
			    "[%r];\n"
			    "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::evict_last."
			    "override::global_address.override::global_dim_stride "
			    "[%rd, %rd, {%h, %h}, {%r}, %h, {%x, 0}];\n"
			    "cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group."
			    "override::global_address [%rd, %rd, {-1}], [%r];",
			    "9.4", "sm_107f" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			const auto& tensor
			    = std::get<ir::tensor_copy>( kernel.statements.front().operation )
			          .tensor;
			ASSERT_TRUE( tensor.global_address );
			ASSERT_TRUE( tensor.attributes );
			EXPECT_EQ( kernel.expressions[ tensor.global_address->index ].type,
			    ir::width::b64 );
			EXPECT_EQ( kernel.expressions[ tensor.attributes->sizes[ 4 ].index ].type,
			    ir::width::b8 );
			EXPECT_EQ(
			    kernel.expressions[ tensor.attributes->lower_strides[ 3 ].index ].type,
			    ir::width::b32 );
			EXPECT_EQ(
			    kernel.expressions[ tensor.attributes->upper_strides.index ].type,
			    ir::width::b16 );
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output,
			    ".cta_group::2.L2::cache_hint.override::global_address."
			    "override::global_dim_stride [%0], [%1, %2, "
			    "{%3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, "
			    "{%13, %14, %15, %16, %17}], [%18], %19, %20;" );
			expect_contains( *output,
			    ".min.bulk_group.override::global_address."
			    "override::global_dim [%0, %1, {%2}, {%3}], [%4];" );
			expect_contains( *output,
			    "cuda::ptx::cp_async_bulk_prefetch_tensor_L2_evict_last_override(" );
			expect_contains( *output, "kd_tensor_attribute<std::uint32_t, 1>{" );
			expect_contains( *output, "cuda::ptx::cp_async_bulk_tensor_override(" );
		}

		TEST( BulkRender, PreservesNonTensorEvictionPriority )
		{
			const std::string name = "cp.async.bulk.prefetch.L2.global.L2::evict_last";
			const auto body = name + " [%rd], 32;";
			expect_lift_error( body, name, "'" + name + "' requires PTX 9.4 or newer",
			    "9.3", "sm_100" );
			expect_lift_error( body, name, "'" + name + "' requires target sm_107f",
			    "9.5", "sm_120f" );
			expect_lift_error( name + " [%rd], 24;", "24",
			    "bulk copy size must be a multiple of 16", "9.4", "sm_107f" );
			const auto parsed = parse_module( module_text( body, "9.4", "sm_107f" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains(
			    *output, "cuda::ptx::cp_async_bulk_prefetch_L2_evict_last(" );
		}

		TEST( BulkLift, MarksDocDerivedRules )
		{
			const auto rules = instruction_rules();
			const auto find = [ & ]( std::string_view name ) -> const instruction_rule*
			{
				for ( const auto family : rules )
				{
					for ( const auto& rule : family )
					{
						if ( rule.mnemonic == name )
						{
							return &rule;
						}
					}
				}
				return nullptr;
			};
			const auto* relaxed = find( "cp.async.bulk.relaxed.gpu.shared::cta.global"
			                            ".mbarrier::complete_tx::bytes.b128" );
			ASSERT_NE( relaxed, nullptr );
			EXPECT_TRUE( relaxed->doc_derived );
			const auto* hinted = find( "cp.async.bulk.shared::cta.global.mbarrier::"
			                           "complete_tx::bytes.L2::cache_hint" );
			ASSERT_NE( hinted, nullptr );
			EXPECT_FALSE( hinted->doc_derived );
			const auto* replace
			    = find( "tensormap.replace.tile.rank.shared::cta.b1024" );
			ASSERT_NE( replace, nullptr );
			EXPECT_FALSE( replace->doc_derived );
			const auto* scatter = find( "cp.async.bulk.tensor.2d.global.shared::cta."
			                            "tile::scatter4.bulk_group" );
			ASSERT_NE( scatter, nullptr );
			EXPECT_TRUE( scatter->doc_derived );
			const auto* attributes
			    = find( "cp.async.bulk.tensor.5d.shared::cluster.global."
			            "mbarrier::complete_tx::bytes.multicast::cluster::32b."
			            "override::global_address.override::global_dim_stride" );
			ASSERT_NE( attributes, nullptr );
			EXPECT_TRUE( attributes->doc_derived );
			EXPECT_EQ( attributes->version, ( isa_version{ 9, 4 } ) );
			ASSERT_EQ( attributes->targets.size(), 1u );
			EXPECT_EQ( attributes->targets.front(), "sm_107f" );
		}

		TEST( BulkRender, SpellsWaveSixForms )
		{
			const auto output = emit_body(
			    "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::"
			    "bytes "
			    "[%r], [%r], 16, [%r];\n"
			    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
			    ".multicast::cluster::16b [%r], [%rd], 16, [%r], %h;\n"
			    "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%rd], "
			    "[%r], 16, %rd;\n"
			    "st.bulk [%rd], 64, 0;\n"
			    "fence.proxy.tensormap::generic.release.cta;\n"
			    "cp.async.bulk.wait_group.sync_restrict::proxy::async 1;" );
			expect_contains( output,
			    "cuda::ptx::cp_async_bulk(cuda::ptx::space_cluster, "
			    "cuda::ptx::space_shared, " );
			expect_contains( output,
			    "asm "
			    "volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx:"
			    ":"
			    "bytes.multicast::cluster::16b [%0], [%1], %2, [%3], %4;\" : : " );
			expect_contains( output,
			    "asm "
			    "volatile(\"cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint "
			    "[%0], [%1], %2, %3;\" : : " );
			expect_contains( output, "asm volatile(\"st.bulk [%0], %1, 0;\" : : " );
			expect_contains( output,
			    "cuda::ptx::fence_proxy_tensormap_generic(cuda::ptx::sem_release, "
			    "cuda::ptx::scope_cta);" );
			expect_contains( output,
			    "cuda::ptx::cp_async_bulk_wait_group_sync_restrict_proxy_async("
			    "cuda::ptx::n32_t<1>{});" );
		}

		TEST( BulkRender, SpellsClusterReductionsMapCopiesAndWideIm2col )
		{
			const auto output
			    = emit_body( "cp.reduce.async.bulk.shared::cluster.shared::cta."
			                 "mbarrier::complete_tx::bytes"
			                 ".add.u32 [%r], [%r], 16, [%r];\n"
			                 "tensormap.cp_fenceproxy.global.shared::cta.tensormap::"
			                 "generic.release.gpu"
			                 ".sync.aligned [%rd], [%r], 128;\n"
			                 "cp.async.bulk.tensor.3d.shared::cta.global.im2col::w."
			                 "mbarrier::complete_tx::"
			                 "bytes [%r], [%rd, {%x, %y, %x}], [%r], {%h, %h};" );
			expect_contains( output,
			    "cuda::ptx::cp_reduce_async_bulk(cuda::ptx::space_cluster, "
			    "cuda::ptx::space_shared, "
			    "cuda::ptx::op_add, " );
			expect_contains( output,
			    "cuda::ptx::tensormap_cp_fenceproxy(cuda::ptx::sem_release, "
			    "cuda::ptx::scope_gpu, "
			    "static_cast<void*>(__cvta_global_to_generic(" );
			expect_contains( output,
			    "asm "
			    "volatile(\"cp.async.bulk.tensor.3d.shared::cta.global.im2col::w."
			    "mbarrier::"
			    "complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5], {%6, %7};\" : : " );
		}

		TEST( BulkLift, AppliesTargetsTypesAndSizes )
		{
			expect_lift_error( "cp.async.bulk.shared::cta.global.mbarrier::complete_tx:"
			                   ":bytes [%r], [%rd], 16, "
			                   "[%r];",
			    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes",
			    "'cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes' "
			    "requires PTX "
			    "8.6 or newer",
			    "8.5", "sm_90" );
			expect_lift_error(
			    "cp.async.bulk.global.shared::cta.bulk_group [%rd], [%r], 16;",
			    "cp.async.bulk.global.shared::cta.bulk_group",
			    "'cp.async.bulk.global.shared::cta.bulk_group' requires sm_90 or newer",
			    "9.5", "sm_80" );
			expect_lift_error( "cp.async.bulk.global.shared::cta.bulk_group.cp_mask "
			                   "[%rd], [%r], 16, %h;",
			    "cp.async.bulk.global.shared::cta.bulk_group.cp_mask",
			    "'cp.async.bulk.global.shared::cta.bulk_group.cp_mask' requires sm_100 "
			    "or "
			    "newer",
			    "9.5", "sm_90" );
			expect_lift_error(
			    "cp.async.bulk.global.shared::cta.bulk_group [%rd], [%r], 24;", "24",
			    "bulk copy size must be a multiple of 16" );
			expect_lift_error(
			    "cp.async.bulk.global.shared::cta.bulk_group [%r], [buf], 16;", "%r",
			    "expected a 64-bit address register" );
			expect_lift_error( "cp.reduce.async.bulk.global.shared::cta.bulk_group.add."
			                   "s64 [%rd], [%r], 16;",
			    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.s64",
			    "'cp.reduce.async.bulk.global.shared::cta.bulk_group.add.s64' does not "
			    "support "
			    "type .s64" );
			expect_lift_error( "cp.reduce.async.bulk.global.shared::cta.bulk_group.add."
			                   "f16 [%rd], [%r], 16;",
			    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f16",
			    "'cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f16' does not "
			    "support "
			    "type .f16" );
			expect_lift_error( "cp.reduce.async.bulk.global.shared::cta.bulk_group.min."
			                   "noftz.f16 [%rd], [%r], "
			                   "16;",
			    ".noftz", "unsupported modifier '.noftz'" );
			expect_lift_error( "cp.reduce.async.bulk.global.shared::cta.bulk_group.inc."
			                   "s32 [%rd], [%r], 16;",
			    "cp.reduce.async.bulk.global.shared::cta.bulk_group.inc.s32",
			    "'cp.reduce.async.bulk.global.shared::cta.bulk_group.inc.s32' does not "
			    "support "
			    "type .s32" );
			expect_lift_error( "cp.reduce.async.bulk.global.shared::cta.bulk_group.add."
			                   "noftz.f32 [%rd], [%r], "
			                   "16;",
			    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f32",
			    "'cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f32' "
			    "requires "
			    "PTX 9.4 or newer",
			    "9.3" );
			expect_lift_error( "cp.async.bulk.tensor.1d.global.shared::cta.bulk_group "
			                   "[%r, {%x}], [buf];",
			    "%r", "expected a 64-bit address register" );
			expect_lift_error( "cp.async.bulk.tensor.1d.global.shared::cta.bulk_group "
			                   "[%rd, {%h}], [%r];",
			    "%h", "expected a 32-bit integer or bit-size register" );
		}

		TEST( BulkLift, LowersToStatements )
		{
			const auto parsed = parse_module( module_text(
			    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf], "
			    "[%rd], "
			    "%r, [%r];\n"
			    "cp.reduce.async.bulk.global.shared::cta.bulk_group.min.s32 [%rd], "
			    "[%r+16], "
			    "32;\n"
			    "cp.async.bulk.wait_group 7;\n"
			    "@%p cp.reduce.async.bulk.tensor.3d.global.shared::cta.xor.bulk_group "
			    "[%rd, {%x, %y, %r}], [buf];" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			ASSERT_EQ( kernel.statements.size(), 4u );

			const auto& copy
			    = std::get<ir::bulk_copy>( kernel.statements[ 0 ].operation );
			EXPECT_EQ( copy.route, ir::bulk_route::cta_from_global );
			EXPECT_EQ( kernel.expressions[ copy.size.index ].type, ir::width::b32 );
			EXPECT_TRUE( copy.barrier );

			const auto& reduce
			    = std::get<ir::bulk_reduce>( kernel.statements[ 1 ].operation );
			EXPECT_EQ( reduce.operation, ir::bulk_reduction::minimum );
			EXPECT_EQ( reduce.element, ir::bulk_element::s32 );

			EXPECT_EQ(
			    std::get<ir::bulk_wait>( kernel.statements[ 2 ].operation ).pending,
			    7u );

			ASSERT_TRUE( kernel.statements[ 3 ].guard );
			const auto& tensor
			    = std::get<ir::tensor_reduce>( kernel.statements[ 3 ].operation );
			EXPECT_EQ( tensor.operation, ir::bulk_reduction::bitwise_xor );
			EXPECT_EQ( tensor.tensor.dimensions, 3u );
			EXPECT_EQ(
			    kernel.expressions[ tensor.tensor.map.index ].type, ir::width::b64 );
			EXPECT_EQ( kernel.expressions[ tensor.tensor.values[ 2 ].index ].type,
			    ir::width::b32 );
		}

		TEST( BulkRender, SpellsPtxWrappers )
		{
			const auto output = emit_body(
			    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
			    "[%r], [%rd], "
			    "32, [%r];\n"
			    "cp.async.bulk.global.shared::cta.bulk_group.cp_mask [%rd], [%r], %r, "
			    "%h;\n"
			    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 "
			    "[%rd], [%r], "
			    "16;\n"
			    "cp.reduce.async.bulk.global.shared::cta.bulk_group.and.b64 [%rd], "
			    "[%r], 16;\n"
			    "cp.async.bulk.prefetch.L2.global [%rd], 64;\n"
			    "cp.async.bulk.commit_group;\n"
			    "cp.async.bulk.wait_group.read 2;\n"
			    "fence.proxy.async.global;\n"
			    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::"
			    "bytes [%r], "
			    "[%rd, {%x, %y}], [%r];\n"
			    "cp.async.bulk.prefetch.tensor.1d.L2.global [%rd, {%x}];" );
			const std::string shared
			    = "(__cvta_shared_to_generic(static_cast<std::uint64_t>(kd_r1)))";
			expect_contains( output,
			    "cuda::ptx::cp_async_bulk(cuda::ptx::space_cluster, "
			    "cuda::ptx::space_global, "
			    "static_cast<void*>"
			        + shared
			        + ", static_cast<const void*>(__cvta_global_to_generic(kd_r2)), "
			          "std::uint32_t{32u}, static_cast<std::uint64_t*>"
			        + shared + ");" );
			expect_contains( output,
			    "cuda::ptx::cp_async_bulk_cp_mask(cuda::ptx::space_global, "
			    "cuda::ptx::space_shared, "
			    "static_cast<void*>(__cvta_global_to_generic(kd_r2)), "
			    "static_cast<const void*>"
			        + shared + ", kd_r1, kd_r3);" );
			expect_contains( output,
			    "cuda::ptx::cp_reduce_async_bulk(cuda::ptx::space_global, "
			    "cuda::ptx::space_shared, cuda::ptx::op_add, "
			    "static_cast<__nv_bfloat16*>(__cvta_global_to_generic(kd_r2)), "
			    "static_cast<const __nv_bfloat16*>"
			        + shared + ", std::uint32_t{16u});" );
			expect_contains( output,
			    "cuda::ptx::op_and_op, "
			    "static_cast<std::uint64_t*>(__cvta_global_to_generic(kd_r2))" );
			expect_contains( output,
			    "asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" : : "
			    "\"l\"(kd_r2), "
			    "\"r\"(std::uint32_t{64u}) : \"memory\");" );
			expect_contains( output, "cuda::ptx::cp_async_bulk_commit_group();" );
			expect_contains( output,
			    "cuda::ptx::cp_async_bulk_wait_group_read(cuda::ptx::n32_t<2>{});" );
			expect_contains(
			    output, "cuda::ptx::fence_proxy_async(cuda::ptx::space_global);" );
			expect_contains( output,
			    "cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared, "
			    "cuda::ptx::space_global, static_cast<void*>"
			        + shared
			        + ", reinterpret_cast<const void*>(kd_r2), "
			          "kd_tensor_coordinates<2>{"
			          "kd_tensor_coordinate(kd_r4), kd_tensor_coordinate(kd_r5)}, "
			          "static_cast<std::uint64_t*>"
			        + shared + ");" );
			expect_contains( output,
			    "asm volatile(\"cp.async.bulk.prefetch.tensor.1d.L2.global [%0, "
			    "{%1}];\" : : \"l\"(kd_r2), \"r\"(kd_r4) : \"memory\");" );
			expect_contains(
			    output, "using kd_tensor_coordinates = std::int32_t[count];" );
		}
	}
}
