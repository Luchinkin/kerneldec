#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace kerneldec
{
	namespace
	{
		std::expected<std::string, diagnostic> decompile(
		    std::string_view body, std::string_view target = "sm_120a" )
		{
			const auto text = ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %r<4>; .reg .b64 %x, %y; .reg .b128 %q; .reg .pred %p;\n"
			      ".shared .align 16 .b8 response[16];\n.shared .align 8 .b64 "
			      "barrier;\n"
			    + std::string( body ) + "\n}\n";
			const auto parsed = ptx::parse_module( text );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			const auto lifted = ptx::lift( *parsed );
			if ( !lifted )
			{
				return std::unexpected( lifted.error() );
			}
			return cuda::emit_cuda( *lifted );
		}

		TEST( LaunchControl, RendersTryCancelThroughCudaPtx )
		{
			const auto shared = decompile(
			    "clusterlaunchcontrol.try_cancel.async.shared::cta."
			    "mbarrier::complete_tx::bytes.b128 [response], [barrier];" );
			ASSERT_TRUE( shared ) << shared.error().message;
			EXPECT_NE( shared->find( "cuda::ptx::clusterlaunchcontrol_try_cancel(" ),
			    std::string::npos );
			const auto multicast = decompile(
			    "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::"
			    "complete_tx::bytes.multicast::cluster::all.b128 [response], "
			    "[barrier];" );
			ASSERT_TRUE( multicast ) << multicast.error().message;
			EXPECT_NE( multicast->find(
			               "cuda::ptx::clusterlaunchcontrol_try_cancel_multicast(" ),
			    std::string::npos );
			const auto generic
			    = decompile( "clusterlaunchcontrol.try_cancel.async.mbarrier::"
			                 "complete_tx::bytes.b128 [%x], [%y];" );
			ASSERT_TRUE( generic ) << generic.error().message;
			EXPECT_NE(
			    generic->find( "asm volatile(\"clusterlaunchcontrol.try_cancel.async."
			                   "mbarrier::complete_tx::bytes.b128 [%0], [%1];\"" ),
			    std::string::npos );
			const auto family = decompile(
			    "clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes."
			    "multicast::cluster::all.b128 [%x], [%y];",
			    "sm_120" );
			ASSERT_FALSE( family );
		}

		TEST( LaunchControl, RendersQueriesOfTheB128Response )
		{
			for ( const auto& [ body, call ] :
			    { std::pair{
			          "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p, %q;",
			          "cuda::ptx::clusterlaunchcontrol_query_cancel_is_canceled(" },
			        std::pair{ "clusterlaunchcontrol.query_cancel.get_first_ctaid::y."
			                   "b32.b128 %r1, %q;",
			            "cuda::ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_"
			            "y<std::"
			            "uint32_t>(" },
			        std::pair{
			            "clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 "
			            "{%r0, %r1, %r2, _}, %q;",
			            "cuda::ptx::clusterlaunchcontrol_query_cancel_get_first_"
			            "ctaid(" } } )
			{
				const auto output = decompile( body );
				ASSERT_TRUE( output ) << output.error().message;
				EXPECT_NE( output->find( call ), std::string::npos ) << body;
			}
			const auto narrow = decompile(
			    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p, %x;" );
			EXPECT_FALSE( narrow );
			const auto old = decompile(
			    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p, %q;",
			    "sm_90" );
			ASSERT_FALSE( old );
		}
	}
}
