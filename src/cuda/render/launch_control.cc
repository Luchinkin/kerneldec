#include "memory.hh"
#include "nodes.hh"

#include <cstddef>
#include <string>

namespace kerneldec::cuda::render
{
	// cuda::ptx cancellation wrappers require .shared::cta, not generic addresses.
	void emit( context& renderer, const ir::launch_cancel_request& operation )
	{
		auto& output = renderer.output();
		if ( operation.space == ir::address_space::shared )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			output += operation.multicast
			    ? "cuda::ptx::clusterlaunchcontrol_try_cancel_multicast("
			    : "cuda::ptx::clusterlaunchcontrol_try_cancel(";
			space_pointer( renderer, "", "void", operation.space, operation.response );
			output += ", ";
			space_pointer(
			    renderer, "", "std::uint64_t", operation.space, operation.barrier );
			output += ')';
			return;
		}
		output += "asm volatile(\"clusterlaunchcontrol.try_cancel.async.mbarrier::"
		          "complete_tx::bytes";
		output += operation.multicast ? ".multicast::cluster::all" : "";
		output += ".b128 [%0], [%1];\" : : \"l\"(";
		renderer.cast( operation.response, ir::width::b64 );
		output += "), \"l\"(";
		renderer.cast( operation.barrier, ir::width::b64 );
		output += ") : \"memory\")";
	}

	void emit( context& renderer, const ir::launch_cancel_query& operation )
	{
		renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
		auto& output = renderer.output();
		if ( operation.query == ir::cancel_query::first_ctaid )
		{
			output += "{ std::uint32_t ";
			output += renderer.prefix();
			output += "ctaid[4]; "
			          "cuda::ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid(";
			output += renderer.prefix();
			output += "ctaid, ";
			renderer.argument( operation.response );
			output += ");";
			for ( std::size_t index = 0; index < operation.destinations.size();
			    ++index )
			{
				if ( !operation.destinations[ index ] )
				{
					continue;
				}
				output += ' ';
				renderer.name( 'r', operation.destinations[ index ]->index );
				output += " = ";
				output += renderer.prefix();
				output += "ctaid[";
				output += std::to_string( index );
				output += "];";
			}
			output += " }";
			return;
		}
		renderer.name( 'r', operation.destinations[ 0 ]->index );
		switch ( operation.query )
		{
		case ir::cancel_query::is_canceled:
			output += " = cuda::ptx::clusterlaunchcontrol_query_cancel_is_canceled(";
			break;
		case ir::cancel_query::first_ctaid_x:
			output
			    += " = cuda::ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<"
			       "std::uint32_t>(";
			break;
		case ir::cancel_query::first_ctaid_y:
			output
			    += " = cuda::ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_y<"
			       "std::uint32_t>(";
			break;
		case ir::cancel_query::first_ctaid_z:
			output
			    += " = cuda::ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_z<"
			       "std::uint32_t>(";
			break;
		case ir::cancel_query::first_ctaid:
			break;
		}
		renderer.argument( operation.response );
		output += ')';
	}
}
