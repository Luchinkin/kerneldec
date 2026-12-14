// Multicast arrivals: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
#include "mbarrier.hh"

#include "memory.hh"
#include "nodes.hh"

#include <string>
#include <string_view>

namespace kerneldec::cuda::render
{
	namespace
	{
		void write_barrier_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda_awbarrier_primitives.h>\n";
		}

		void require_barrier_header( context& renderer )
		{
			renderer.require_helper( write_barrier_header, ir::width::b64 );
		}

		// PTX defaults to release (acquire for waits) at CTA scope.
		void write_order( std::string& output, ir::barrier_order order, bool wait )
		{
			switch ( order.semantics )
			{
			case ir::barrier_semantics::relaxed:
				output += "cuda::ptx::sem_relaxed, ";
				break;
			case ir::barrier_semantics::implied:
				output += wait ? "cuda::ptx::sem_acquire, "
				               : "cuda::ptx::sem_release, ";
				break;
			case ir::barrier_semantics::release:
				output += "cuda::ptx::sem_release, ";
				break;
			case ir::barrier_semantics::acquire:
				output += "cuda::ptx::sem_acquire, ";
				break;
			}
			output += order.scope == ir::barrier_scope::cluster
			    ? "cuda::ptx::scope_cluster, "
			    : "cuda::ptx::scope_cta, ";
		}

		bool qualified( ir::barrier_order order )
		{
			return order.semantics != ir::barrier_semantics::implied;
		}

		bool release_cta( ir::barrier_order order )
		{
			return !qualified( order )
			    || ( order.semantics == ir::barrier_semantics::release
			        && order.scope == ir::barrier_scope::cta );
		}

		// CCCL only offers cluster scope for .shared::cluster arrivals. Its multicast
		// wrappers also require an explicit count and never take a generic address.
		void assembly_arrive( context& renderer, const ir::mbarrier_arrive& operation )
		{
			auto& output = renderer.output();
			output += "asm volatile(\"mbarrier.arrive";
			if ( operation.drop )
			{
				output += "_drop";
			}
			if ( operation.expect_tx )
			{
				output += ".expect_tx";
			}
			if ( qualified( operation.order ) )
			{
				output
				    += operation.order.semantics == ir::barrier_semantics::release
				    ? ".release"
				    : ".relaxed";
				output += operation.order.scope == ir::barrier_scope::cta
				    ? ".cta"
				    : ".cluster";
			}
			if ( operation.cluster )
			{
				output += ".shared::cluster";
			}
			if ( operation.cta_mask )
			{
				output += ".multicast::cluster::32b";
			}
			output += ".b64 _, [%0]";
			if ( operation.count || operation.cta_mask )
			{
				output += ", %1";
			}
			if ( operation.count && operation.cta_mask )
			{
				output += ", %2";
			}
			output += ";\" :: \"l\"(";
			renderer.expression( operation.address );
			output += ')';
			const auto word = [ & ]( ir::expression_id operand )
			{
				output += ", \"r\"(";
				renderer.expression( operand );
				output += ')';
			};
			if ( operation.count )
			{
				word( *operation.count );
			}
			if ( operation.cta_mask )
			{
				word( *operation.cta_mask );
			}
			output += " : \"memory\")";
		}
	}

	void require_ptx_header( context& renderer )
	{
		renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
	}

	void barrier_pointer(
	    context& renderer, ir::address_space space, ir::expression_id address )
	{
		space_pointer( renderer, "", "std::uint64_t", space, address );
	}

	// The .shared::cta wrappers also cover generic addresses: PTX leaves
	// addresses outside that window undefined.
	void emit( context& renderer, const ir::mbarrier_init& operation )
	{
		require_barrier_header( renderer );
		auto& output = renderer.output();
		output += "__mbarrier_init(";
		barrier_pointer( renderer, operation.space, operation.address );
		output += ", ";
		renderer.argument( operation.count );
		output += ')';
	}

	void emit( context& renderer, const ir::mbarrier_invalidate& operation )
	{
		require_barrier_header( renderer );
		auto& output = renderer.output();
		output += "__mbarrier_inval(";
		barrier_pointer( renderer, operation.space, operation.address );
		output += ')';
	}

	// Only arrive has an unqualified counted overload. For arrive_drop and
	// .expect_tx, supply the default .release.cta and, for arrive_drop, count 1.
	void emit( context& renderer, const ir::mbarrier_arrive& operation )
	{
		if ( ( operation.cluster && operation.order.scope == ir::barrier_scope::cta )
		    || ( operation.cta_mask && ( !operation.cluster || !operation.count ) ) )
		{
			assembly_arrive( renderer, operation );
			return;
		}
		auto& output = renderer.output();
		if ( operation.state )
		{
			renderer.name( 'r', operation.state->index );
			output += " = ";
		}
		const bool counted = operation.count.has_value();
		bool implied_count = false;
		if ( operation.no_complete )
		{
			require_ptx_header( renderer );
			output += operation.drop ? "cuda::ptx::mbarrier_arrive_drop_no_complete("
			                         : "cuda::ptx::mbarrier_arrive_no_complete(";
		}
		else if ( !operation.expect_tx && !counted && release_cta( operation.order )
		    && ( !qualified( operation.order ) || operation.drop ) )
		{
			require_barrier_header( renderer );
			output += operation.drop ? "__mbarrier_arrive_and_drop("
			                         : "__mbarrier_arrive(";
		}
		else if ( !operation.expect_tx && !operation.drop && !qualified( operation.order ) )
		{
			require_ptx_header( renderer );
			output += "cuda::ptx::mbarrier_arrive(";
		}
		else
		{
			require_ptx_header( renderer );
			output += "cuda::ptx::mbarrier_arrive";
			output += operation.drop ? "_drop" : "";
			if ( operation.expect_tx )
			{
				output += "_expect_tx";
			}
			if ( operation.cta_mask )
			{
				output += operation.drop ? "_multicast" : "_multicast_32b";
			}
			output += '(';
			write_order( output, operation.order, false );
			output += operation.cluster ? "cuda::ptx::space_cluster, "
			                            : "cuda::ptx::space_shared, ";
			implied_count = operation.drop && !counted;
		}
		barrier_pointer( renderer, operation.space, operation.address );
		if ( counted )
		{
			output += ", ";
			renderer.argument( *operation.count );
		}
		else if ( implied_count )
		{
			output += ", 1u";
		}
		if ( operation.cta_mask )
		{
			output += ", ";
			renderer.argument( *operation.cta_mask );
		}
		output += ')';
	}

	// Unqualified transactions compile to the same machine code as the
	// explicit .relaxed.cta required by libcu++.
	void emit( context& renderer, const ir::mbarrier_transaction& operation )
	{
		require_ptx_header( renderer );
		auto& output = renderer.output();
		output += operation.complete ? "cuda::ptx::mbarrier_complete_tx("
		                             : "cuda::ptx::mbarrier_expect_tx(";
		output += "cuda::ptx::sem_relaxed, ";
		output += operation.order.scope == ir::barrier_scope::cluster
		    ? "cuda::ptx::scope_cluster, "
		    : "cuda::ptx::scope_cta, ";
		output += operation.cluster || operation.space == ir::address_space::generic
		    ? "cuda::ptx::space_cluster, "
		    : "cuda::ptx::space_shared, ";
		barrier_pointer( renderer, operation.space, operation.address );
		output += ", ";
		renderer.argument( operation.count );
		output += ')';
	}

	void emit( context& renderer, const ir::mbarrier_test_wait& operation, ir::width )
	{
		auto& output = renderer.output();
		if ( operation.blocking || operation.parity || qualified( operation.order ) )
		{
			require_ptx_header( renderer );
			output += operation.blocking ? "cuda::ptx::mbarrier_try_wait"
			                             : "cuda::ptx::mbarrier_test_wait";
			output += operation.parity ? "_parity(" : "(";
			if ( qualified( operation.order ) )
			{
				write_order( output, operation.order, true );
			}
		}
		else
		{
			require_barrier_header( renderer );
			output += "__mbarrier_test_wait(";
		}
		barrier_pointer( renderer, operation.space, operation.address );
		output += ", ";
		renderer.argument( operation.phase );
		if ( operation.time_hint )
		{
			output += ", ";
			renderer.argument( *operation.time_hint );
		}
		output += ')';
	}

	void emit( context& renderer, const ir::mbarrier_pending_count& operation, ir::width )
	{
		require_barrier_header( renderer );
		auto& output = renderer.output();
		output += "__mbarrier_token_pending_count(";
		renderer.argument( operation.state );
		output += ')';
	}
}
