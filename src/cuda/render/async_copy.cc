#include "mbarrier.hh"
#include "memory.hh"
#include "nodes.hh"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>

namespace kerneldec::cuda::render
{
	namespace
	{
		void write_pipeline_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda_pipeline_primitives.h>\n";
		}

		void require_pipeline_header( context& renderer )
		{
			renderer.require_helper( write_pipeline_header, ir::width::b64 );
		}

		void asm_operand( context& renderer, ir::expression_id value )
		{
			const auto type = renderer.at( value ).type;
			auto& output = renderer.output();
			output += type == ir::width::b64 ? "\"l\"(" : "\"r\"(";
			renderer.cast(
			    value, type == ir::width::b64 ? ir::width::b64 : ir::width::b32 );
			output += ')';
		}

		// Pass ignore-src as a 32-bit operand and rebuild the predicate in asm.
		void copy_asm( context& renderer, const ir::async_copy& operation )
		{
			auto& output = renderer.output();
			std::string text = "cp.async.";
			text += operation.global_level ? "cg" : "ca";
			text += operation.cta_qualifier ? ".shared::cta.global" : ".shared.global";
			text += operation.policy ? ".L2::cache_hint" : "";
			if ( operation.prefetch_size != 0 )
			{
				text += ".L2::" + decimal( operation.prefetch_size ) + "B";
			}
			text += " [%0], [%1], " + decimal( operation.size );
			std::size_t next = 2;
			if ( operation.source_size )
			{
				text += ", %" + decimal( next++ );
			}
			else if ( operation.ignore_source )
			{
				text = "{\\n\\t.reg .pred p;\\n\\tsetp.ne.u32 p, %"
				    + decimal( next++ ) + ", 0;\\n\\t" + text + ", p";
			}
			if ( operation.policy )
			{
				text += ", %" + decimal( next );
			}
			text += operation.ignore_source ? ";\\n\\t}" : ";";
			output += "asm volatile(\"";
			output += text;
			output += "\" : : ";
			asm_operand( renderer, operation.destination );
			output += ", ";
			asm_operand( renderer, operation.source );
			if ( operation.source_size )
			{
				output += ", ";
				asm_operand( renderer, *operation.source_size );
			}
			else if ( operation.ignore_source )
			{
				output += ", \"r\"(static_cast<std::uint32_t>(";
				renderer.argument( *operation.ignore_source );
				output += "))";
			}
			if ( operation.policy )
			{
				output += ", ";
				asm_operand( renderer, *operation.policy );
			}
			output += " : \"memory\")";
		}
	}

	// __pipeline_memcpy_async uses .ca for 4/8 bytes and .cg for 16, with
	// zero-fill = cp-size - src-size. Trap on src-size > cp-size (undefined in PTX).
	void emit( context& renderer, const ir::async_copy& operation )
	{
		if ( operation.policy || operation.prefetch_size != 0
		    || ( !operation.global_level && operation.size == 16 ) )
		{
			copy_asm( renderer, operation );
			return;
		}
		require_pipeline_header( renderer );
		auto& output = renderer.output();
		const auto size = decimal( operation.size );
		output += "__pipeline_memcpy_async(";
		space_pointer(
		    renderer, "", "void", ir::address_space::shared, operation.destination );
		output += ", ";
		space_pointer(
		    renderer, "const ", "void", ir::address_space::global, operation.source );
		output += ", ";
		output += size;
		if ( operation.source_size )
		{
			output += ", ";
			const auto& source_size = renderer.at( *operation.source_size );
			if ( const auto* known
			    = std::get_if<ir::constant>( &source_size.operation ) )
			{
				output += decimal( operation.size - known->value );
			}
			else
			{
				output += size;
				output += "u - ";
				renderer.operand( *operation.source_size );
			}
		}
		else if ( operation.ignore_source )
		{
			output += ", ";
			renderer.operand( *operation.ignore_source );
			output += " ? ";
			output += size;
			output += " : 0";
		}
		output += ')';
	}

	void emit( context& renderer, const ir::async_copy_commit& )
	{
		require_pipeline_header( renderer );
		renderer.output() += "__pipeline_commit()";
	}

	// __pipeline_wait_prior caps its count at 8; waiting until at most 8 groups are pending
	// is a valid refinement of any larger count.
	void emit( context& renderer, const ir::async_copy_wait& operation )
	{
		require_pipeline_header( renderer );
		auto& output = renderer.output();
		if ( !operation.pending )
		{
			output += "__pipeline_commit(), __pipeline_wait_prior(0)";
			return;
		}
		output += "__pipeline_wait_prior(";
		output += decimal( std::min<std::uint64_t>( *operation.pending, 8 ) );
		output += ')';
	}

	void emit( context& renderer, const ir::async_copy_arrive& operation )
	{
		auto& output = renderer.output();
		if ( operation.no_increment )
		{
			require_ptx_header( renderer );
			output += "cuda::ptx::cp_async_mbarrier_arrive_noinc(";
		}
		else
		{
			require_pipeline_header( renderer );
			output += "__pipeline_arrive_on(";
		}
		barrier_pointer( renderer, operation.space, operation.address );
		output += ')';
	}
}
