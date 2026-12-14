// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90a).
#include "nodes.hh"

#include <cstddef>
#include <cstdint>
#include <string>

namespace kerneldec::cuda::render
{
	// wgmma reads shared memory through descriptors and orders register accesses,
	// so the asm needs a "memory" clobber. Bind accumulators as read-write
	// operands and rebuild the scale-d predicate from a .b32 input.
	void emit( context& renderer, const ir::warpgroup_statement& operation )
	{
		auto& output = renderer.output();
		std::size_t accumulators = 0;
		std::size_t predicate = 0;
		bool predicated = false;
		for ( const auto& item : operation.operands )
		{
			accumulators
			    += item.kind == ir::warpgroup_operand_kind::accumulator ? 1 : 0;
		}
		std::size_t next_input = accumulators;
		for ( const auto& item : operation.operands )
		{
			if ( item.kind == ir::warpgroup_operand_kind::predicate )
			{
				predicate = next_input;
				predicated = true;
			}
			next_input += item.kind == ir::warpgroup_operand_kind::input
			        || item.kind == ir::warpgroup_operand_kind::predicate
			    ? 1
			    : 0;
		}
		output += "asm volatile(\"";
		if ( predicated )
		{
			output += "{\\n\\t.reg .pred p;\\n\\tsetp.ne.b32 p, %";
			output += decimal( predicate );
			output += ", 0;\\n\\t";
		}
		output += operation.opcode;
		std::size_t next_accumulator = 0;
		next_input = accumulators;
		std::size_t index = 0;
		bool first_group = true;
		for ( const auto& group : operation.groups )
		{
			output += first_group ? " " : ", ";
			first_group = false;
			output += group.vector ? "{" : "";
			for ( std::size_t element = 0; element < group.count; ++element )
			{
				const auto& item = operation.operands[ index++ ];
				if ( element != 0 )
				{
					output += ", ";
				}
				switch ( item.kind )
				{
				case ir::warpgroup_operand_kind::accumulator:
					output += '%';
					output += decimal( next_accumulator++ );
					break;
				case ir::warpgroup_operand_kind::input:
					output += '%';
					output += decimal( next_input++ );
					break;
				case ir::warpgroup_operand_kind::predicate:
					output += 'p';
					++next_input;
					break;
				case ir::warpgroup_operand_kind::immediate:
					output += std::to_string(
					    static_cast<std::int64_t>( item.value ) );
					break;
				}
			}
			output += group.vector ? "}" : "";
		}
		output += predicated ? ";\\n}\" :" : ";\" :";
		bool first = true;
		for ( const auto& item : operation.operands )
		{
			if ( item.kind != ir::warpgroup_operand_kind::accumulator )
			{
				continue;
			}
			output += first ? " \"+r\"(" : ", \"+r\"(";
			first = false;
			renderer.name( 'r', item.value );
			output += ')';
		}
		output += " :";
		first = true;
		for ( const auto& item : operation.operands )
		{
			if ( item.kind != ir::warpgroup_operand_kind::input
			    && item.kind != ir::warpgroup_operand_kind::predicate )
			{
				continue;
			}
			output += first ? " \"" : ", \"";
			first = false;
			output += item.type == ir::width::b64 ? "l" : "r";
			output += "\"(";
			renderer.expression(
			    ir::expression_id{ static_cast<std::uint32_t>( item.value ) } );
			output += ')';
		}
		output += " : \"memory\")";
	}
}
