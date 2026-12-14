#include "nodes.hh"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view constraint( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b16:
				return "h";
			case ir::width::b64:
				return "l";
			default:
				return "r";
			}
		}
	}

	// nvcuda::wmma chooses its own instructions and fragment layouts.
	// ptxas accepts .b32 or .b64 fragment registers for every element type.
	void emit( context& renderer, const ir::tensor_instruction& operation )
	{
		auto& output = renderer.output();
		std::size_t outputs = 0;
		for ( const auto& item : operation.operands )
		{
			outputs += item.kind == ir::matrix_operand_kind::output ? 1 : 0;
		}
		output += "asm volatile(\"";
		output += operation.opcode;
		std::size_t next_output = 0;
		std::size_t next_input = outputs;
		std::size_t index = 0;
		bool first_group = true;
		for ( const auto& group : operation.groups )
		{
			output += first_group ? " " : ", ";
			first_group = false;
			output += group.kind == ir::matrix_group_kind::vector
			    ? "{"
			    : ( group.kind == ir::matrix_group_kind::address ? "[" : "" );
			for ( std::size_t element = 0; element < group.count; ++element )
			{
				const auto& item = operation.operands[ index++ ];
				if ( element != 0 )
				{
					output += ", ";
				}
				if ( item.kind == ir::matrix_operand_kind::immediate )
				{
					output += decimal( item.value );
					continue;
				}
				output += '%';
				output += decimal( item.kind == ir::matrix_operand_kind::output
				        ? next_output++
				        : next_input++ );
			}
			output += group.kind == ir::matrix_group_kind::vector
			    ? "}"
			    : ( group.kind == ir::matrix_group_kind::address ? "]" : "" );
		}
		output += ";\" :";
		bool first = true;
		for ( const auto& item : operation.operands )
		{
			if ( item.kind != ir::matrix_operand_kind::output )
			{
				continue;
			}
			output += first ? " \"=" : ", \"=";
			first = false;
			output += constraint( item.type );
			output += "\"(";
			renderer.name( 'r', item.value );
			output += ')';
		}
		output += " :";
		first = true;
		for ( const auto& item : operation.operands )
		{
			if ( item.kind != ir::matrix_operand_kind::input )
			{
				continue;
			}
			output += first ? " \"" : ", \"";
			first = false;
			output += constraint( item.type );
			output += "\"(";
			renderer.expression(
			    ir::expression_id{ static_cast<std::uint32_t>( item.value ) } );
			output += ')';
		}
		if ( operation.memory )
		{
			output += " : \"memory\"";
		}
		output += ')';
	}
}
