// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107a).
#include "nodes.hh"

#include <cstddef>
#include <span>
#include <string>

namespace kerneldec::cuda::render
{
	namespace
	{
		void operand_list( std::string& output, std::size_t first, std::size_t count )
		{
			output += '{';
			for ( std::size_t index = 0; index < count; ++index )
			{
				output += index == 0 ? "%" : ", %";
				output += std::to_string( first + index );
			}
			output += '}';
		}

		void bind_outputs(
		    context& renderer, std::span<const ir::variable_id> values, bool& first )
		{
			auto& output = renderer.output();
			for ( const auto value : values )
			{
				output += first ? "\"=r\"(" : ", \"=r\"(";
				first = false;
				renderer.name( 'r', value.index );
				output += ')';
			}
		}

		void bind_inputs(
		    context& renderer, std::span<const ir::expression_id> values, bool& first )
		{
			auto& output = renderer.output();
			for ( const auto value : values )
			{
				output += first ? "\"r\"(" : ", \"r\"(";
				first = false;
				renderer.cast( value, ir::width::b32 );
				output += ')';
			}
		}

		void sizes( std::string& output, unsigned element, unsigned index )
		{
			output += ".b";
			output += std::to_string( element );
			output += ".b";
			output += std::to_string( index );
		}
	}

	void emit( context& renderer, const ir::sparse_compress& operation )
	{
		auto& output = renderer.output();
		output += "asm(\"spcompress";
		sizes( output, operation.element_bits, operation.index_bits );
		output += ".sp::2:4.x";
		output += std::to_string( operation.repeat );
		output += ' ';
		std::size_t next = 0;
		operand_list( output, next, operation.metadata.size() );
		next += operation.metadata.size();
		output += ", ";
		operand_list( output, next, operation.compressed.size() );
		next += operation.compressed.size();
		output += ", ";
		operand_list( output, next, operation.data.size() );
		next += operation.data.size();
		output += ", %";
		output += std::to_string( next );
		output += ";\" : ";
		bool first = true;
		bind_outputs( renderer, operation.metadata, first );
		bind_outputs( renderer, operation.compressed, first );
		output += " : ";
		first = true;
		bind_inputs( renderer, operation.data, first );
		bind_inputs( renderer, std::span( &operation.descriptor, 1 ), first );
		output += ')';
	}

	void emit( context& renderer, const ir::sparse_decompress& operation )
	{
		auto& output = renderer.output();
		output += "asm(\"spdecompress";
		sizes( output, operation.element_bits, operation.index_bits );
		output += ".sp::";
		output += std::to_string( operation.source_count );
		output += ':';
		output += std::to_string( operation.target_count );
		output += ".x";
		output += std::to_string( operation.repeat );
		output += ' ';
		std::size_t next = 0;
		operand_list( output, next, operation.data.size() );
		next += operation.data.size();
		output += ", ";
		operand_list( output, next, operation.metadata.size() );
		next += operation.metadata.size();
		output += ", ";
		operand_list( output, next, operation.compressed.size() );
		output += ";\" : ";
		bool first = true;
		bind_outputs( renderer, operation.data, first );
		output += " : ";
		first = true;
		bind_inputs( renderer, operation.metadata, first );
		bind_inputs( renderer, operation.compressed, first );
		output += ')';
	}
}
