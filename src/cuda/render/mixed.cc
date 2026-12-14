// Paired and alternate formats recreated from PTX ISA 9.5; not executed on hardware
// (requires sm_107f or sm_100a/sm_103a, respectively).
#include "nodes.hh"

#include <span>
#include <string>

namespace kerneldec::cuda::render
{
	namespace
	{
		char constraint( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b16:
				return 'h';
			case ir::width::b64:
				return 'l';
			default:
				return 'r';
			}
		}
	}

	// CUDA's scalar intrinsics emit separate conversions, not mixed instructions.
	void emit( context& renderer, const ir::mixed_arithmetic& operation )
	{
		auto& output = renderer.output();
		output += "asm(\"";
		output += operation.opcode;
		output += " %0, %1, %2";
		if ( operation.source_count == 3 )
		{
			output += ", %3";
		}
		output += ";\" : \"=";
		output += constraint( renderer.kernel().variables[ operation.destination.index ] );
		output += "\"(";
		renderer.name( 'r', operation.destination.index );
		output += ") : ";
		bool first = true;
		for ( const auto source :
		    std::span( operation.sources ).first( operation.source_count ) )
		{
			const auto type = renderer.at( source ).type;
			output += first ? "\"" : ", \"";
			first = false;
			output += constraint( type );
			output += "\"(";
			renderer.cast( source, type );
			output += ')';
		}
		output += ')';
	}
}
