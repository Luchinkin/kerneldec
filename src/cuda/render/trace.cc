// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107f).
#include "nodes.hh"

#include <string>

namespace kerneldec::cuda::render
{
	void emit( context& renderer, const ir::trace_mark& operation )
	{
		auto& output = renderer.output();
		const bool wide = operation.payload_type == ir::width::b64;
		output += "asm volatile(\"";
		if ( operation.condition )
		{
			output += "{ .reg .pred kd_p; setp.ne.u32 kd_p, %0, 0; trace.mark.cond";
		}
		else
		{
			output += "trace.mark";
		}
		if ( operation.payload )
		{
			output += wide ? ".b64" : ".b32";
		}
		output += ' ';
		output += std::to_string( operation.event );
		if ( operation.condition )
		{
			output += operation.negated ? ", !kd_p" : ", kd_p";
		}
		if ( operation.payload )
		{
			output += operation.condition ? ", %1" : ", %0";
		}
		output += operation.condition ? "; }\" : : " : ";\" : : ";
		bool first = true;
		if ( operation.condition )
		{
			output += "\"r\"(";
			renderer.cast( *operation.condition, ir::width::b32 );
			output += ')';
			first = false;
		}
		if ( operation.payload )
		{
			output += first ? "" : ", ";
			output += wide ? "\"l\"(" : "\"r\"(";
			renderer.cast( *operation.payload, operation.payload_type );
			output += ')';
		}
		output += " : \"memory\")";
	}
}
