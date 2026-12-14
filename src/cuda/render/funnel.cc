#include "nodes.hh"

namespace kerneldec::cuda::render
{
	void emit( context& renderer, const ir::funnel_shift& operation, ir::width )
	{
		auto& output = renderer.output();
		output += operation.direction == ir::funnel_direction::left ? "__funnelshift_l"
		                                                            : "__funnelshift_r";
		if ( operation.clamp )
		{
			output += 'c';
		}
		output += '(';
		renderer.argument( operation.low );
		output += ", ";
		renderer.argument( operation.high );
		output += ", ";
		renderer.argument( operation.shift );
		output += ')';
	}
}
