#include "nodes.hh"

#include <cstddef>

namespace kerneldec::cuda::render
{
	void emit( context& renderer, const ir::assign_elements& operation )
	{
		auto& output = renderer.output();
		output += '{';
		// A later lane can read an earlier destination, also through a folded
		// expression in readable output. Evaluate those lanes before any write.
		if ( operation.snapshot )
		{
			for ( std::size_t index = 1; index < operation.count; ++index )
			{
				output += " const auto ";
				renderer.name( 'v', index );
				output += " = ";
				renderer.argument( operation.values[ index ] );
				output += ';';
			}
		}
		for ( std::size_t index = 0; index < operation.count; ++index )
		{
			output += ' ';
			renderer.name( 'r', operation.destinations[ index ].index );
			output += " = ";
			if ( operation.snapshot && index != 0 )
			{
				renderer.name( 'v', index );
			}
			else
			{
				renderer.argument( operation.values[ index ] );
			}
			output += ';';
		}
		output += " }";
	}

	// b128 values are ulonglong2 pairs of their low (x) and high (y) 64 bits.
	void emit( context& renderer, const ir::wide_pack& operation, ir::width )
	{
		auto& output = renderer.output();
		output += "make_ulonglong2(";
		renderer.argument( operation.halves[ 0 ] );
		output += ", ";
		renderer.argument( operation.halves[ 1 ] );
		output += ')';
	}

	void emit( context& renderer, const ir::wide_half& operation, ir::width )
	{
		renderer.operand( operation.value );
		renderer.output() += operation.high ? ".y" : ".x";
	}
}
