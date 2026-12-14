#pragma once

#include <kerneldec/ptx/instructions/compare.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <optional>

namespace kerneldec::ptx
{
	// `lop3{.BoolOp}.b32 d{|p}, a, b, c, immLut{, q}`; `combination` holds `.BoolOp` and q.
	struct logic_lookup
	{
		scalar_type type;
		register_or_sink destination;
		std::optional<register_or_sink> predicate;
		operand first;
		operand second;
		operand third;
		operand table;
		std::optional<predicate_combination> combination;
	};
}
