#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	// `brx.idx{.uni} index, table;` where `table` indexes the entry's branch target lists.
	struct indexed_branch
	{
		bool uniform{};
		register_operand index;
		std::uint32_t table{};
		source_span table_span;
	};
}
