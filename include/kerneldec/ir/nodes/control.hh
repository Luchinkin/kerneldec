#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <vector>

namespace kerneldec::ir
{
	// Branches to `targets[index]`; an index outside the list continues with the next
	// statement (PTX leaves that case undefined).
	struct indexed_branch
	{
		expression_id index;
		std::vector<label_id> targets;
	};
}
