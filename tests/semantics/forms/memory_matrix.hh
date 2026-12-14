#pragma once

#include "semantics/probes.hh"

#include <span>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	struct memory_batch
	{
		scalar type;
		unsigned count{};
		unsigned target{};
		bool store{};
		bool policy{};
		std::vector<std::string> spellings;
	};

	[[nodiscard]] std::vector<memory_batch> global_memory_batches(
	    std::span<const form> existing );
}
