#pragma once

#include "probes.hh"

#include <expected>
#include <iosfwd>
#include <span>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	struct spelling_inventory
	{
		// Sorted, unique canonical spellings. A GPU probe takes precedence over compile-only.
		std::vector<std::string> gpu;
		std::vector<std::string> compile_only;
	};

	[[nodiscard]] std::expected<spelling_inventory, std::string> probed_spellings(
	    std::span<const probe_module> shards );
	[[nodiscard]] std::vector<std::string> unprobed_memory_neighbors(
	    const spelling_inventory& inventory );
	int print_inventory( std::ostream& output, std::ostream& errors );
}
