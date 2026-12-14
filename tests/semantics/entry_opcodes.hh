#pragma once

#include <iosfwd>
#include <string_view>

namespace kerneldec::semantics
{
	struct probe_module;

	void write_entry_opcodes( std::ostream& output, const probe_module& shard );
	[[nodiscard]] bool check_entry_opcodes( std::string_view entries, std::string_view opcodes,
	    std::string_view original, std::string_view recompiled, std::ostream& errors,
	    std::ostream& report );
}
