#pragma once

#include <iosfwd>
#include <string>
#include <string_view>

namespace kerneldec::semantics
{
	[[nodiscard]] std::string normalized_memory_opcode( std::string_view opcode );
	[[nodiscard]] bool check_memory_roundtrip( std::string_view entries,
	    std::string_view original, std::string_view recompiled, std::ostream& errors,
	    std::ostream& report );
}
