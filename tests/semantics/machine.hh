#pragma once

#include <cstddef>
#include <iosfwd>
#include <optional>
#include <string_view>

namespace kerneldec::semantics
{
	[[nodiscard]] bool machine_opcode( std::string_view opcode ) noexcept;

	// Compare paired nvdisasm -c output for selected probes. Count kernels, not
	// manifest lines or the number of instructions emitted for each guard.
	[[nodiscard]] std::optional<std::size_t> compare_machine( std::istream& entries,
	    std::istream& original, std::istream& recompiled, std::ostream& diagnostics );
	[[nodiscard]] int check_machine(
	    const char* entries, const char* original, const char* recompiled );
}
