#pragma once

#include <kerneldec/ptx/instructions/memory.hh>

#include <optional>
#include <string_view>

namespace kerneldec::ptx::decode
{
	struct space_spelling
	{
		memory_space space{};
		bool cta_qualifier{};
	};

	// State-space modifier text without its dot; `.shared::cta` keeps its sub-qualifier.
	[[nodiscard]] std::optional<space_spelling> parse_space( std::string_view text );
}
