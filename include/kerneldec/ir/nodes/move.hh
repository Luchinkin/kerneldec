#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>

namespace kerneldec::ir
{
	// Assigns in order, so a repeated destination keeps the last value. When the
	// values may read the destinations, snapshot them before the first write.
	struct assign_elements
	{
		std::uint8_t count{};
		std::array<variable_id, 4> destinations{};
		std::array<expression_id, 4> values{};
		bool snapshot{};
	};

	// Low b64 half first.
	struct wide_pack
	{
		std::array<expression_id, 2> halves{};
	};

	struct wide_half
	{
		expression_id value;
		bool high{};
	};
}
