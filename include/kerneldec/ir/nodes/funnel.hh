#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	enum class funnel_direction : std::uint8_t
	{
		left,
		right,
	};

	// PTX shf.b32: shifts the 64-bit `high:low` by min(shift, 32) when `clamp`, else by
	// shift & 31, keeping bits 63:32 for `left` and bits 31:0 for `right`.
	struct funnel_shift
	{
		expression_id low;
		expression_id high;
		expression_id shift;
		funnel_direction direction{};
		bool clamp{};
	};
}
