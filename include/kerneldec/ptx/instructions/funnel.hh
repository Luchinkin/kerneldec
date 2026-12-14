#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	enum class funnel_direction : std::uint8_t
	{
		left,
		right,
	};

	struct funnel_shift
	{
		funnel_direction direction{};
		bool clamp{};
		scalar_type type;
		register_operand destination;
		operand low;
		operand high;
		operand shift;
	};
}
