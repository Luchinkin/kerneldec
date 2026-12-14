#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	enum class float_comparison : std::uint8_t
	{
		eq,
		ne,
		lt,
		le,
		gt,
		ge,
		equ,
		neu,
		ltu,
		leu,
		gtu,
		geu,
		num,
		nan,
	};

	// Operands are binary32 (b32) or binary64 (b64) bit patterns. A NaN operand makes the
	// ordered relations false and the unordered (u-suffixed) relations true. With
	// flush_subnormals, binary32 subnormal operands compare as zero.
	struct float_compare
	{
		float_comparison relation{};
		bool flush_subnormals{};
		expression_id left;
		expression_id right;
	};

	// Both values are evaluated before either variable is written.
	struct assign_pair
	{
		variable_id first;
		expression_id first_value;
		variable_id second;
		expression_id second_value;
	};
}
