#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	struct integer_divide
	{
		bool remainder{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
	};

	enum class saturating_operation : std::uint8_t
	{
		add,
		subtract,
		multiply_add_high,
	};

	struct saturating_arithmetic
	{
		saturating_operation operation{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	struct multiply24
	{
		bool high{};
		bool accumulate{};
		bool saturate{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	struct absolute_difference_add
	{
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	enum class carry_operation : std::uint8_t
	{
		add,
		subtract,
		multiply_add_low,
		multiply_add_high,
	};

	struct carry_arithmetic
	{
		carry_operation operation{};
		bool carry_in{};
		bool carry_out{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	enum class dot_product_mode : std::uint8_t
	{
		four_way,
		two_way_low,
		two_way_high,
	};

	struct dot_product
	{
		dot_product_mode mode{};
		scalar_type left_type;
		scalar_type right_type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	struct carryless_multiply_add
	{
		bool high{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};
}
