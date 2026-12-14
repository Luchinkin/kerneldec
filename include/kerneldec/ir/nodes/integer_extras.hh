#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	// A zero divisor yields all ones; signed overflow wraps.
	struct divide
	{
		expression_id left;
		expression_id right;
		bool signed_operands{};
	};

	// A zero divisor yields the dividend; a signed remainder takes the dividend's sign.
	struct remainder
	{
		expression_id left;
		expression_id right;
		bool signed_operands{};
	};

	// Clamps a 64-bit two's-complement value to the signed range of the result width.
	struct saturate_signed
	{
		expression_id value;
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
		bool left_signed{};
		bool right_signed{};
		expression_id left;
		expression_id right;
		expression_id addend;
	};

	// The low or high 64 bits of the 128-bit carryless product, XORed with `addend`.
	struct carryless_multiply_add
	{
		bool high{};
		expression_id left;
		expression_id right;
		expression_id addend;
	};

	// Both values are evaluated before either variable is written.
	struct assign_with_carry
	{
		variable_id destination;
		expression_id value;
		variable_id carry;
		expression_id carry_value;
	};
}
