#pragma once

#include <kerneldec/ir/nodes/compare.hh>
#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	enum class half_format : std::uint8_t
	{
		binary16,
		bfloat16,
	};

	// Half-precision values are b16 bit patterns, or b32 holding two independent lanes with
	// lane 0 in the low half. Results round to nearest even; every NaN result is the
	// canonical 0x7fff. With flush_subnormals (binary16 only), subnormal operands read as
	// signed zero and a result whose exponent-unbounded rounding is below 2^-14 becomes zero
	// with the result's sign. saturate clamps to [+0.0, 1.0] (NaN and -0.0 become +0.0);
	// relu turns negative results, -0.0 included, into +0.0.
	enum class half_operation : std::uint8_t
	{
		add,
		subtract,
		multiply,
	};

	struct half_arithmetic
	{
		half_operation operation{};
		half_format format{};
		bool flush_subnormals{};
		bool saturate{};
		expression_id left;
		expression_id right;
	};

	struct half_fused_multiply_add
	{
		half_format format{};
		bool flush_subnormals{};
		bool saturate{};
		bool relu{};
		// fma.rn.oob: +0 when a multiplicand is the OOB-NaN (0x7ff7 up to sign, measured).
		bool out_of_bounds{};
		expression_id left;
		expression_id right;
		expression_id addend;
	};

	enum class half_function : std::uint8_t
	{
		negate,
		absolute,
		hyperbolic_tangent,
	};

	// negate and absolute change only the sign of non-NaN values. hyperbolic_tangent is the
	// hardware approximation of PTX tanh.approx.
	struct half_unary
	{
		half_function function{};
		half_format format{};
		bool flush_subnormals{};
		expression_id value;
	};

	// -0.0 orders below +0.0. One NaN operand yields the other operand; two yield NaN. With
	// propagate_nan, any NaN operand yields NaN. With xor_sign_absolute, the extremum of the
	// magnitudes takes the XOR of the operand signs unless it is NaN.
	struct half_extremum
	{
		bool maximum{};
		half_format format{};
		bool flush_subnormals{};
		bool propagate_nan{};
		bool xor_sign_absolute{};
		expression_id left;
		expression_id right;
	};

	// Compares two b16 values; NaN operands behave as in float_compare.
	struct half_compare
	{
		float_comparison relation{};
		half_format format{};
		bool flush_subnormals{};
		expression_id left;
		expression_id right;
	};
}
