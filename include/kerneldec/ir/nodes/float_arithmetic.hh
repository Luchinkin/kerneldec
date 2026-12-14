#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	// Values are IEEE binary32 (b32) or binary64 (b64) bit patterns. A NaN result is the
	// canonical 0x7fffffff for b32; for b64 it is the quieted NaN operand chosen by the node
	// (second, then first; fused: second, addend, first) or 0xfff8000000000000.
	enum class float_rounding : std::uint8_t
	{
		nearest_even,
		toward_zero,
		toward_negative,
		toward_positive,
	};

	enum class float_binary_operation : std::uint8_t
	{
		add,
		subtract,
		multiply,
		divide,
	};

	enum class float_unary_operation : std::uint8_t
	{
		reciprocal,
		square_root,
	};

	enum class float_function : std::uint8_t
	{
		reciprocal_square_root,
		sine,
		cosine,
		base2_logarithm,
		base2_exponential,
		hyperbolic_tangent,
		reciprocal,
		sine_cycles,
		cosine_cycles,
	};

	// With flush_subnormals (b32 only), subnormal operands read as signed zero and a result
	// whose exponent-unbounded rounding is below 2^-126 becomes zero with the result's sign.
	// A b64 divide propagates the first NaN operand before the second.
	struct float_binary
	{
		float_binary_operation operation{};
		float_rounding rounding{};
		bool flush_subnormals{};
		expression_id left;
		expression_id right;
	};

	struct float_fused_multiply_add
	{
		float_rounding rounding{};
		bool flush_subnormals{};
		expression_id left;
		expression_id right;
		expression_id addend;
	};

	// PTX .f32x2: two b32 lanes of a b64 value, low lane first, each computed like
	// float_binary (add, subtract, or multiply) or float_fused_multiply_add.
	struct float_pair_binary
	{
		float_binary_operation operation{};
		float_rounding rounding{};
		bool flush_subnormals{};
		expression_id left;
		expression_id right;
	};

	struct float_pair_fused_multiply_add
	{
		float_rounding rounding{};
		bool flush_subnormals{};
		expression_id left;
		expression_id right;
		expression_id addend;
	};

	struct float_unary
	{
		float_unary_operation operation{};
		float_rounding rounding{};
		bool flush_subnormals{};
		expression_id value;
	};

	// The hardware approximation of PTX .approx (b32 except a b64 reciprocal square root).
	// With flush_subnormals, subnormal operands read as signed zero and subnormal results
	// become zero with the result's sign. Cycle functions always flush.
	struct float_approximate
	{
		float_function function{};
		bool flush_subnormals{};
		expression_id value;
	};

	// b32 a * (1/b): divisors above 2^126 yield signed zero (NaN for an infinite a) unless
	// full_range first scales both operands of such a divisor by 1/4 (PTX div.full). With
	// flush_subnormals, subnormal operands read as signed zero and results whose
	// exponent-unbounded rounding is below 2^-126 flush.
	struct float_approximate_divide
	{
		bool full_range{};
		bool flush_subnormals{};
		expression_id left;
		expression_id right;
	};

	// Clamps a b32 value to [+0.0, 1.0]; NaN and negative values, -0.0 included, become +0.0.
	struct float_saturate
	{
		expression_id value;
	};

	// -0.0 orders below +0.0. One NaN operand yields the other operand; two yield NaN. With
	// propagate_nan (b32 only), any NaN operand yields the canonical NaN. With
	// xor_sign_absolute (b32 only), the extremum of the magnitudes takes the XOR of the
	// operand signs unless it is NaN.
	struct float_extremum
	{
		bool maximum{};
		bool propagate_nan{};
		bool flush_subnormals{};
		bool xor_sign_absolute{};
		expression_id left;
		expression_id right;
	};

	// Sign-bit operations whose NaN operands yield NaN as described above.
	struct float_negate
	{
		bool flush_subnormals{};
		expression_id value;
	};

	struct float_absolute
	{
		bool flush_subnormals{};
		expression_id value;
	};
}
