#pragma once

#include <kerneldec/ir/nodes/half.hh>
#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <vector>

namespace kerneldec::ir
{
	enum class conversion_rounding : std::uint8_t
	{
		nearest_even,
		toward_zero,
		toward_negative,
		toward_positive,
	};

	// Floating-point operands and results are binary16 (b16), binary32 (b32) or binary64 (b64)
	// bit patterns; a b16 result is bfloat16 where result_format says so.

	// Converts between two different formats. With flush_tiny, a binary32 result whose rounding
	// with an unbounded exponent is below the smallest normal becomes a signed zero.
	struct float_convert
	{
		expression_id value;
		conversion_rounding rounding{};
		bool flush_tiny{};
		half_format result_format{};
	};

	// Rounds to an integral value in the operand format.
	struct float_round_integral
	{
		expression_id value;
		conversion_rounding rounding{};
		half_format format{};
	};

	// Converts a b32 or b64 integer operand to the result format.
	struct integer_to_float
	{
		expression_id value;
		conversion_rounding rounding{};
		bool signed_source{};
		half_format result_format{};
	};

	// Rounds to an integer and saturates to the result width. NaN becomes zero, or the sign bit
	// of the result width when the operand or the result is 64 bits wide.
	struct float_to_integer
	{
		expression_id value;
		conversion_rounding rounding{};
		bool signed_result{};
	};

	// binary32 only: a subnormal becomes a signed zero and a NaN becomes 0x7fffffff.
	struct float_flush_subnormal
	{
		expression_id value;
	};

	// A NaN becomes the positive quiet NaN with all fraction bits set.
	struct float_canonicalize_nan
	{
		expression_id value;
	};

	// Clamps to [+0, 1]; NaN and negative values, including -0, become +0.
	struct float_clamp_unit
	{
		expression_id value;
	};

	// b16 only, or b32 holding two b16 lanes: a NaN becomes 0x7fff and negative values,
	// including -0, become +0.
	struct float_relu
	{
		expression_id value;
		half_format format{};
	};

	// b16 only, or b32 holding two b16 lanes: an infinity becomes the largest finite value of
	// the same sign.
	struct float_saturate_finite
	{
		expression_id value;
		half_format format{};
	};

	// e4m3/e5m2: 8-bit OCP fp8; e2m3/e3m2: fp6 in the low 6 bits of a byte; e2m1: 4-bit fp4;
	// ue8m0: an unsigned power of two 2^(code - 127), 0xff being NaN; ue5m3: unsigned 8-bit
	// float with 5 exponent (bias 15) and 3 fraction bits, 0xff being NaN.
	enum class narrow_format : std::uint8_t
	{
		e4m3,
		e5m2,
		e2m3,
		e3m2,
		e2m1,
		ue8m0,
		ue5m3,
	};

	enum class narrow_source : std::uint8_t
	{
		binary32,
		binary16x2,
		bfloat16x2,
	};

	// Converts two values and packs them, the high one in the upper lane: b32 operands `high`
	// and `low` (binary32), or the upper and lower half of a b32 pair in `high` (`low` unused).
	// The result is b16 with 8-bit lanes, or b8 with 4-bit e2m1 lanes. fp8/fp6/fp4 round to
	// nearest even (toward zero for fp6/fp4 on sm_107f, doc-derived) with saturation to the
	// largest finite value; a NaN becomes 0x7f (fp8) or the positive largest value (fp6, fp4).
	// ue8m0 rounds the magnitude toward zero or positive infinity; saturate_finite then keeps
	// overflow and infinity at 0xfe instead of 0xff. ue5m3 (doc-derived, sm_107f) rounds in
	// any direction but toward negative infinity; saturate_finite turns overflow into 0xfe
	// and NaN into 0xff (PTX ISA 9.7.10.24 leaves negative operands and unsaturated overflow
	// open). relu turns negative lanes into +0 and keeps NaN.
	struct narrow_pack
	{
		expression_id high;
		expression_id low;
		narrow_source source{};
		narrow_format format{};
		conversion_rounding rounding{};
		bool saturate_finite{};
		bool relu{};
	};

	// Converts the two lanes of a b16 (b8 for e2m1) operand into a b32 pair of result_format,
	// the upper lane into the upper half. A NaN becomes 0x7fff.
	struct narrow_unpack
	{
		expression_id value;
		narrow_format format{};
		half_format result_format{};
	};

	enum class tf32_rounding : std::uint8_t
	{
		nearest_even,
		nearest_away,
		toward_zero,
	};

	// Rounds a binary32 value to 10 fraction bits, clearing the low 13 bits. NaN becomes
	// 0x7fffe000, except under nearest_away, which (like sm_120) truncates a NaN and, with
	// saturate_finite, then subtracts 0x2000 from any result whose exponent is all ones.
	// saturate_finite turns overflow and infinities into the largest finite value of their
	// sign, and relu turns negative values into +0.
	struct tf32_convert
	{
		expression_id value;
		tf32_rounding rounding{};
		bool saturate_finite{};
		bool relu{};
	};

	enum class instruction_format : std::uint8_t
	{
		f16,
		bf16,
		f32,
		f16x2,
		bf16x2,
		tf32,
		e4m3x2,
		e5m2x2,
		e2m3x2,
		e3m2x2,
		e2m1x2,
		ue5m3x2,
		s2f6x2,
		e4m3x4,
		e5m2x4,
		e2m3x4,
		e3m2x4,
		e2m1x4,
	};

	enum class instruction_rounding : std::uint8_t
	{
		nearest_even,
		toward_zero,
		toward_positive,
		stochastic,
		toward_negative,
	};

	// .scaled::n1::ue8m0 (a b8 scale factor) or .scaled::n2::ue8m0 (two in a b16).
	enum class conversion_scale : std::uint8_t
	{
		none,
		single,
		pair,
	};

	// A cvt (PTX ISA 9.7.10.24) that no CUDA API emits: directed .ftz.f16.f32, .rs, x4
	// results, .pzo, scale factors, s2f6x2, fp8 or .relu results of .rz, and .satfinite
	// bf16x2 results of ue5m3x2. The sources are the value operands in instruction order
	// (a, b, e, f as present), then rbits for .rs and the scale factor; each has the width
	// of its PTX register.
	struct convert_instruction
	{
		instruction_rounding rounding{};
		bool saturate_finite{};
		bool relu{};
		bool positive_zero{};
		conversion_scale scale{};
		instruction_format destination_format{};
		instruction_format source_format{};
		variable_id destination;
		std::vector<expression_id> sources;
		bool flush_subnormal{};
		bool saturate{};
	};
}
