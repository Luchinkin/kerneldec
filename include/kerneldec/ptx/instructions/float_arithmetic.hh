#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class float_mode : std::uint8_t
	{
		implicit,
		nearest_even,
		toward_zero,
		toward_negative,
		toward_positive,
		approximate,
		full_range,
	};

	struct float_modifiers
	{
		float_mode mode{};
		bool cycles{};
		bool flush_subnormals{};
		bool saturate{};
		bool propagate_nan{};
		bool xor_sign_absolute{};
		// `.abs` without `.xorsign`, only with three inputs.
		bool absolute{};
	};

	enum class float_binary_operation : std::uint8_t
	{
		add,
		subtract,
		multiply,
		divide,
		minimum,
		maximum,
		copy_sign,
	};

	enum class float_unary_operation : std::uint8_t
	{
		negate,
		absolute,
		reciprocal,
		square_root,
		reciprocal_square_root,
		sine,
		cosine,
		base2_logarithm,
		base2_exponential,
		hyperbolic_tangent,
	};

	enum class float_property : std::uint8_t
	{
		finite,
		infinite,
		number,
		not_a_number,
		normal,
		subnormal,
	};

	// `.f32x2` add/sub/mul retain f32 in `type` and set `pair`. Only min/max take a third input.
	struct float_binary
	{
		float_binary_operation operation{};
		float_modifiers modifiers;
		scalar_type type;
		bool pair{};
		register_operand destination;
		operand left;
		operand right;
		std::optional<operand> third;
	};

	struct float_unary
	{
		float_unary_operation operation{};
		float_modifiers modifiers;
		scalar_type type;
		register_operand destination;
		operand source;
	};

	struct float_multiply_add
	{
		bool mad_spelling{};
		float_modifiers modifiers;
		scalar_type type;
		bool pair{};
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	struct float_test
	{
		float_property property{};
		scalar_type type;
		register_operand destination;
		operand source;
	};
}
