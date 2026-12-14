#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	// Half-precision arithmetic (PTX ISA 9.7.4) on .f16, .f16x2, .bf16 and .bf16x2.
	enum class half_binary_operation : std::uint8_t
	{
		add,
		subtract,
		multiply,
		minimum,
		maximum,
	};

	struct half_modifiers
	{
		bool rounding{};
		bool flush_subnormals{};
		bool saturate{};
		bool relu{};
		// fma.rn.oob: the result is +0 when a multiplicand is the tensor OOB-NaN.
		bool out_of_bounds{};
		bool propagate_nan{};
		bool xor_sign_absolute{};
	};

	struct half_binary
	{
		half_binary_operation operation{};
		half_modifiers modifiers;
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
	};

	struct half_fused_multiply_add
	{
		half_modifiers modifiers;
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	enum class half_unary_operation : std::uint8_t
	{
		negate,
		absolute,
		hyperbolic_tangent,
	};

	struct half_unary
	{
		half_unary_operation operation{};
		half_modifiers modifiers;
		scalar_type type;
		register_operand destination;
		operand source;
	};
}
