#pragma once

#include <kerneldec/ptx/instructions/float_arithmetic.hh>
#include <kerneldec/ptx/operands.hh>

#include <array>
#include <cstdint>

namespace kerneldec::ptx
{
	enum class mixed_operation : std::uint8_t
	{
		add,
		subtract,
		multiply,
		fused_multiply_add,
	};

	enum class mixed_format : std::uint8_t
	{
		f32,
		f16,
		bf16,
		f32x2,
		f16x2,
		bf16x2,
		e5m2x4,
		e4m3x4,
		e3m2x4,
		e2m3x4,
		e2m1x4,
		e2m1p4x4,
		ue8m0x4,
	};

	struct mixed_arithmetic
	{
		mixed_operation operation{};
		float_mode mode{};
		bool flush_subnormals{};
		bool saturate{};
		bool saturate_finite{};
		// In mnemonic order, retaining shared .cdtype and .abtype as single formats.
		std::array<mixed_format, 4> formats{};
		std::uint8_t format_count{};
		register_operand destination;
		std::array<operand, 3> sources;
	};
}
