#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	enum class approximation_function : std::uint8_t
	{
		reciprocal,
		reciprocal_square_root,
		square_root,
		base2_exponential,
	};

	// Hardware approximations that no CUDA API spells (PTX ISA 9.7.3.14, 9.7.3.15, 9.7.3.17,
	// 9.7.4.10): `rcp`/`rsqrt.approx.ftz.f64`, `sqrt.approx{.ftz}.f32`, and
	// `ex2.approx.{f16,f16x2}`/`ex2.approx.ftz.{bf16,bf16x2}`.
	struct hardware_approximation
	{
		approximation_function function{};
		bool flush_subnormals{};
		scalar_type type;
		register_operand destination;
		operand source;
	};
}
