#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	// Order must match the lift rule table.
	enum class approximation_kind : std::uint8_t
	{
		reciprocal_f64,
		reciprocal_square_root_f64,
		square_root_f32,
		square_root_ftz_f32,
		exponential_f16,
		exponential_f16x2,
		exponential_ftz_bf16,
		exponential_ftz_bf16x2,
	};

	// Both operands have the instruction width (PTX ISA 9.7.3.14–15, 9.7.3.17, 9.7.4.10).
	struct hardware_approximation
	{
		approximation_kind kind{};
		variable_id destination;
		expression_id source;
	};
}
