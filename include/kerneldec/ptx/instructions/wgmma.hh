// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90a).
#pragma once

#include <kerneldec/ptx/instructions/tensor.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <array>
#include <cstdint>
#include <vector>

namespace kerneldec::ptx
{
	enum class warpgroup_operation : std::uint8_t
	{
		fence,
		commit_group,
		wait_group,
		mma_async,
	};

	// Where `.satfinite` stands: the ISA syntax puts it after the shape, its examples after
	// the types. Both assemble, and the decompiled instruction keeps the original position.
	enum class warpgroup_saturation : std::uint8_t
	{
		none,
		after_shape,
		after_types,
	};

	struct warpgroup_qualifiers
	{
		warpgroup_operation operation{};
		bool sparse{};
		std::uint16_t m{};
		std::uint16_t n{};
		std::uint16_t k{};
		warpgroup_saturation saturation{};
		// .dtype, .atype, .btype
		std::array<matrix_type, 3> types{};
		std::uint8_t type_count{};
		bool and_popc{};

		bool operator==( const warpgroup_qualifiers& ) const = default;
	};

	struct warpgroup_instruction
	{
		warpgroup_qualifiers qualifiers;
		source_span modifier_span;
		std::vector<register_operand> accumulators;
		source_span accumulator_span;
		// Empty when the first scalar is an A descriptor.
		std::vector<register_operand> a_registers;
		source_span a_span;
		// mma_async: {a-desc,} b-desc, {sp-meta, sp-sel,} scale-d and the immediates;
		// wait_group: N.
		std::vector<operand> scalars;
	};
}
