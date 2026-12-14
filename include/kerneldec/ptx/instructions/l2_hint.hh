#pragma once

#include <kerneldec/ptx/instructions/bulk.hh>
#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	// `discard{.global}.L2 [a], 128;` (PTX ISA 9.7.10.20).
	struct discard_cache
	{
		memory_space space{};
		address_operand address;
		operand size;
	};

	// `applypriority.async.bulk{.global}.bulk_group.L2::evict_normal [a], size;`
	// (PTX ISA 9.7.10.18).
	struct bulk_apply_priority
	{
		memory_space space{};
		address_operand address;
		operand size;
	};

	// The `.override_attribute` of applypriority.async.bulk.tensor (PTX ISA 9.7.10.28.5.2.2).
	enum class tensor_attribute_override : std::uint8_t
	{
		none,
		global_dim,
		global_dim_stride,
	};

	// `applypriority.async.bulk.tensor.dim{.global}.bulk_group{.load_mode}.L2::evict_normal
	// {.override::global_address}{.override_attribute} [tensorMap{, gAddrToOverride}
	// {, {sizes}{, {lower strides}, upper strides}}, {coordinates}]{, {im2col}};`
	// (PTX ISA 9.7.10.19).
	struct tensor_apply_priority
	{
		std::uint8_t dimensions{};
		memory_space space{};
		tensor_mode mode{};
		bool override_address{};
		tensor_attribute_override attribute{};
		// The map, coordinates, and bracketed span; the override operands sit between them.
		tensor_operand tensor;
		register_operand global_address;
		vector_operand sizes;
		vector_operand lower_strides;
		register_operand upper_strides;
		vector_operand im2col;
	};
}
