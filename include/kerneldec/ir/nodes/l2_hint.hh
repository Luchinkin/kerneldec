#pragma once

#include <kerneldec/ir/nodes/bulk.hh>
#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	// discard.L2 of the 128 bytes at `address` (PTX ISA 9.7.10.20): a weak write of
	// unstable indeterminate values that need not be written back.
	struct discard_cache
	{
		address_space space{};
		expression_id address;
	};

	// applypriority.async.bulk.bulk_group.L2::evict_normal of `size` bytes at `address`
	// (PTX ISA 9.7.10.18), completed through the bulk async-group.
	struct bulk_apply_priority
	{
		address_space space{};
		expression_id address;
		expression_id size;
	};

	enum class tensor_attribute_override : std::uint8_t
	{
		none,
		global_dim,
		global_dim_stride,
	};

	// applypriority.async.bulk.tensor.bulk_group.L2::evict_normal of a tensor box in `mode`
	// (PTX ISA 9.7.10.19); `space` is global or generic. `global_address` overrides the
	// tensor-map base address; `attribute` its global dimensions (`sizes`, 8-bit values in
	// 16 bits) and strides (`lower_strides` and the packed 4-bit `upper_strides`).
	struct tensor_apply_priority
	{
		address_space space{};
		tensor_mode mode{};
		tensor_coordinates tensor;
		std::optional<expression_id> global_address;
		tensor_attribute_override attribute{};
		std::uint8_t size_count{};
		std::array<expression_id, 5> sizes{};
		std::uint8_t stride_count{};
		std::array<expression_id, 4> lower_strides{};
		std::optional<expression_id> upper_strides;
		tensor_offsets offsets;
	};
}
