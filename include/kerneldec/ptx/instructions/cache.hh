#pragma once

#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class prefetch_level : std::uint8_t
	{
		level1,
		level2,
		level2_evict_last,
		level2_evict_normal,
		// `.L1::32B.valid_addr`.
		level1_32_bytes,
		tensormap,
	};

	// prefetch{.global,.local}.level, prefetch.global.L2::evict_* [a],
	// prefetch{.global}.L1::32B.valid_addr [a] and prefetch{.const,.param}.tensormap [a];
	// prefetchu.L1 [a] (`uniform`) takes a generic address.
	struct prefetch
	{
		memory_space space{};
		prefetch_level level{};
		bool uniform{};
		address_operand address;
	};

	// applypriority{.global}.L2::evict_normal [a], size.
	struct apply_priority
	{
		memory_space space{};
		address_operand address;
		operand size;
	};

	enum class eviction_priority : std::uint8_t
	{
		evict_last,
		evict_normal,
		evict_first,
		evict_unchanged,
	};

	enum class policy_kind : std::uint8_t
	{
		fractional,
		range,
		convert,
		fabric_range,
	};

	// createpolicy.fractional.primary{.secondary}.b64 d{, fraction};
	// createpolicy.range{.global}.primary{.secondary}.b64 d, [a], primary_size, total_size;
	// createpolicy.range.fabric.primary{.secondary}.b64 d, [endpoint, offset], primary_size,
	// total_size;
	// createpolicy.cvt.L2.b64 d, source.
	struct create_policy
	{
		policy_kind kind{};
		memory_space space{ memory_space::generic };
		eviction_priority primary{};
		std::optional<eviction_priority> secondary;
		scalar_type type;
		register_operand destination;
		std::optional<operand> fraction;
		address_operand address;
		register_operand endpoint;
		register_operand offset;
		operand primary_size;
		operand total_size;
		operand source;
	};
}
