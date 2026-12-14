#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	enum class memory_access : std::uint8_t
	{
		weak,
		cache_all,
		cache_global,
		cache_streaming,
		last_use,
		cache_volatile,
		write_back,
		write_through,
		non_coherent,
		// `.ca.nc`, `.cg.nc` and `.cs.nc`: non-coherent loads with a cache operator.
		cache_all_non_coherent,
		cache_global_non_coherent,
		cache_streaming_non_coherent,
		volatile_access,
		relaxed,
		acquire,
		release,
	};

	// Scope of relaxed, acquire and release accesses.
	enum class memory_scope : std::uint8_t
	{
		block,
		device,
		system,
		cluster,
	};

	// Assembly preserves the PTX element type; synthetic scalar accesses use bits.
	enum class memory_type : std::uint8_t
	{
		bits,
		unsigned_integer,
		signed_integer,
		floating_point,
	};

	// Keep explicit normal separate from an omitted priority in assembly spellings.
	enum class level1_eviction : std::uint8_t
	{
		normal,
		evict_first,
		evict_last,
		no_allocate,
		evict_normal,
		evict_unchanged,
	};

	enum class level2_eviction : std::uint8_t
	{
		none,
		evict_normal,
		evict_first,
		evict_last,
	};

	// The cache policy operand is b64.
	struct cache_hints
	{
		level1_eviction level1{};
		level2_eviction level2{};
		bool explicit_weak{};
		bool cta_qualifier{};
		bool mmio{};
		bool readonly_proxy{};
		std::uint16_t prefetch_size{};
		std::optional<expression_id> policy;
		bool unified{};
		bool entry_qualifier{};
		std::optional<std::uint32_t> used_bytes_mask{};

		[[nodiscard]] bool any() const noexcept
		{
			return level1 != level1_eviction::normal || level2 != level2_eviction::none
			    || prefetch_size != 0 || policy || mmio || readonly_proxy || unified
			    || used_bytes_mask;
		}
	};

	struct load
	{
		address_space space{};
		expression_id address;
		memory_access access{};
		memory_scope scope{};
		cache_hints hints{};
		memory_type element{};
	};

	struct store
	{
		address_space space{};
		expression_id address;
		expression_id value;
		memory_access access{};
		memory_scope scope{};
		cache_hints hints{};
		memory_type element{};
	};

	struct generic_to_space
	{
		address_space space{};
		expression_id address;
	};

	struct space_to_generic
	{
		address_space space{};
		expression_id address;
	};

	// Whether the generic `address` falls within the window of `space`.
	struct space_test
	{
		address_space space{};
		expression_id address;
	};

	// Compact result `index` of the enclosing vector_load, excluding sink lanes.
	// A b128 element is the whole 128-bit value.
	struct vector_element
	{
		std::uint8_t index{};
	};

	// One naturally aligned access of 1, 2, 4 or 8 elements (1 only for b128 or assembly).
	// Assembly extends bytes to 16 bits. For repeated destinations the last lane wins.
	struct vector_load
	{
		address_space space{};
		memory_access access{};
		memory_scope scope{};
		memory_type type{};
		width element{};
		std::uint8_t count{};
		expression_id address;
		cache_hints hints{};
		std::array<variable_id, 8> destinations{};
		std::array<expression_id, 8> values{};
		// Bit i skips physical lane i; destinations and values contain only live lanes.
		std::uint8_t sinks{};
	};

	// Same alignment and lane counts as vector_load. Values determine element width.
	struct vector_store
	{
		address_space space{};
		memory_access access{};
		memory_scope scope{};
		memory_type type{};
		std::uint8_t count{};
		expression_id address;
		cache_hints hints{};
		std::array<expression_id, 8> values{};
		// Bit i skips physical lane i; values contain only live lanes.
		std::uint8_t sinks{};
	};
}
