#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class memory_space : std::uint8_t
	{
		global,
		param,
		shared,
		local,
		constant,
		generic,
	};

	enum class load_access : std::uint8_t
	{
		plain,
		weak,
		cache_all,
		cache_global,
		cache_streaming,
		last_use,
		cache_volatile,
		non_coherent,
		// `.ca.nc`, `.cg.nc`, `.cs.nc` (ld.global.nc with a cache operator).
		cache_all_non_coherent,
		cache_global_non_coherent,
		cache_streaming_non_coherent,
		volatile_access,
		relaxed_cta,
		relaxed_gpu,
		relaxed_sys,
		relaxed_cluster,
		acquire_cta,
		acquire_gpu,
		acquire_sys,
		acquire_cluster,
	};

	enum class store_access : std::uint8_t
	{
		plain,
		weak,
		write_back,
		cache_global,
		cache_streaming,
		write_through,
		volatile_access,
		relaxed_cta,
		relaxed_gpu,
		relaxed_sys,
		relaxed_cluster,
		release_cta,
		release_gpu,
		release_sys,
		release_cluster,
	};

	// PTX ISA 9.7.10.2: global accesses, including through generic addresses.
	enum class level1_eviction : std::uint8_t
	{
		none,
		evict_normal,
		evict_first,
		evict_last,
		no_allocate,
		evict_unchanged,
	};

	enum class level2_eviction : std::uint8_t
	{
		none,
		evict_normal,
		evict_first,
		evict_last,
	};

	// Orthogonal modifiers, including explicit .weak combined with a cache operator.
	struct cache_hints
	{
		level1_eviction level1{};
		level2_eviction level2{};
		bool explicit_weak{};
		bool mmio{};
		bool readonly_proxy{};
		std::uint16_t prefetch_size{};
		std::optional<operand> policy;
		bool unified{};
		// A preceding pragma, not an opcode modifier for the cache requirement tier.
		std::optional<std::uint32_t> used_bytes_mask{};

		[[nodiscard]] bool any() const noexcept
		{
			return level1 != level1_eviction::none || level2 != level2_eviction::none
			    || prefetch_size != 0 || policy || explicit_weak || mmio
			    || readonly_proxy || unified;
		}
	};

	struct load
	{
		memory_space space{};
		bool cta_qualifier{};
		load_access access{};
		scalar_type type;
		register_operand destination;
		address_operand address;
		// ldu: the address is the same across the warp and the data is read-only.
		bool uniform{};
		cache_hints hints{};
	};

	struct vector_load
	{
		memory_space space{};
		bool cta_qualifier{};
		load_access access{};
		scalar_type type;
		vector_operand destination;
		address_operand address;
		bool uniform{};
		cache_hints hints{};
	};

	struct store
	{
		memory_space space{};
		bool cta_qualifier{};
		store_access access{};
		scalar_type type;
		address_operand address;
		operand source;
		cache_hints hints{};
	};

	// A lane without a register is a literal when its bit is set, otherwise a sink.
	struct store_vector
	{
		vector_operand lanes;
		std::array<immediate, vector_operand::capacity> literals{};
		std::uint8_t literal_mask{};
	};

	struct vector_store
	{
		memory_space space{};
		bool cta_qualifier{};
		store_access access{};
		scalar_type type;
		address_operand address;
		store_vector source;
		cache_hints hints{};
	};

	// `entry_qualifier`: `.param::entry`, the kernel-parameter window `.param` names.
	struct convert_address
	{
		memory_space space{};
		bool cta_qualifier{};
		bool entry_qualifier{};
		bool to_generic{};
		scalar_type type;
		register_operand destination;
		operand source;
	};

	struct space_test
	{
		memory_space space{};
		bool cta_qualifier{};
		bool entry_qualifier{};
		register_operand destination;
		register_operand source;
	};
}
