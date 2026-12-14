#pragma once

#include <cstdint>
#include <utility>

namespace kerneldec::ir
{
	enum class width : std::uint8_t
	{
		b1,
		b8,
		b16,
		b32,
		b64,
		// `.b128` registers: only moved, loaded, stored and exchanged as a whole.
		b128,
	};

	[[nodiscard]] constexpr unsigned bit_count( width type ) noexcept
	{
		switch ( type )
		{
		case width::b1:
			return 1;
		case width::b8:
			return 8;
		case width::b16:
			return 16;
		case width::b32:
			return 32;
		case width::b64:
			return 64;
		case width::b128:
			return 128;
		}
		std::unreachable();
	}

	struct variable_id
	{
		std::uint32_t index{};

		bool operator==( const variable_id& ) const = default;
	};

	struct parameter_id
	{
		std::uint32_t index{};

		bool operator==( const parameter_id& ) const = default;
	};

	struct label_id
	{
		std::uint32_t index{};

		bool operator==( const label_id& ) const = default;
	};

	struct expression_id
	{
		std::uint32_t index{};

		bool operator==( const expression_id& ) const = default;
	};

	enum class builtin : std::uint8_t
	{
		thread_index,
		block_dimension,
		block_index,
		grid_dimension,
		lane_index,
		warp_index,
		warp_count,
		sm_index,
		sm_count,
		grid_launch,
		lane_mask_equal,
		lane_mask_less_equal,
		lane_mask_less,
		lane_mask_greater_equal,
		lane_mask_greater,
		clock,
		clock_high,
		clock64,
		global_timer,
		global_timer_low,
		global_timer_high,
		dynamic_shared_memory_size,
		total_shared_memory_size,
		environment,
		cluster_index,
		cluster_count,
		cluster_block_index,
		cluster_block_count,
		cluster_block_rank,
		cluster_block_rank_count,
		explicit_cluster,
		// %pm<index> and %pm<index>_64.
		performance_monitor,
		performance_monitor64,
		reserved_shared_memory_begin,
		reserved_shared_memory_end,
		reserved_shared_memory_capacity,
		// %reserved_smem_offset_<index>.
		reserved_shared_memory_offset,
		aggregate_shared_memory_size,
		current_graph_exec,
		locality_domain,
		locality_domain_supplemental,
	};

	enum class dimension : std::uint8_t
	{
		x,
		y,
		z,
	};

	enum class address_space : std::uint8_t
	{
		global,
		shared,
		local,
		constant,
		generic,
		// Kernel parameters (`.param::entry`), addressed through CUDA grid constants.
		param,
	};

	enum class comparison : std::uint8_t
	{
		eq,
		ne,
		ult,
		ule,
		ugt,
		uge,
		slt,
		sle,
		sgt,
		sge,
	};
}
