#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	enum class special_register_kind : std::uint8_t
	{
		tid,
		ntid,
		ctaid,
		nctaid,
		laneid,
		warpid,
		nwarpid,
		smid,
		nsmid,
		gridid,
		lanemask_eq,
		lanemask_le,
		lanemask_lt,
		lanemask_ge,
		lanemask_gt,
		clock,
		clock_hi,
		clock64,
		globaltimer,
		globaltimer_lo,
		globaltimer_hi,
		dynamic_smem_size,
		total_smem_size,
		envreg,
		clusterid,
		nclusterid,
		cluster_ctaid,
		cluster_nctaid,
		cluster_ctarank,
		cluster_nctarank,
		is_explicit_cluster,
		// %pm<index> and %pm<index>_64.
		performance_monitor,
		performance_monitor64,
		reserved_smem_offset_begin,
		reserved_smem_offset_end,
		reserved_smem_offset_cap,
		// %reserved_smem_offset_<index>.
		reserved_smem_offset,
		aggr_smem_size,
		current_graph_exec,
		locality_domain_id,
		locality_domain_supplemental_sm,
	};

	enum class special_register_component : std::uint8_t
	{
		x,
		y,
		z,
		w,
	};

	inline constexpr unsigned environment_register_count = 32;

	struct special_register_operand
	{
		special_register_kind kind{};
		special_register_component component{};
		std::uint8_t index{};
		source_span span;
	};

	struct move_special_register
	{
		scalar_type type;
		register_operand destination;
		special_register_operand source;
	};
}
