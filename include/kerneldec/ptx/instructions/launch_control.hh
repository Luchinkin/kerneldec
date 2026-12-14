#pragma once

#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	// `clusterlaunchcontrol.try_cancel.async{.shared::cta}.mbarrier::complete_tx::bytes
	// {.multicast::cluster::all}.b128 [addr], [mbar];` (PTX ISA 9.7.15.18).
	struct launch_cancel_request
	{
		memory_space space{};
		bool multicast{};
		scalar_type type;
		address_operand response;
		address_operand barrier;
	};

	enum class cancel_query : std::uint8_t
	{
		is_canceled,
		first_ctaid,
		first_ctaid_x,
		first_ctaid_y,
		first_ctaid_z,
	};

	// query_cancel (PTX ISA 9.7.15.19): is_canceled writes a predicate;
	// get_first_ctaid writes a .v4 (sinks allowed) or one .b32 coordinate.
	struct launch_cancel_query
	{
		cancel_query query{};
		scalar_type result_type;
		scalar_type type;
		register_operand predicate;
		vector_operand ctaid;
		register_operand coordinate;
		register_operand response;
	};
}
