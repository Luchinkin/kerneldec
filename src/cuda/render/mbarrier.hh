#pragma once

#include "context.hh"

namespace kerneldec::cuda::render
{
	void require_ptx_header( context& renderer );

	// A `std::uint64_t*` generic pointer to the mbarrier at `address` in `space`.
	void barrier_pointer(
	    context& renderer, ir::address_space space, ir::expression_id address );
}
