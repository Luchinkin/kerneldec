#pragma once

#include "context.hh"

#include <string_view>

namespace kerneldec::cuda::render
{
	// A `qualifiers type*` generic pointer to `address` in `space`.
	void space_pointer( context& renderer, std::string_view qualifiers, std::string_view type,
	    ir::address_space space, ir::expression_id address );

	void write_cuda_ptx_include( ir::width type, std::string_view prefix, std::string& output );
}
