#pragma once

#include "context.hh"

namespace kerneldec::cuda::render
{
	void require_half_header( context& renderer, ir::half_format format );
}
