#pragma once

#include "context.hh"

#include <cstddef>

namespace kerneldec::ptx::decode
{
	// A vector of `count` registers; a singleton may omit its braces.
	bool coordinate_vector( context& input, vector_operand& result, std::size_t count );
	// [a, c] with the `.u64` texture or surface handle register a and `count` coordinates.
	bool resource_address( context& input, register_operand& handle,
	    vector_operand& coordinates, std::size_t count );
	bool resource_handle( context& input, register_operand& handle );
}
