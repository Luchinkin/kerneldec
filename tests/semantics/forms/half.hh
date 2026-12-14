#pragma once

#include "families.hh"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace kerneldec::semantics
{
	using sweep_function = std::function<std::uint64_t( std::uint64_t source )>;

	// Runs `operation`, which reads %a and writes the result_bits-wide %h, on every 16-bit
	// source value: each thread sweeps a contiguous range starting at its input a and stores
	// a hash of the results. A packed source holds the swept value in its low lane and the
	// value with the sign flipped in its high lane.
	[[nodiscard]] form sweep_form( std::string spelling, std::string_view operands, bool packed,
	    unsigned result_bits, sweep_function compute );
}
