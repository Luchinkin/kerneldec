#pragma once

#include "families.hh"

#include <cstdint>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace kerneldec::semantics
{
	// Lane-private shared storage: a 16-byte copy slot at %slot (32-bit window address)
	// and %slot_wide (64-bit window address), and an mbarrier at %bar, %bar_wide and the
	// generic %bar_generic. %active tells whether the dispatched instruction executes.
	extern const std::string_view lane_declarations;
	void write_lane_setup( std::ostream& out );

	// The window address register of the lane's mbarrier for a `""`, `.shared` or
	// `.shared::cta` spelling.
	[[nodiscard]] std::string_view barrier_operand( std::string_view space );

	// Polls test_wait on `state` against the lane's mbarrier at most 2^20 times; %waited
	// tells whether the phase completed.
	void write_spin( std::ostream& out, std::string_view state, std::string_view label );

	// ORs predicate `flag` into %value at bit `shift`.
	void write_flag( std::ostream& out, std::string_view flag, unsigned shift );

	// One input per launched thread: pseudo-random a, b and c, and guards that differ
	// between lanes of a block.
	[[nodiscard]] std::vector<input> lane_inputs();
}
