// Packed set: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	enum class packed_operation : std::uint8_t
	{
		add,
		subtract,
		minimum,
		maximum,
		negate,
		set_eq,
		set_ne,
		set_lt,
		set_le,
		set_gt,
		set_ge,
		set_lo,
		set_ls,
		set_hi,
		set_hs,
	};

	// Splits both 32-bit operands into lanes of `lane_bits` (8, 16, or 32), low lane first,
	// and computes each lane exactly: add/subtract wrap unless `saturate` clamps them to the
	// lane range, min/max compare as signed iff `signed_lanes`, negate wraps (it reads only
	// `left`), and `relu` raises negative results to zero. Each `set` lane is all ones for
	// true and zero for false; the unsigned comparison aliases retain their own spellings.
	struct packed_integer
	{
		packed_operation operation{};
		std::uint8_t lane_bits{};
		bool signed_lanes{};
		bool saturate{};
		bool relu{};
		expression_id left;
		expression_id right;
	};
}
