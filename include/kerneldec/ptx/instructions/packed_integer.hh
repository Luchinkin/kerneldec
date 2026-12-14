#pragma once

#include <kerneldec/ptx/operands.hh>

#include <cstdint>

namespace kerneldec::ptx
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

	// Lane layout of the 32-bit operands: one 32-bit lane, two halves, or four bytes.
	enum class packed_format : std::uint8_t
	{
		u32,
		s32,
		u16x2,
		s16x2,
		u8x4,
		s8x4,
	};

	// Lane-wise integer arithmetic and comparisons on 32-bit operands. `set` produces
	// an all-ones mask in each true lane and zero otherwise. `negate` reads only `left`.
	struct packed_integer
	{
		packed_operation operation{};
		packed_format format{};
		bool saturate{};
		bool relu{};
		register_operand destination;
		operand left;
		operand right;
	};
}
