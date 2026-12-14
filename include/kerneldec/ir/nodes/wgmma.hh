// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90a).
#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <string>
#include <vector>

namespace kerneldec::ir
{
	enum class warpgroup_operand_kind : std::uint8_t
	{
		// Read/write register.
		accumulator,
		input,
		// A `.b32` expression restricted to 0 or 1.
		predicate,
		immediate,
	};

	struct warpgroup_operand
	{
		warpgroup_operand_kind kind{};
		width type{};
		// The variable index (accumulator), read expression index (input, predicate), or
		// the two's-complement value (immediate).
		std::uint64_t value{};
	};

	// `{a, b, ...}` when `vector`, otherwise a single operand.
	struct warpgroup_group
	{
		bool vector{};
		std::uint8_t count{};
	};

	// Groups partition consecutive operands in PTX order (ISA 9.7.17).
	struct warpgroup_statement
	{
		std::string opcode;
		std::vector<warpgroup_operand> operands;
		std::vector<warpgroup_group> groups;
	};
}
