#pragma once

#include <kerneldec/ptx/instructions/special_registers.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <array>
#include <cstdint>
#include <variant>

namespace kerneldec::ptx
{
	struct move_value
	{
		scalar_type type;
		register_operand destination;
		operand source;
	};

	struct move_literal
	{
		immediate value;
		source_span span;
	};

	// A source sink (monostate) contributes zero without participating in type inference.
	using move_lane = std::variant<register_operand, special_register_operand, move_literal,
	    std::monostate>;

	struct move_vector_source
	{
		std::array<move_lane, 4> elements{};
		std::uint8_t count{};
		source_span span;
	};

	struct move_pack
	{
		scalar_type type;
		register_operand destination;
		move_vector_source source;
	};

	// A scalar source is unpacked; a .v2 or .v4 source is copied lane for lane.
	struct move_unpack
	{
		scalar_type type;
		vector_operand destination;
		std::variant<operand, move_vector_source> source;
	};
}
