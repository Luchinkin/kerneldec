#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <string>
#include <vector>

namespace kerneldec::ir
{
	enum class matrix_operand_kind : std::uint8_t
	{
		output,
		input,
		immediate,
	};

	struct matrix_operand
	{
		matrix_operand_kind kind{};
		width type{};
		// The written variable index (output), read expression index (input), or value.
		std::uint64_t value{};
	};

	enum class matrix_group_kind : std::uint8_t
	{
		vector,
		address,
		scalar,
	};

	struct matrix_group
	{
		matrix_group_kind kind{};
		std::uint8_t count{};
	};

	// Groups partition consecutive operands in PTX order (ISA 9.7.16).
	struct tensor_instruction
	{
		std::string opcode;
		std::vector<matrix_operand> operands;
		std::vector<matrix_group> groups;
		bool memory{};
	};
}
