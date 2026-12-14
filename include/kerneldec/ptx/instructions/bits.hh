#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>

namespace kerneldec::ptx
{
	enum class bit_unary_operation : std::uint8_t
	{
		population_count,
		count_leading_zeros,
		find_most_significant,
		find_most_significant_shift,
		bit_reverse,
		logical_not,
	};

	enum class permute_mode : std::uint8_t
	{
		generic,
		f4e,
		b4e,
		rc8,
		ecl,
		ecr,
		rc16,
	};

	enum class field_mode : std::uint8_t
	{
		clamp,
		wrap,
	};

	struct bit_unary
	{
		bit_unary_operation operation{};
		scalar_type type;
		register_operand destination;
		operand source;
	};

	struct bit_field_extract
	{
		scalar_type type;
		register_operand destination;
		operand source;
		operand position;
		operand length;
	};

	struct bit_field_insert
	{
		scalar_type type;
		register_operand destination;
		operand insert;
		operand base;
		operand position;
		operand length;
	};

	struct permute
	{
		permute_mode mode{};
		scalar_type type;
		register_operand destination;
		operand low;
		operand high;
		operand selector;
	};

	struct find_nth_set
	{
		scalar_type type;
		register_operand destination;
		operand mask;
		operand base;
		operand offset;
	};

	struct sign_zero_extend
	{
		field_mode mode{};
		scalar_type type;
		register_operand destination;
		operand source;
		operand size;
	};

	struct bit_mask
	{
		field_mode mode{};
		scalar_type type;
		register_operand destination;
		operand start;
		operand size;
	};
}
