#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	enum class permute_mode : std::uint8_t
	{
		generic,
		forward_four_extract,
		backward_four_extract,
		replicate_eight,
		edge_clamp_left,
		edge_clamp_right,
		replicate_sixteen,
	};

	struct population_count
	{
		expression_id value;
	};

	struct count_leading_zeros
	{
		expression_id value;
	};

	struct bit_reverse
	{
		expression_id value;
	};

	struct bit_field_extract
	{
		expression_id value;
		expression_id position;
		expression_id length;
		bool sign_extend{};
	};

	struct bit_field_insert
	{
		expression_id insert;
		expression_id base;
		expression_id position;
		expression_id length;
	};

	struct byte_permute
	{
		permute_mode mode{};
		expression_id low;
		expression_id high;
		expression_id selector;
	};

	struct find_nth_set
	{
		expression_id mask;
		expression_id base;
		expression_id offset;
	};

	struct sign_zero_extend
	{
		expression_id value;
		expression_id size;
		bool clamp{};
		bool sign_extend{};
	};

	struct bit_mask
	{
		expression_id start;
		expression_id size;
		bool clamp{};
	};
}
