#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class comparison : std::uint8_t
	{
		eq,
		ne,
		lt,
		le,
		gt,
		ge,
		lo,
		ls,
		hi,
		hs,
		equ,
		neu,
		ltu,
		leu,
		gtu,
		geu,
		num,
		nan,
	};

	enum class boolean_operation : std::uint8_t
	{
		conjunction,
		disjunction,
		exclusive_disjunction,
	};

	struct predicate_combination
	{
		boolean_operation operation{};
		bool negated{};
		operand predicate;
	};

	struct compare
	{
		comparison relation{};
		bool flush_subnormals{};
		scalar_type type;
		register_or_sink destination;
		std::optional<register_or_sink> complement;
		operand left;
		operand right;
		std::optional<predicate_combination> combination;
	};

	struct compare_set
	{
		comparison relation{};
		bool flush_subnormals{};
		scalar_type result_type;
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		std::optional<predicate_combination> combination;
	};

	struct select
	{
		scalar_type type;
		register_operand destination;
		operand when_true;
		operand when_false;
		register_operand condition;
	};

	struct sign_select
	{
		bool floating_condition{};
		bool flush_subnormals{};
		scalar_type type;
		register_operand destination;
		operand when_non_negative;
		operand when_negative;
		operand selector;
	};
}
