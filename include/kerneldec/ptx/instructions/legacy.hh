#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	// `mad{.ftz}{.sat}.f32 d, a, b, c;` without a rounding modifier, legal only for
	// `.target sm_1x` (PTX ISA 9.7.3.7). `type_span` locates `.f32` for target errors.
	struct legacy_multiply_add
	{
		bool flush_subnormals{};
		bool saturate{};
		scalar_type type;
		source_span type_span;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	enum class legacy_shuffle_mode : std::uint8_t
	{
		up,
		down,
		butterfly,
		index,
	};

	// `shfl.mode.b32 d{|p}, a, b, c;` without `.sync` (PTX ISA 9.7.10.5).
	struct legacy_shuffle
	{
		legacy_shuffle_mode mode{};
		scalar_type type;
		source_span type_span;
		register_operand destination;
		std::optional<register_operand> in_range;
		operand value;
		operand lane;
		operand clamp;
	};

	enum class legacy_vote_mode : std::uint8_t
	{
		all,
		any,
		uniform,
		ballot,
	};

	// `vote.mode.pred d, {!}a;` / `vote.ballot.b32 d, {!}a;` without `.sync`
	// (PTX ISA 9.7.15.9).
	struct legacy_vote
	{
		legacy_vote_mode mode{};
		scalar_type type;
		source_span type_span;
		register_operand destination;
		register_operand predicate;
		bool negated{};
	};
}
