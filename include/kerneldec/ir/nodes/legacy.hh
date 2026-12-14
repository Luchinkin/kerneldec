#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	enum class legacy_shuffle_mode : std::uint8_t
	{
		up,
		down,
		butterfly,
		index,
	};

	// `shfl.mode.b32` without `.sync` (PTX ISA 9.7.10.5): `destination` takes `value` from
	// the lane that `lane` and `clamp` select among the active threads, `in_range` whether
	// that lane was in range.
	struct legacy_shuffle
	{
		legacy_shuffle_mode mode{};
		variable_id destination;
		std::optional<variable_id> in_range;
		expression_id value;
		expression_id lane;
		expression_id clamp;
	};

	enum class legacy_vote_mode : std::uint8_t
	{
		all,
		any,
		uniform,
		ballot,
	};

	// `vote.mode` without `.sync` (PTX ISA 9.7.15.9) over the active threads of the warp:
	// a b1 `destination` for all/any/uni, the b32 ballot otherwise. `predicate` is read
	// negated when `negated` is set.
	struct legacy_vote
	{
		legacy_vote_mode mode{};
		variable_id destination;
		expression_id predicate;
		bool negated{};
	};
}
