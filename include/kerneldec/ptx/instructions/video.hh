#pragma once

#include <kerneldec/ptx/instructions/compare.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class video_operation : std::uint8_t
	{
		add,
		subtract,
		absolute_difference,
		minimum,
		maximum,
		shift_left,
		shift_right,
		compare,
		average,
	};

	// Byte, half-word, or whole-word part of a scalar video operand.
	enum class video_part : std::uint8_t
	{
		b0,
		b1,
		b2,
		b3,
		h0,
		h1,
		word,
	};

	enum class video_secondary : std::uint8_t
	{
		none,
		add,
		minimum,
		maximum,
	};

	struct video_source
	{
		operand value;
		video_part part{ video_part::word };
		bool negated{};
	};

	// vadd, vsub, vabsdiff, vmin, vmax, vshl, vshr, and vset; vset has no destination type.
	struct video_scalar
	{
		video_operation operation{};
		comparison relation{};
		scalar_type destination_type;
		scalar_type left_type;
		scalar_type right_type;
		bool saturate{};
		bool clamp_shift{};
		video_secondary secondary{};
		register_operand destination;
		video_part destination_part{ video_part::word };
		video_source left;
		video_source right;
		std::optional<video_source> addend;
	};

	enum class video_scale : std::uint8_t
	{
		none,
		shift7,
		shift15,
	};

	struct video_multiply_add
	{
		scalar_type destination_type;
		scalar_type left_type;
		scalar_type right_type;
		bool plus_one{};
		bool saturate{};
		video_scale scale{};
		register_operand destination;
		video_source left;
		video_source right;
		video_source addend;
	};

	// Two half-word or four byte lanes; vset2/vset4 have no destination type.
	struct video_simd
	{
		video_operation operation{};
		comparison relation{};
		std::uint8_t lanes{};
		scalar_type destination_type;
		scalar_type left_type;
		scalar_type right_type;
		bool saturate{};
		bool accumulate{};
		// Bit i set: result lane i is written (merge) or accumulated.
		std::uint8_t mask{};
		// Source lane per result lane, indexing the lanes of `a` then `b`.
		std::array<std::uint8_t, 4> left_lanes{};
		std::array<std::uint8_t, 4> right_lanes{};
		register_operand destination;
		register_operand left;
		register_operand right;
		register_operand addend;
	};
}
