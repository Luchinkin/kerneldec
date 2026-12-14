#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ir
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

	// Measured on hardware: primary arithmetic on extended parts is exact except
	// shifts, which use unsigned counts and wrap to 64 bits.
	// On saturation, including byte/half merges, shifts wrap to 34 bits before
	// clamping to the 32-bit range. For other operations, a merge maps negative
	// or oversized results to the part maximum. Whole-word saturation clamps
	// signed results to 32 bits but only raises negative unsigned results to zero.
	// Secondary min/max compare against `addend` with destination signedness.
	// Add/sub and saturated shifts use the low 32 bits (sign-extended to 33 bits
	// for unsigned comparison). Other results retain full precision, including
	// 64 bits for shifts; unsigned comparison ranks negatives above any addend.
	struct video_scalar
	{
		video_operation operation{};
		comparison relation{};
		bool destination_signed{};
		bool left_signed{};
		bool right_signed{};
		bool saturate{};
		bool clamp_shift{};
		video_part destination_part{ video_part::word };
		video_part left_part{ video_part::word };
		video_part right_part{ video_part::word };
		video_secondary secondary{};
		expression_id left;
		expression_id right;
		std::optional<expression_id> addend;
	};

	// Sign-extend the addend and shift the exact sum arithmetically right.
	// Unsigned saturation interprets the shifted result as an unsigned 64-bit value.
	struct video_multiply_add
	{
		bool left_signed{};
		bool right_signed{};
		video_part left_part{ video_part::word };
		video_part right_part{ video_part::word };
		bool negate_product{};
		bool negate_addend{};
		bool plus_one{};
		std::uint8_t shift{};
		bool saturate{};
		bool signed_result{};
		expression_id left;
		expression_id right;
		expression_id addend;
	};

	// SIMD video per PTX ISA 9.7.20.2: lanes are gathered from the bytes of {b, a} with
	// `__byte_perm` selectors, then merged into `addend` under `mask` or, when
	// `accumulate`, summed (as signed lane results) onto it.
	struct video_simd
	{
		video_operation operation{};
		comparison relation{};
		std::uint8_t lanes{};
		bool destination_signed{};
		bool left_signed{};
		bool right_signed{};
		bool saturate{};
		bool accumulate{};
		std::uint8_t mask{};
		std::uint16_t left_select{};
		std::uint16_t right_select{};
		expression_id left;
		expression_id right;
		expression_id addend;
	};
}
