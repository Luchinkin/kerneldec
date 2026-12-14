#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class convert_rounding : std::uint8_t
	{
		nearest_even,
		toward_zero,
		toward_negative,
		toward_positive,
		// .rna: nearest, ties away from zero (only cvt.tf32.f32).
		nearest_away,
		// .rs: stochastic rounding with the random bits of an extra operand.
		stochastic,
	};

	struct convert_rounding_modifier
	{
		convert_rounding mode{};
		bool integral{};
		source_span span;
	};

	struct float_convert
	{
		source_span opcode_span;
		std::optional<convert_rounding_modifier> rounding;
		std::optional<source_span> flush_subnormal;
		std::optional<source_span> saturate;
		std::optional<source_span> relu;
		std::optional<source_span> saturate_finite;
		std::optional<source_span> positive_zero;
		scalar_type destination_type;
		scalar_type source_type;
		register_operand destination;
		operand source;
		// .f16x2/.bf16x2 destinations: source fills the high half, low_source the low half.
		std::optional<operand> low_source;
		// The rbits operand of .rs.
		std::optional<operand> random_bits;
	};

	enum class narrow_format : std::uint8_t
	{
		f32,
		f16x2,
		bf16x2,
		tf32,
		e4m3x2,
		e5m2x2,
		e2m3x2,
		e3m2x2,
		e2m1x2,
		ue8m0x2,
		ue5m3x2,
		s2f6x2,
		e4m3x4,
		e5m2x4,
		e2m3x4,
		e3m2x4,
		e2m1x4,
	};

	// .scaled::n1::ue8m0 (one .b8 scale factor) or .scaled::n2::ue8m0 (two in a .b16).
	enum class convert_scale : std::uint8_t
	{
		single,
		pair,
	};

	struct convert_scale_factor
	{
		convert_scale kind{};
		source_span modifier;
		operand value;
	};

	// cvt to or from .tf32 and the packed fp8, fp6, fp4, ue8m0, ue5m3 and s2f6 formats.
	struct narrow_convert
	{
		source_span opcode_span;
		std::optional<convert_rounding_modifier> rounding;
		std::optional<source_span> flush_subnormal;
		std::optional<source_span> saturate;
		std::optional<source_span> relu;
		std::optional<source_span> saturate_finite;
		std::optional<source_span> positive_zero;
		narrow_format destination_format{};
		narrow_format source_format{};
		register_operand destination;
		operand source;
		// Two .f32 sources: source fills the high lane, low_source the low lane.
		std::optional<operand> low_source;
		// x4 results: the braced {a, b, e, f} sources, a filling the highest lane.
		std::optional<source_vector> lanes;
		// The rbits operand of .rs.
		std::optional<operand> random_bits;
		std::optional<convert_scale_factor> scale;
	};
}
