#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	enum class surface_geometry : std::uint8_t
	{
		d1,
		d2,
		d3,
		array1d,
		array2d,
	};

	enum class surface_clamp : std::uint8_t
	{
		trap,
		clamp,
		zero,
	};

	// Cache operators (`.ca .cg .cs .cv` loads, `.wb .cg .cs .wt` stores).
	enum class surface_cache : std::uint8_t
	{
		ca,
		cg,
		cs,
		cv,
		wb,
		wt,
	};

	// Loads zero-extend in lane order. The array index precedes spatial coordinates,
	// the first of which is a byte offset. Padding elements are not read.
	struct surface_load
	{
		surface_geometry geometry{};
		surface_clamp clamp{};
		std::optional<surface_cache> cache;
		width element{};
		std::uint8_t count{};
		expression_id handle;
		std::uint8_t coordinate_count{};
		std::array<expression_id, 3> coordinates{};
		std::array<variable_id, 4> destinations{};
	};

	// Formatted stores address samples and convert 32-bit values to the surface
	// format. Unformatted stores address bytes.
	struct surface_store
	{
		bool formatted{};
		surface_geometry geometry{};
		surface_clamp clamp{};
		std::optional<surface_cache> cache;
		std::uint8_t count{};
		expression_id handle;
		std::uint8_t coordinate_count{};
		std::array<expression_id, 3> coordinates{};
		std::array<expression_id, 4> values{};
	};

	enum class surface_reduction : std::uint8_t
	{
		add,
		minimum,
		maximum,
		bitwise_and,
		bitwise_or,
	};

	enum class surface_data : std::uint8_t
	{
		b32,
		u32,
		s32,
		b64,
		u64,
		s64,
	};

	// Atomic surface object reduction with `value`: byte addressed, or `formatted` (sample
	// addressed; `.b32`/`.b64` data takes the signedness of the surface format).
	struct surface_reduce
	{
		bool formatted{};
		surface_reduction operation{};
		surface_data type{};
		surface_geometry geometry{};
		surface_clamp clamp{};
		expression_id handle;
		std::uint8_t coordinate_count{};
		std::array<expression_id, 3> coordinates{};
		expression_id value;
	};
}
