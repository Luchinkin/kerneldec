#pragma once

#include <kerneldec/ptx/instructions/texture.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class surface_geometry : std::uint8_t
	{
		d1,
		d2,
		d3,
		array1d,
		array2d,
	};

	// Out-of-bounds handling: `.trap`, `.clamp`, `.zero`.
	enum class surface_clamp : std::uint8_t
	{
		trap,
		clamp,
		zero,
	};

	// Cache operators: `.ca .cg .cs .cv` for suld, `.wb .cg .cs .wt` for sust.
	enum class surface_cache : std::uint8_t
	{
		ca,
		cg,
		cs,
		cv,
		wb,
		wt,
	};

	// suld.b.geom{.cop}{.v2,.v4}.btype.clamp d, [a, b] through a `.u64` surface object
	// handle; `data` holds the destination elements (one for scalar forms).
	struct surface_load
	{
		surface_geometry geometry{};
		surface_clamp clamp{};
		std::optional<surface_cache> cache;
		scalar_type type;
		vector_operand data;
		register_operand handle;
		vector_operand coordinates;
	};

	// sust.b.geom{.cop}{.v2,.v4}.btype.clamp [a, b], c and the formatted
	// sust.p.geom{.v2,.v4}.b32.clamp [a, b], c; `data` holds the source elements.
	struct surface_store
	{
		bool formatted{};
		surface_geometry geometry{};
		surface_clamp clamp{};
		std::optional<surface_cache> cache;
		scalar_type type;
		vector_operand data;
		register_operand handle;
		vector_operand coordinates;
	};

	enum class surface_reduction : std::uint8_t
	{
		add,
		minimum,
		maximum,
		bitwise_and,
		bitwise_or,
	};

	// sured.{b,p}.op.geom.ctype.clamp [a, b], c (byte or sample addressing).
	struct surface_reduce
	{
		bool formatted{};
		surface_reduction operation{};
		surface_geometry geometry{};
		surface_clamp clamp{};
		scalar_type type;
		register_operand handle;
		vector_operand coordinates;
		register_operand value;
	};

	// suq.attribute.b32 d, [a].
	struct surface_query
	{
		texture_attribute attribute{};
		scalar_type type;
		register_operand destination;
		register_operand handle;
	};
}
