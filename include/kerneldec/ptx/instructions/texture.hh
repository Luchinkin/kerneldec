#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class texture_geometry : std::uint8_t
	{
		d1,
		d2,
		d3,
		array1d,
		array2d,
		cube,
		array_cube,
		multisample2d,
		array_multisample2d,
	};

	enum class texture_lod : std::uint8_t
	{
		implicit,
		base,
		level,
		gradient,
	};

	// tex and tld4 use a `.u64` texture handle. Only tld4 sets `gather` (r, g, b, a).
	// `.v2.f16x2` packs four results into two registers. Offsets may mix registers
	// and integer immediates; count 0 means absent. `depth` is the compare value.
	struct texture_fetch
	{
		texture_geometry geometry{};
		texture_lod lod{};
		std::optional<std::uint8_t> gather;
		scalar_type type;
		scalar_type coordinate_type;
		vector_operand destination;
		std::optional<register_or_sink> resident;
		register_operand handle;
		source_vector coordinates;
		operand level;
		source_vector gradient_x;
		source_vector gradient_y;
		source_vector offsets;
		std::optional<operand> depth;
	};

	enum class texture_attribute : std::uint8_t
	{
		width,
		height,
		depth,
		channel_data_type,
		channel_order,
		normalized_coords,
		array_size,
		num_mipmap_levels,
		num_samples,
		filter_mode,
		addr_mode_0,
		addr_mode_1,
		addr_mode_2,
		memory_layout, // suq only
	};

	// txq{.level}.attribute.b32 d, [a]{, lod}.
	struct texture_query
	{
		texture_attribute attribute{};
		bool level{};
		scalar_type type;
		register_operand destination;
		register_operand handle;
		operand lod;
	};

	enum class opaque_type : std::uint8_t
	{
		texref,
		samplerref,
		surfref,
	};

	// istypep.type p, a.
	struct opaque_type_test
	{
		opaque_type type{};
		register_operand destination;
		register_operand handle;
	};
}
