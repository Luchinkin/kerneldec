#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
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

	// No mipmap qualifier, `.base`, `.level`, `.grad`; the first two select level 0.
	enum class texture_lod : std::uint8_t
	{
		implicit,
		base,
		level,
		gradient,
	};

	// The element type of the results: four 32-bit values, four `.f16` values, or two
	// `.f16x2` pairs.
	enum class texture_element : std::uint8_t
	{
		f32,
		s32,
		u32,
		f16,
		f16x2,
	};

	// The geometry's `.s32` texel offsets: one for 1d/a1d, three for 3d, two otherwise;
	// unused elements repeat the last one. Bit i of `immediate_mask` marks element i as an
	// immediate (a constant expression the instruction spells literally).
	struct texture_offsets
	{
		std::array<expression_id, 3> values{};
		std::uint8_t immediate_mask{};
	};

	// tex or tld4 (gather one component across the bilerp footprint). The array index
	// or sample comes first; padding coordinates are not read. Only `.level` reads
	// `level` (.s32 for integer coordinates), and only `.grad` reads gradients.
	struct texture_fetch
	{
		texture_geometry geometry{};
		texture_lod lod{};
		texture_element element{};
		bool integer_coordinates{};
		std::optional<std::uint8_t> gather;
		expression_id handle;
		std::uint8_t coordinate_count{};
		std::array<expression_id, 4> coordinates{};
		expression_id level;
		std::uint8_t gradient_count{};
		std::array<expression_id, 3> gradient_x{};
		std::array<expression_id, 3> gradient_y{};
		std::optional<texture_offsets> offsets;
		std::optional<expression_id> depth;
		// Empty for a discarded lane (`_`) or an unused pair slot.
		std::array<std::optional<variable_id>, 4> destinations{};
		std::optional<variable_id> resident;
	};

	enum class resource_attribute : std::uint8_t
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

	// A 32-bit txq (texture, optionally for mipmap `level`) or suq (`surface`) attribute
	// of a resource handle.
	struct resource_query
	{
		resource_attribute attribute{};
		bool surface{};
		std::optional<expression_id> level;
		expression_id handle;
	};

	enum class opaque_type : std::uint8_t
	{
		texref,
		samplerref,
		surfref,
	};

	// istypep: whether the 64-bit handle refers to an opaque variable of `type`.
	struct opaque_type_test
	{
		opaque_type type{};
		expression_id handle;
	};
}
