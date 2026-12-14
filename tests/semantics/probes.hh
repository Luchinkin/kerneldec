#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::semantics
{
	struct scalar
	{
		std::string name;
		unsigned bits{};
		bool is_signed{};
	};

	struct input
	{
		std::uint64_t a{};
		std::uint64_t b{};
		std::uint64_t c{};
		std::uint64_t guard{};
		bool operator==( const input& ) const = default;
	};

	struct form;

	using body_generator = std::function<void( const form& item, std::ostream& out )>;
	using reference_function = std::function<std::uint64_t( const form& item,
	    std::span<const input> launch_inputs, std::size_t thread, unsigned guard_mode )>;

	enum class resource_kind : std::uint8_t
	{
		none,
		// Mipmapped when `levels` > 1.
		array_texture,
		// Linear device memory behind a texture object (tex.1d with .s32 coordinates).
		buffer_texture,
		surface,
	};

	enum class texel_contents : std::uint8_t
	{
		random_bits,
		// Floating-point channels hold integers in [-64, 63], so filtered results are exact.
		small_integers,
	};

	// 1D resources use height 0. For layered resources, depth counts layers (six per cube).
	struct resource
	{
		resource_kind kind{};
		unsigned width{};
		unsigned height{};
		unsigned depth{};
		bool layered{};
		bool cubemap{};
		unsigned levels = 1;
		unsigned channels = 4;
		unsigned channel_bits = 32;
		// 'u', 's' or 'f'.
		char channel_kind = 'u';
		texel_contents contents{};
		bool normalized_read{};
		bool linear_filter{};
		bool normalized_coordinates{};
		// CUDA address mode: 0 wrap, 1 clamp, 2 mirror, 3 border.
		unsigned address_mode = 1;
	};

	// Mipmaps preserve zero heights and layer counts.
	[[nodiscard]] std::array<unsigned, 3> level_extent(
	    const resource& object, unsigned level );
	// Raw channel bits; z identifies a 3D slice or layer.
	[[nodiscard]] std::uint32_t resource_channel( const resource& object, unsigned level,
	    unsigned x, unsigned y, unsigned z, unsigned channel );
	// The little-endian element bytes of mipmap `level`, x fastest, then y, then z.
	[[nodiscard]] std::vector<std::uint8_t> resource_bytes(
	    const resource& object, unsigned level );
	using resource_reference_function = std::function<std::vector<std::uint8_t>(
	    const form& item, std::span<const input> launch_inputs, unsigned guard_mode )>;

	// Cancellation is checked grid-wide, with one record per started CTA.
	enum class cancellation_probe : std::uint8_t
	{
		none,
		request,
		is_canceled,
		vector,
		x,
		y,
		z,
	};

	enum class tensor_map_storage : std::uint8_t
	{
		none,
		parameter,
		constant,
	};

	struct form
	{
		std::string name;
		std::string spelling;
		std::string instruction;
		scalar type;
		unsigned destination_bits{};
		std::string parameter_type = "u64";
		unsigned parameter_elements{};
		std::string declarations;
		// Minimum sm_<target>; each target gets its own generated probe module.
		unsigned target = 80;
		// 'a' selects architecture-specific features, 'f' family-specific features.
		char target_variant{};
		std::string module_declarations;
		// Entry directives between the parameter list and the body (`.reqnctapercluster`).
		std::string entry_directives;
		// CTAs per cluster for cuLaunchKernelEx, or the compile-time shape below.
		std::array<unsigned, 3> cluster{};
		// .blocksareclusters: cuLaunchKernel takes grid / cluster, not the CTA grid.
		bool blocks_are_clusters{};
		// A small tiled descriptor passed by value or copied to the constant symbol below.
		tensor_map_storage tensor_map{};
		// The GPU harness passes a bulk::block_bytes global block (forms/bulk.hh) as payload.
		bool bulk_scratch{};
		cancellation_probe cancellation{};
		std::uint64_t preserved_output_bits{};
		std::vector<input> boundaries;
		body_generator body;
		reference_function reference;
		// Texture or surface object passed as the `.u64` payload.
		resource object;
		// If set, reset before each launch and compare level 0 after surface stores.
		resource_reference_function object_reference;
		// Compile and compare opcodes without executing; `reference` and `boundaries` may be empty.
		bool doc_derived{};
		// Must refer to immutable static storage. Equal text is emitted once per module,
		// before the first form that needs it.
		std::string_view shared_declaration{};
	};

	inline constexpr std::uint64_t output_sentinel = 0xa5c39e7186d24bf0ull;
	inline constexpr std::uint64_t parameter_value = 0x80ff7f0181fe008full;
	inline constexpr std::uint64_t parameter_high = 0x735ac4296bd210e3ull;
	inline constexpr char constant_tensor_map[] = "probe_tensor_map";
	inline constexpr std::array<unsigned, 3> grid{ 2, 3, 2 };
	inline constexpr std::array<unsigned, 3> block{ 8, 2, 2 };
	inline constexpr std::size_t thread_count = 384;

	[[nodiscard]] std::vector<form> forms();
	// Emits the forms as one module targeting the highest target among them.
	[[nodiscard]] std::string generate_module( std::span<const form> table );

	// Bound NVCC compile time per module and allow parallel builds.
	inline constexpr std::size_t module_form_limit = 300;

	struct probe_module
	{
		// generated_probes_sm<target><variant>_<index>, or ..._doc_<index> when doc_derived
		std::string stem;
		unsigned target{};
		std::vector<form> forms;
		char target_variant{};
		bool doc_derived{};

		// Only legacy vote and shfl use these targets; sm_13 mad is a regular probe.
		[[nodiscard]] bool legacy_warp() const noexcept
		{
			return target == 12 || target == 20 || target == 30;
		}
	};

	// Balance module sizes up to module_form_limit, preserving order within each target.
	[[nodiscard]] std::vector<probe_module> probe_modules( std::vector<form> table );
	[[nodiscard]] std::uint64_t comparison_mask( const form& item );
	// "120", "120a" or "120f"
	[[nodiscard]] std::string target_name( unsigned target, char variant );
	// Capability is major * 10 + minor. `a` requires an exact match; `f` allows
	// newer devices in the same family.
	[[nodiscard]] bool runs_on( const probe_module& shard, unsigned capability );
	// Sorted unique opcodes of line- or semicolon-delimited statements, excluding
	// guards, braces, comments, directives and labels.
	[[nodiscard]] std::vector<std::string> statement_opcodes( std::string_view text );
	// Only the forms' instruction text contributes required opcodes, not probe setup.
	[[nodiscard]] std::vector<std::string> expected_opcodes( const probe_module& shard );
}
