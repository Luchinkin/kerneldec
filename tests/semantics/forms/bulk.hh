#pragma once

#include "semantics/probes.hh"

#include <array>
#include <cstddef>
#include <cstdint>

namespace kerneldec::semantics::bulk
{
	// A form with `bulk_scratch` gets as its `.u64` payload a global block that holds the
	// tensor maps below, 128 bytes each, then one zeroed 64-byte row per thread, then one
	// zeroed 128-byte tensor-map slot per thread.
	inline constexpr std::size_t map_bytes = 128;
	inline constexpr std::size_t scratch_offset = 4096;
	inline constexpr std::size_t row_bytes = 64;
	inline constexpr std::size_t slot_offset = scratch_offset + thread_count * row_bytes;
	inline constexpr std::size_t block_bytes = slot_offset + thread_count * map_bytes;

	enum class element : std::uint8_t
	{
		u32,
		s32,
		u64,
		f32,
	};

	// A tensor map over the probe inputs (one row of four .u64 words a, b, c, guard per
	// thread) or over the scratch rows (sixteen 32-bit words per thread), dense in
	// row-major order. Tiled maps load `box`; im2col maps (`pixels` pixels of `channels`
	// elements, bounding box corners `lower`/`upper` per D/H/W dimension, innermost first)
	// ignore it. `wide` im2col maps are encoded for the im2col::w mode with 64-byte
	// swizzling (W corners lower[0]/upper[0]).
	struct tensor_map
	{
		bool scratch{};
		element type{};
		unsigned rank{};
		std::array<std::uint64_t, 5> extents{};
		std::array<std::uint32_t, 5> box{};
		bool im2col{};
		std::array<int, 3> lower{};
		std::array<int, 3> upper{};
		std::uint32_t channels{};
		std::uint32_t pixels{};
		bool wide{};
	};

	inline constexpr unsigned rows = static_cast<unsigned>( thread_count );

	[[nodiscard]] constexpr std::size_t element_bytes( element type )
	{
		return type == element::u64 ? 8 : 4;
	}

	// A box of 16 bytes and one row in every other dimension.
	[[nodiscard]] constexpr tensor_map tiled(
	    bool scratch, element type, unsigned rank, std::array<std::uint64_t, 5> extents )
	{
		tensor_map result{ scratch, type, rank, extents, {} };
		for ( unsigned dimension = 0; dimension < rank; ++dimension )
		{
			result.box[ dimension ] = dimension == 0
			    ? static_cast<std::uint32_t>( 16 / element_bytes( type ) )
			    : 1;
		}
		return result;
	}

	[[nodiscard]] constexpr tensor_map input_map( unsigned rank )
	{
		constexpr std::array<std::array<std::uint64_t, 5>, 5> extents{ {
		    { 4 * rows },
		    { 4, rows },
		    { 4, 32, rows / 32 },
		    { 4, 8, 4, rows / 32 },
		    { 4, 8, 2, 2, rows / 32 },
		} };
		return tiled( false, element::u64, rank, extents[ rank - 1 ] );
	}

	[[nodiscard]] constexpr tensor_map scratch_map( unsigned rank, element type )
	{
		constexpr std::array<std::array<std::uint64_t, 5>, 5> extents{ {
		    { 16 * rows },
		    { 16, rows },
		    { 16, 32, rows / 32 },
		    { 16, 8, 4, rows / 32 },
		    { 16, 8, 2, 2, rows / 32 },
		} };
		return tiled( true, type, rank, extents[ rank - 1 ] );
	}

	// NWC/NHWC/NDHWC images over the inputs: each thread's row is one pixel of four .u64
	// channels, eight pixels per image; a column holds two pixels of two channels.
	[[nodiscard]] constexpr tensor_map input_im2col( unsigned rank )
	{
		constexpr std::array<std::array<std::uint64_t, 5>, 3> extents{ {
		    { 4, 8, rows / 8 },
		    { 4, 4, 2, rows / 8 },
		    { 4, 2, 2, 2, rows / 8 },
		} };
		tensor_map result{ false, element::u64, rank, extents[ rank - 3 ], {}, true };
		result.lower = { -1, 0, 0 };
		result.upper = { 0, -1, 0 };
		result.channels = 2;
		result.pixels = 2;
		return result;
	}

	// Images over the scratch rows: each thread's row is one image of four pixels of four
	// .u32 channels; a column holds two whole pixels.
	[[nodiscard]] constexpr tensor_map scratch_im2col( unsigned rank )
	{
		constexpr std::array<std::array<std::uint64_t, 5>, 3> extents{ {
		    { 4, 4, rows },
		    { 4, 2, 2, rows },
		    { 4, 2, 1, 2, rows },
		} };
		tensor_map result{ true, element::u32, rank, extents[ rank - 3 ], {}, true };
		result.channels = 4;
		result.pixels = 2;
		return result;
	}

	// im2col::w views of the input images: one pixel of all four channels per load, the W
	// bounding box from -1 to the last column.
	[[nodiscard]] constexpr tensor_map input_im2col_wide( unsigned rank )
	{
		auto result = input_im2col( rank );
		result.lower = { -1, 0, 0 };
		result.upper = {};
		result.channels = 4;
		result.pixels = 1;
		result.wide = true;
		return result;
	}

	// Input maps of rank 1-5 at indices 0-4, .u32 scratch maps at 5-9, .s32 ones at 10-14,
	// an .f32 view of the inputs (eight words per row) at 15, input im2col maps of rank 3-5
	// at 16-18, scratch im2col maps of rank 3-5 at 19-21 and input im2col::w maps of rank
	// 3-5 at 22-24.
	inline constexpr std::size_t float_map = 15;
	inline constexpr std::size_t input_im2col_first = 16;
	inline constexpr std::size_t scratch_im2col_first = 19;
	inline constexpr std::size_t input_wide_first = 22;
	inline constexpr std::array<tensor_map, 25> tensor_maps{ input_map( 1 ), input_map( 2 ),
	    input_map( 3 ), input_map( 4 ), input_map( 5 ), scratch_map( 1, element::u32 ),
	    scratch_map( 2, element::u32 ), scratch_map( 3, element::u32 ),
	    scratch_map( 4, element::u32 ), scratch_map( 5, element::u32 ),
	    scratch_map( 1, element::s32 ), scratch_map( 2, element::s32 ),
	    scratch_map( 3, element::s32 ), scratch_map( 4, element::s32 ),
	    scratch_map( 5, element::s32 ), tiled( false, element::f32, 2, { 8, rows } ),
	    input_im2col( 3 ), input_im2col( 4 ), input_im2col( 5 ), scratch_im2col( 3 ),
	    scratch_im2col( 4 ), scratch_im2col( 5 ), input_im2col_wide( 3 ),
	    input_im2col_wide( 4 ), input_im2col_wide( 5 ) };
	static_assert( tensor_maps.size() * map_bytes <= scratch_offset );
}
