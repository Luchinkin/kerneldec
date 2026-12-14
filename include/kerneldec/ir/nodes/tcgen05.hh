// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100a, sm_101a/sm_110a, sm_103a, sm_107a or their sm_100f/sm_103f/sm_107f/sm_110f families).
#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <string>
#include <vector>

namespace kerneldec::ir
{
	enum class tcgen05_operation : std::uint8_t
	{
		alloc,
		dealloc,
		relinquish_alloc_permit,
		load,
		store,
		wait_load,
		wait_store,
		copy,
		shift,
		fence_before,
		fence_after,
		commit,
		mma,
	};

	enum class tcgen05_shape : std::uint8_t
	{
		none,
		s16x64b,
		s16x128b,
		s16x256b,
		s32x32b,
		s16x32bx2,
		s128x256b,
		s4x256b,
		s128x128b,
		s64x128b,
		s32x128b,
	};

	enum class tcgen05_multicast : std::uint8_t
	{
		none,
		warpx2_02_13,
		warpx2_01_23,
		warpx4,
	};

	enum class tcgen05_source_format : std::uint8_t
	{
		none,
		b6x16_p32,
		b4x16_p64,
	};

	enum class tcgen05_space : std::uint8_t
	{
		generic,
		shared_cta,
		shared_cluster,
	};

	enum class tcgen05_kind : std::uint8_t
	{
		none,
		f16,
		tf32,
		f8f6f4,
		i8,
		mxf8f6f4,
		mxf4,
		mxf4nvf4,
		ti16,
	};

	enum class tcgen05_reduction : std::uint8_t
	{
		none,
		min,
		max,
	};

	enum class tcgen05_element : std::uint8_t
	{
		none,
		u32,
		s32,
		f32,
	};

	enum class tcgen05_scale : std::uint8_t
	{
		none,
		vector_1x,
		vector_2x,
		vector_4x,
		block16,
		block32,
	};

	enum class tcgen05_collector : std::uint8_t
	{
		none,
		fill,
		use,
		last_use,
		discard,
	};

	// Wrapper selection needs only a subset of the qualifiers preserved in `opcode`.
	struct tcgen05_qualifiers
	{
		tcgen05_operation operation{};
		std::uint8_t cta_group{};
		bool exclusive{};
		tcgen05_space space{};
		tcgen05_shape shape{};
		bool packed{};
		tcgen05_multicast multicast{};
		tcgen05_source_format source_format{};
		bool sparse{};
		bool weight_stationary{};
		tcgen05_kind kind{};
		tcgen05_scale scale{};
		bool ashift{};
		tcgen05_collector collector_a{};
		tcgen05_collector collector_b{};
		std::uint8_t collector_buffer{};
		bool decompress{};
		// tcgen05.ld `.red` and `.spcompress` with their `.redOp`/`.rowop`, `.abs`, `.NaN`, and
		// element type.
		bool reduce{};
		bool sparse_compress{};
		tcgen05_reduction reduction{};
		bool absolute{};
		bool nan{};
		tcgen05_element element{};
	};

	enum class tcgen05_operand_kind : std::uint8_t
	{
		output,
		input,
		immediate,
		// A .pred value (enable-input-d) read as a 1-bit expression.
		predicate,
	};

	struct tcgen05_operand
	{
		tcgen05_operand_kind kind{};
		width type{};
		// The written variable index (output), read expression index (input, predicate), or
		// value (immediate).
		std::uint64_t value{};
	};

	enum class tcgen05_group_kind : std::uint8_t
	{
		vector,
		address,
		scalar,
	};

	struct tcgen05_group
	{
		tcgen05_group_kind kind{};
		std::uint8_t count{};
	};

	// Groups partition consecutive operands in PTX order (ISA 9.7.18).
	struct tcgen05_instruction
	{
		std::string opcode;
		tcgen05_qualifiers qualifiers;
		std::vector<tcgen05_operand> operands;
		std::vector<tcgen05_group> groups;
	};
}
