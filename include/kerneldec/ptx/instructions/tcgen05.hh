// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100a, sm_101a/sm_110a, sm_103a, sm_107a or their sm_100f/sm_103f/sm_107f/sm_110f families).
#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <vector>

namespace kerneldec::ptx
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

	// Data-movement shapes of tcgen05.ld/st (9.7.18.8) and tcgen05.cp (9.7.18.9.2).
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

	// The decompression source format of tcgen05.cp (destination `.b8x16`).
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

	// The `.redOp`/`.rowop` of tcgen05.ld.red and tcgen05.ld.spcompress.
	enum class tcgen05_reduction : std::uint8_t
	{
		none,
		min,
		max,
	};

	// The element `.type` of tcgen05.ld.red and tcgen05.ld.spcompress.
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

	enum class tcgen05_cta_mask : std::uint8_t
	{
		none,
		// `.multicast::cluster`: a 16-bit ctaMask.
		cluster,
		// `.multicast::cluster::16b`
		cluster_16b,
		// `.multicast::cluster::32b`: a 32-bit ctaMask.
		cluster_32b,
	};

	// Like ptxas, accept any qualifier order. Lift validates the combination.
	struct tcgen05_qualifiers
	{
		tcgen05_operation operation{};
		// 0 without `.cta_group::N`.
		std::uint8_t cta_group{};
		bool sync{};
		bool aligned{};
		bool exclusive{};
		tcgen05_space space{};
		tcgen05_shape shape{};
		// The `.num` repeat factor (1-128), 0 without one.
		std::uint8_t repeat{};
		// `.pack::16b` (ld) or `.unpack::16b` (st).
		bool packed{};
		bool b32{};
		bool b64{};
		tcgen05_multicast multicast{};
		bool destination_format{};
		tcgen05_source_format source_format{};
		bool down{};
		bool arrive_one{};
		tcgen05_cta_mask cta_mask{};
		bool sparse{};
		bool weight_stationary{};
		tcgen05_kind kind{};
		bool block_scale{};
		tcgen05_scale scale{};
		bool ashift{};
		tcgen05_collector collector_a{};
		tcgen05_collector collector_b{};
		// tcgen05.mma.ws distinguishes `.collector::b0` from `.collector::b`.
		bool collector_b_numbered{};
		std::uint8_t collector_buffer{};
		// `.decompress::lut::b` of tcgen05.mma.
		bool decompress{};
		// `.sync_restrict::shared::read::mma::a` of tcgen05.commit.
		bool sync_restrict{};
		// tcgen05.ld `.red`, `.spcompress` with `.sp::2:4` and `.b2`, and their qualifiers.
		bool reduce{};
		bool sparse_compress{};
		bool sparsity_2_4{};
		bool index_b2{};
		tcgen05_reduction reduction{};
		bool absolute{};
		bool nan{};
		tcgen05_element element{};
	};

	enum class tcgen05_item : std::uint8_t
	{
		address,
		vector,
		scalar,
	};

	struct tcgen05_vector
	{
		std::vector<register_operand> registers;
		source_span span;
	};

	// Each `layout` entry consumes the next operand of its kind in syntax order.
	struct tcgen05_instruction
	{
		tcgen05_qualifiers qualifiers;
		source_span modifier_span;
		std::vector<tcgen05_item> layout;
		std::vector<address_operand> addresses;
		std::vector<tcgen05_vector> vectors;
		std::vector<operand> scalars;
		source_span operands_span;
	};
}
