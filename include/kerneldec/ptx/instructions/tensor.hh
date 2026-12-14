#pragma once

#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <array>
#include <cstdint>
#include <vector>

namespace kerneldec::ptx
{
	enum class matrix_operation : std::uint8_t
	{
		mma,
		load,
		store,
		transpose,
		wmma_load,
		wmma_store,
		wmma_mma,
	};

	enum class matrix_sparsity : std::uint8_t
	{
		dense,
		sparse,
		ordered_metadata,
	};

	// The matrix a wmma.load or wmma.store accesses.
	enum class matrix_role : std::uint8_t
	{
		none,
		a,
		b,
		c,
		d,
	};

	enum class matrix_layout : std::uint8_t
	{
		none,
		row,
		column,
	};

	// Element and container types of tensor-core qualifiers (PTX ISA 9.7.16.2).
	enum class matrix_type : std::uint8_t
	{
		f16,
		bf16,
		tf32,
		f32,
		f64,
		e4m3,
		e5m2,
		e3m2,
		e2m3,
		e2m1,
		s8,
		u8,
		s4,
		u4,
		b1,
		s32,
		b16,
		b8,
		b8x16,
		b6x16_p32,
		b4x16_p64,
		ue8m0,
		ue4m3,
	};

	enum class matrix_bit_operation : std::uint8_t
	{
		none,
		exclusive_or,
		conjunction,
	};

	enum class matrix_kind : std::uint8_t
	{
		none,
		f8f6f4,
		mxf4,
		mxf4nvf4,
		mxf8f6f4,
	};

	enum class matrix_rounding : std::uint8_t
	{
		none,
		nearest_even,
		toward_zero,
		toward_negative,
		toward_positive,
	};

	// Decode qualifiers in any order; lift validates combinations against canonical
	// PTX spellings (ISA 9.7.16). `transpose` denotes movmatrix.
	struct matrix_qualifiers
	{
		matrix_operation operation{};
		matrix_sparsity sparsity{};
		matrix_role role{};
		matrix_bit_operation bit_operation{};
		std::uint16_t m{};
		std::uint16_t n{};
		std::uint16_t k{};
		matrix_layout a_layout{};
		matrix_layout b_layout{};
		std::uint8_t matrices{};
		bool transpose{};
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		matrix_kind kind{};
		bool block_scale{};
		std::uint8_t scale_vector{};
		bool satfinite{};
		matrix_rounding rounding{};
		std::array<matrix_type, 5> types{};
		std::uint8_t type_count{};

		bool operator==( const matrix_qualifiers& ) const = default;
	};

	// A brace-enclosed register list, or a single register for movmatrix.
	struct matrix_fragment
	{
		std::uint8_t first{};
		std::uint8_t count{};
		source_span span;
	};

	struct matrix_instruction
	{
		matrix_qualifiers qualifiers;
		source_span modifier_span;
		// Fragments in operand order index runs of `registers`.
		std::vector<register_operand> registers;
		std::array<matrix_fragment, 4> fragments{};
		std::uint8_t fragment_count{};
		// ldmatrix, stmatrix, wmma.load and wmma.store only.
		address_operand address;
		// wmma.load/store: the stride; mma.sp: metadata and sparsity selector; block
		// scaling: scale-a-data, byte-id-a, thread-id-a, scale-b-data, byte-id-b, thread-id-b.
		std::vector<operand> scalars;
	};
}
