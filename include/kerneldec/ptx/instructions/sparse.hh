// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107a).
#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <vector>

namespace kerneldec::ptx
{
	// One brace-enclosed list of .b32 registers.
	struct register_list
	{
		std::vector<register_operand> registers;
		source_span span;
	};

	// `spcompress.elemsize.idxsize.sp::2:4.num mdata, cdata, data, spdesc;`
	// (PTX ISA 9.7.10.31); `repeat` is the .num count.
	struct sparse_compress
	{
		std::uint8_t element_bits{};
		std::uint8_t index_bits{};
		std::uint8_t repeat{};
		register_list metadata;
		register_list compressed;
		register_list data;
		register_operand descriptor;
	};

	// `spdecompress.elemsize.idxsize.sp::src:target.num data, mdata, cdata;`
	// (PTX ISA 9.7.10.32).
	struct sparse_decompress
	{
		std::uint8_t element_bits{};
		std::uint8_t index_bits{};
		std::uint8_t source_count{};
		std::uint8_t target_count{};
		std::uint8_t repeat{};
		register_list data;
		register_list metadata;
		register_list compressed;
	};

	// The ISA vector sizes and spdecompress validity conditions, shared by the decoder and
	// the rule table.
	[[nodiscard]] constexpr unsigned ceil_div( unsigned value, unsigned divisor ) noexcept
	{
		return ( value + divisor - 1 ) / divisor;
	}

	[[nodiscard]] constexpr bool valid_decompression( unsigned element_bits,
	    unsigned index_bits, unsigned source, unsigned target, unsigned repeat ) noexcept
	{
		const auto data = ceil_div( target * element_bits * repeat, 32 );
		const auto metadata = ceil_div( source * index_bits * repeat, 32 );
		const auto compressed = ceil_div( source * element_bits * repeat, 32 );
		return source * element_bits <= 32 && ( index_bits != 2 || target <= 4 )
		    && target * element_bits * repeat >= 32
		    && target * element_bits * repeat <= 4096
		    && data + metadata + compressed <= 253;
	}
}
