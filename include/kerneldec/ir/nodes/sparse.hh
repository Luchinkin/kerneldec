// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107a).
#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <vector>

namespace kerneldec::ir
{
	// spcompress (PTX ISA 9.7.10.31): 2:4 compression of the .b32 words `data` into
	// `compressed` with index `metadata`, selected as `descriptor` specifies.
	struct sparse_compress
	{
		std::uint8_t element_bits{};
		std::uint8_t index_bits{};
		std::uint8_t repeat{};
		std::vector<variable_id> metadata;
		std::vector<variable_id> compressed;
		std::vector<expression_id> data;
		expression_id descriptor;
	};

	// spdecompress (PTX ISA 9.7.10.32): scatters `compressed` into the zeroed .b32 words
	// `data` at the indices in `metadata`.
	struct sparse_decompress
	{
		std::uint8_t element_bits{};
		std::uint8_t index_bits{};
		std::uint8_t source_count{};
		std::uint8_t target_count{};
		std::uint8_t repeat{};
		std::vector<variable_id> data;
		std::vector<expression_id> metadata;
		std::vector<expression_id> compressed;
	};
}
