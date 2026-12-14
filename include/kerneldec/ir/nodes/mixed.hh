// Paired and alternate formats recreated from PTX ISA 9.5; not executed on hardware
// (requires sm_107f or sm_100a/sm_103a, respectively).
#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <string_view>

namespace kerneldec::ir
{
	// PTX ISA 9.7.5–6. The opcode refers to the static catalog, not the input module.
	struct mixed_arithmetic
	{
		std::string_view opcode;
		variable_id destination;
		std::array<expression_id, 3> sources;
		std::uint8_t source_count{};
	};
}
