// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107f).
#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	// trace.mark (PTX ISA 9.7.21.6) is unconditional without a b1 condition.
	struct trace_mark
	{
		std::uint32_t event{};
		std::optional<expression_id> condition;
		bool negated{};
		std::optional<expression_id> payload;
		width payload_type{};
	};
}
