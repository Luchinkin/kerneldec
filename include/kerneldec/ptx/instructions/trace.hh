// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107f).
#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <optional>

namespace kerneldec::ptx
{
	// `trace.mark{.cond}{.payload_size} event-id{, {!}predicate}{, payload};`
	// (PTX ISA 9.7.21.6), without an event label.
	struct trace_mark
	{
		operand event;
		bool conditional{};
		register_operand predicate;
		bool negated{};
		std::optional<scalar_type> payload_type;
		operand payload;
	};
}
