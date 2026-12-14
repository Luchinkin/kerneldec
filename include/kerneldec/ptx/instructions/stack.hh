#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <optional>

namespace kerneldec::ptx
{
	// `alloca.type ptr, size{, immAlign};` (PTX ISA 9.7.19.3).
	struct stack_allocation
	{
		scalar_type type;
		register_operand destination;
		operand size;
		std::optional<operand> alignment;
	};

	// `stacksave.type d;` / `stackrestore.type a;` (PTX ISA 9.7.19.1-2): `value` receives or
	// supplies the stack pointer.
	struct stack_pointer
	{
		bool restore{};
		scalar_type type;
		register_operand value;
	};
}
