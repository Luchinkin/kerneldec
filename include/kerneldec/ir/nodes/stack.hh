#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>

namespace kerneldec::ir
{
	// PTX `alloca`: `size` bytes (of the expression's width) of the current function's
	// stack frame, released when it returns, aligned to at least 16 bytes. The value is
	// the allocation's `.local` address.
	struct stack_allocate
	{
		expression_id size;
	};

	// PTX `alloca` with an alignment above the 16 bytes of CUDA `alloca`: `destination`
	// receives the `type`-wide `.local` address of `size` bytes aligned to `alignment`.
	struct stack_allocate_aligned
	{
		variable_id destination;
		expression_id size;
		width type{};
		std::uint32_t alignment{};
	};

	// `stacksave`: `destination` receives the stack pointer, a `type`-wide `.local` address.
	struct stack_save
	{
		variable_id destination;
		width type{};
	};

	// `stackrestore`: sets the stack pointer to `value`, written by an earlier stack_save.
	struct stack_restore
	{
		expression_id value;
		width type{};
	};
}
