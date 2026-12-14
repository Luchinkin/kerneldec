#pragma once

#include <kerneldec/ir/module.hh>
#include <kerneldec/support/diagnostic.hh>

#include <expected>
#include <string>

namespace kerneldec::cuda
{
	struct emit_options
	{
		// Fold single-use expressions into their use, recover structured control
		// flow, declare variables at their first use, and name registers after their
		// PTX names; otherwise print one statement per IR statement under labels.
		bool readable{};
	};

	[[nodiscard]] std::expected<std::string, diagnostic> emit_cuda(
	    const ir::module& module, emit_options options = {} );
}
