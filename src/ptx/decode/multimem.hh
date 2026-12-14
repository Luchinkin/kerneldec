#pragma once

#include "context.hh"

#include <kerneldec/ptx/instructions/multimem.hh>

#include <optional>
#include <string_view>

namespace kerneldec::ptx::decode
{
	// The span from the current modifier through the last one; empty without modifiers.
	[[nodiscard]] source_span remaining_modifiers( const mnemonic& modifiers );
	bool require_modifier( mnemonic& modifiers, std::string_view name, std::string_view what );
	[[nodiscard]] multimem_reduction optional_reduction( mnemonic& modifiers );
	[[nodiscard]] multimem_accumulator optional_accumulator( mnemonic& modifiers );
	[[nodiscard]] std::optional<multimem_element> optional_element( mnemonic& modifiers );
}
