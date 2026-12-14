#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>
#include <vector>

namespace kerneldec::ptx
{
	enum class call_signature_kind : std::uint8_t
	{
		prototype,
		targets,
	};

	// The `.callprototype` or `.calltargets` declaration of an indirect call; `index`
	// indexes the entry's prototypes or call target lists.
	struct call_signature
	{
		call_signature_kind kind{};
		std::uint32_t index{};
		source_span span;
	};

	// A named vector is one operand; its value is the first of `lanes` registers.
	struct call_operand : operand
	{
		std::uint8_t lanes{ 1 };
	};

	// `callee` is a module function (direct call) or a 64-bit address register (indirect
	// call through `signature`); results and arguments are registers, immediates
	// (arguments only), or `.param` variables.
	struct call
	{
		bool uniform{};
		std::vector<call_operand> results;
		operand callee;
		std::optional<call_signature> signature;
		std::vector<call_operand> arguments;
	};
}
