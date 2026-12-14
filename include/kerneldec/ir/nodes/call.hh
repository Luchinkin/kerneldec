#pragma once

#include <kerneldec/ir/nodes/memory.hh>
#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>
#include <vector>

namespace kerneldec::ir
{
	// One caller-side PTX access. `bits` is the width of each of `count` lanes.
	struct call_transfer
	{
		width bits{};
		memory_type type{};
		memory_access access{};
		bool explicit_weak{};
		bool function_qualifier{};
		std::uint32_t offset{};
		std::uint8_t count{ 1 };
	};

	// One ABI slot spans consecutive IR chunks of up to eight bytes each.
	// Transfers partition its bytes in ascending offset order.
	struct call_slot
	{
		std::uint32_t size_bytes{};
		std::uint32_t alignment{};
		bool array{};
		std::vector<call_transfer> transfers;
	};

	struct call_staging
	{
		std::vector<call_slot> arguments;
		// Present for a non-void signature even when the caller ignores the result.
		std::optional<call_slot> result;
		bool uniform{};
	};

	// Direct calls pass arguments by value.
	struct call
	{
		std::uint32_t function{};
		std::vector<expression_id> arguments;
		std::vector<variable_id> results;
		std::optional<call_staging> staging{};
	};

	// 64-bit generic address. For GPU launches, `function` indexes kernels instead (ISA 6.4.4).
	struct function_address
	{
		std::uint32_t function{};
		bool kernel{};
	};

	// The 64-bit target must match the prototype's parameter and result widths.
	struct indirect_call
	{
		expression_id target;
		std::vector<width> parameters;
		std::vector<width> result_types;
		std::vector<expression_id> arguments;
		std::vector<variable_id> results;
		std::optional<call_staging> staging{};
		// Native aggregate signature only; the runtime address remains `target`.
		std::optional<std::uint32_t> abi_function{};
	};
}
