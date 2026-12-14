#pragma once

#include <kerneldec/ir/vocabulary.hh>
#include <kerneldec/support/source.hh>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace kerneldec::ir
{
	// A pointer-sized initializer element at byte `offset`: the generic address of memory
	// variable `target` (the module's memory variables followed by the enclosing
	// function's, for a body-scope variable) plus `addend`, or the address of module
	// function (`function`) or kernel (`kernel`) `target`. Its initializer bytes are zero.
	struct initializer_address
	{
		std::uint32_t offset{};
		std::uint32_t target{};
		std::uint64_t addend{};
		bool function{};
		bool kernel{};
	};

	// A state-space variable; `external` marks one defined by another module (or, in
	// `.shared`, a dynamically sized array); `size_bytes` is 0 for unsized arrays.
	struct memory_variable
	{
		std::string name;
		address_space space{};
		std::uint32_t size_bytes{};
		std::uint32_t alignment{};
		bool external{};
		std::vector<std::uint8_t> initializer;
		std::vector<initializer_address> addresses;
		source_span name_span;
		std::optional<std::array<std::uint64_t, 2>> unified{};
		bool managed{};
		bool internal_linkage{};
	};

	// The 64-bit address of a memory variable in its own state space. Variables index
	// the module's memory variables followed by the enclosing function's.
	struct symbol_address
	{
		std::uint32_t variable{};
	};
}
