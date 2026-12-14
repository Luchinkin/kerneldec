#pragma once

#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class atomic_operation : std::uint8_t
	{
		bitwise_and,
		bitwise_or,
		bitwise_xor,
		exchange,
		compare_exchange,
		add,
		increment,
		decrement,
		minimum,
		maximum,
	};

	enum class atomic_form : std::uint8_t
	{
		returning,
		discarding,
		reduction,
	};

	enum class atomic_semantics : std::uint8_t
	{
		unspecified,
		relaxed,
		acquire,
		release,
		acquire_release,
	};

	enum class atomic_scope : std::uint8_t
	{
		unspecified,
		cta,
		cluster,
		gpu,
		system,
	};

	// atom/red on .global, .shared{::cta} or generic addresses. Vector forms (count 2, 4 or 8)
	// keep their braced operands in `destinations` (sinks allowed) and `values`;
	// `.L2::cache_hint` takes the trailing `cache_policy` operand.
	struct atomic
	{
		atomic_operation operation{};
		atomic_form form{};
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		atomic_semantics semantics{};
		atomic_scope scope{};
		source_span semantics_span;
		source_span scope_span;
		bool no_flush{};
		std::uint8_t count{ 1 };
		bool cache_hint{};
		scalar_type type;
		std::optional<register_operand> destination;
		vector_operand destinations;
		address_operand address;
		operand value;
		vector_operand values;
		std::optional<operand> replacement;
		std::optional<operand> cache_policy;
	};
}
