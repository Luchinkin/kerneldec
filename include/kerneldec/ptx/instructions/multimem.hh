#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class multimem_operation : std::uint8_t
	{
		load_reduce,
		store,
		reduce,
		store_async,
		reduce_async,
		bulk_copy,
		bulk_reduce,
	};

	enum class multimem_semantics : std::uint8_t
	{
		none,
		weak,
		relaxed,
		acquire,
		release,
	};

	enum class multimem_scope : std::uint8_t
	{
		none,
		cta,
		cluster,
		gpu,
		sys,
	};

	// Exchange and compare-and-swap are exclusive to fabric.try_atom.
	enum class multimem_reduction : std::uint8_t
	{
		none,
		add,
		minimum,
		maximum,
		increment,
		decrement,
		bitwise_and,
		bitwise_or,
		bitwise_xor,
		exchange,
		compare_exchange,
	};

	enum class multimem_accumulator : std::uint8_t
	{
		none,
		f32,
		f16,
	};

	enum class multimem_element : std::uint8_t
	{
		b8,
		b16,
		b32,
		b64,
		b128,
		u8,
		u16,
		u32,
		u64,
		s8,
		s16,
		s32,
		s64,
		f16,
		f16x2,
		bf16,
		bf16x2,
		f32,
		f64,
		e5m2,
		e5m2x2,
		e5m2x4,
		e4m3,
		e4m3x2,
		e4m3x4,
	};

	// The qualifiers in syntax order; the lift catalog holds the valid combinations.
	struct multimem_qualifiers
	{
		multimem_operation operation{};
		multimem_semantics semantics{};
		multimem_scope scope{};
		bool global{};
		bool byte_mask{};
		multimem_reduction reduction{};
		bool no_flush{};
		multimem_accumulator accumulator{};
		// 0 without `.v2`/`.v4`/`.v8`.
		std::uint8_t vector{};
		std::optional<multimem_element> element;

		bool operator==( const multimem_qualifiers& ) const = default;
	};

	// multimem.ld_reduce d, [a]; multimem.{st,red}{.async} [a], b;
	// multimem.cp{.reduce}.async.bulk [destination], [source], size{, byte_mask};
	// Vector forms keep their registers in `values`; scalar forms use `result` (ld_reduce)
	// or `value`.
	struct multimem_instruction
	{
		multimem_qualifiers qualifiers;
		source_span modifier_span;
		address_operand address;
		register_operand result;
		operand value;
		vector_operand values;
		address_operand source;
		operand size;
		std::optional<operand> byte_mask;
	};
}
