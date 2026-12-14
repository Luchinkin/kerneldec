#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace kerneldec::ir
{
	enum class multimem_operation : std::uint8_t
	{
		load_reduce,
		store,
		reduce,
		store_async,
		reduce_async,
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

	// `opcode` includes all qualifiers. Only ld_reduce writes `results`; other
	// operations read `values`. Byte lanes use `.b8` registers.
	struct multimem_access
	{
		std::string opcode;
		multimem_operation operation{};
		multimem_semantics semantics{};
		multimem_scope scope{};
		bool global{};
		multimem_reduction reduction{};
		multimem_element element{};
		bool vector{};
		expression_id address;
		std::vector<variable_id> results;
		std::vector<expression_id> values;
	};

	// multimem.cp.async.bulk / multimem.cp.reduce.async.bulk (PTX ISA 9.7.10.28.4.4-5):
	// copies or reduces `size` bytes of shared `source` into every memory location of the
	// global multimem range at `destination`, joining the thread's bulk async-group.
	struct multimem_bulk
	{
		std::string opcode;
		expression_id destination;
		expression_id source;
		expression_id size;
		std::optional<expression_id> byte_mask;
	};
}
