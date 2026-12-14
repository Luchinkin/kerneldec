#pragma once

#include <kerneldec/ptx/instructions/multimem.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class fabric_operation : std::uint8_t
	{
		get,
		put,
		reduce,
		pull_reduce,
		atom,
		submit,
		wait,
	};

	enum class fabric_submission : std::uint8_t
	{
		all,
		fetching,
		commit_group,
	};

	// `.override::global_dim` or `.override::global_dim_stride`.
	enum class fabric_attribute : std::uint8_t
	{
		none,
		dimension,
		dimension_stride,
	};

	// The qualifiers in syntax order; the lift catalog holds the valid combinations.
	struct fabric_qualifiers
	{
		fabric_operation operation{};
		fabric_submission submission{};
		// fabric.wait: `.sync_restrict::reads` (true) or `.sync_restrict::read N`.
		bool wait_reads{};
		bool tensor{};
		bool multimem{};
		std::uint8_t dimensions{};
		bool tile{};
		// `.mbarrier::complete_tx::bytes` (true) or `::16B`.
		bool complete_bytes{};
		bool counted{};
		bool hinted{};
		bool byte_mask{};
		bool address_override{};
		fabric_attribute attribute{};
		multimem_reduction reduction{};
		multimem_accumulator accumulator{};
		std::optional<multimem_element> element;
		bool sync{};

		bool operator==( const fabric_qualifiers& ) const = default;
	};

	// `[endpoint, offset{, counter}]`, a CFT handle with its optional counter offset.
	struct fabric_handle
	{
		register_operand endpoint;
		register_operand offset;
		std::optional<register_operand> counter;
	};

	// `[tensor_map, endpoint, offset{, counter}{, attribute override}, {coordinates}]`; the
	// attribute override is `{sizes}` or `{sizes}, {lower strides}, upper stride`.
	struct fabric_tensor
	{
		register_operand map;
		fabric_handle handle;
		vector_operand sizes;
		vector_operand lower_strides;
		std::optional<register_operand> upper_stride;
		vector_operand coordinates;
	};

	// fabric.try_get/try_put/try_red/try_pullred/try_atom{.async.tensor}, fabric.submit and
	// fabric.wait. `shared` is the shared-memory destination of try_get/try_pullred/try_atom
	// or the source of try_put/try_red; `atom_source` the try_atom source; `count` the
	// fabric.wait count or the try_pullred member mask.
	struct fabric_instruction
	{
		fabric_qualifiers qualifiers;
		source_span modifier_span;
		address_operand shared;
		address_operand atom_source;
		fabric_handle handle;
		fabric_tensor tensor;
		operand size;
		address_operand barrier;
		std::optional<operand> byte_mask;
		std::optional<operand> policy;
		operand count;
	};
}
