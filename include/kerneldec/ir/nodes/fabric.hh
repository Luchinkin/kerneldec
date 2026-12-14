#pragma once

#include <kerneldec/ir/nodes/multimem.hh>
#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace kerneldec::ir
{
	enum class fabric_operation : std::uint8_t
	{
		get,
		put,
		reduce,
		pull_reduce,
		atom,
	};

	struct fabric_qualifiers
	{
		fabric_operation operation{};
		bool multimem{};
		bool counted{};
		bool tile{};
		multimem_reduction reduction{};
		multimem_element element{};
		bool accumulate_f32{};
	};

	// The CFT handle [endpoint, offset{, counter}]: a logical endpoint, the resource offset,
	// and the counted-completion counter offset.
	struct fabric_handle
	{
		expression_id endpoint;
		expression_id offset;
		std::optional<expression_id> counter;
	};

	// The tensor operand of a fabric tensor operation: the tensor-map address, the
	// attribute override (`sizes` are `.b8` or `.b16` values; `lower_strides` and
	// `upper_stride` only with .override::global_dim_stride) and the .s32 coordinates.
	struct fabric_tensor_operand
	{
		expression_id map;
		std::vector<expression_id> sizes;
		std::vector<expression_id> lower_strides;
		std::optional<expression_id> upper_stride;
		std::vector<expression_id> coordinates;
	};

	// `shared` is the destination for try_get/try_pullred/try_atom and the source
	// for try_put/try_red. The mbarrier reports completion and failures (PTX ISA 9.7.11.5).
	struct fabric_transfer
	{
		std::string opcode;
		fabric_qualifiers qualifiers;
		std::optional<fabric_tensor_operand> tensor;
		fabric_handle handle;
		expression_id shared;
		std::optional<expression_id> atom_source;
		std::optional<expression_id> size;
		expression_id barrier;
		std::optional<expression_id> byte_mask;
		std::optional<expression_id> policy;
		std::optional<std::uint32_t> member_mask;
	};

	enum class fabric_submission : std::uint8_t
	{
		all,
		fetching,
		commit_group,
	};

	// fabric.submit{.op_restrict::fetching | .commit_group}
	struct fabric_submit
	{
		fabric_submission submission{};
	};

	// fabric.wait.sync_restrict::read pending, or the deprecated no-op
	// fabric.wait.sync_restrict::reads.
	struct fabric_wait
	{
		bool reads{};
		std::uint32_t pending{};
	};
}
