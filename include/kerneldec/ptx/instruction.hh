#pragma once

#include <kerneldec/ptx/instructions/approximation.hh>
#include <kerneldec/ptx/instructions/async_copy.hh>
#include <kerneldec/ptx/instructions/atomic.hh>
#include <kerneldec/ptx/instructions/bits.hh>
#include <kerneldec/ptx/instructions/bulk.hh>
#include <kerneldec/ptx/instructions/cache.hh>
#include <kerneldec/ptx/instructions/call.hh>
#include <kerneldec/ptx/instructions/cluster.hh>
#include <kerneldec/ptx/instructions/compare.hh>
#include <kerneldec/ptx/instructions/control.hh>
#include <kerneldec/ptx/instructions/fabric.hh>
#include <kerneldec/ptx/instructions/float_arithmetic.hh>
#include <kerneldec/ptx/instructions/float_convert.hh>
#include <kerneldec/ptx/instructions/funnel.hh>
#include <kerneldec/ptx/instructions/half.hh>
#include <kerneldec/ptx/instructions/integer_extras.hh>
#include <kerneldec/ptx/instructions/l2_hint.hh>
#include <kerneldec/ptx/instructions/launch_control.hh>
#include <kerneldec/ptx/instructions/legacy.hh>
#include <kerneldec/ptx/instructions/logic.hh>
#include <kerneldec/ptx/instructions/mbarrier.hh>
#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/instructions/mixed.hh>
#include <kerneldec/ptx/instructions/move.hh>
#include <kerneldec/ptx/instructions/multimem.hh>
#include <kerneldec/ptx/instructions/pack.hh>
#include <kerneldec/ptx/instructions/packed_integer.hh>
#include <kerneldec/ptx/instructions/sparse.hh>
#include <kerneldec/ptx/instructions/special_registers.hh>
#include <kerneldec/ptx/instructions/stack.hh>
#include <kerneldec/ptx/instructions/surface.hh>
#include <kerneldec/ptx/instructions/tcgen05.hh>
#include <kerneldec/ptx/instructions/tensor.hh>
#include <kerneldec/ptx/instructions/texture.hh>
#include <kerneldec/ptx/instructions/trace.hh>
#include <kerneldec/ptx/instructions/video.hh>
#include <kerneldec/ptx/instructions/warp.hh>
#include <kerneldec/ptx/instructions/wgmma.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>
#include <variant>

namespace kerneldec::ptx
{
	enum class binary_operation : std::uint8_t
	{
		add,
		subtract,
		multiply_low,
		multiply_high,
		multiply_wide,
		minimum,
		maximum,
	};

	enum class unary_operation : std::uint8_t
	{
		negate,
		absolute,
	};

	enum class logic_operation : std::uint8_t
	{
		bitwise_and,
		bitwise_or,
		bitwise_xor,
		shift_left,
		shift_right,
	};

	enum class multiply_add_mode : std::uint8_t
	{
		low,
		high,
		wide,
	};

	struct predicate_guard
	{
		register_operand predicate;
		bool negated{};
	};

	struct binary
	{
		binary_operation operation{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
	};

	struct unary
	{
		unary_operation operation{};
		scalar_type type;
		register_operand destination;
		operand source;
	};

	struct logic_binary
	{
		logic_operation operation{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
	};

	struct logic_not
	{
		scalar_type type;
		register_operand destination;
		operand source;
	};

	struct multiply_add
	{
		multiply_add_mode mode{};
		scalar_type type;
		register_operand destination;
		operand left;
		operand right;
		operand addend;
	};

	struct convert
	{
		scalar_type destination_type;
		scalar_type source_type;
		register_operand destination;
		operand source;
	};

	struct branch
	{
		bool uniform{};
		label_operand target;
	};

	struct return_instruction
	{
		bool uniform{};
	};

	using instruction_operation = std::variant<load, store, move_value, move_special_register,
	    async_copy, async_copy_commit, async_copy_wait, async_copy_arrive, mbarrier_init,
	    mbarrier_invalidate, mbarrier_arrive, mbarrier_test_wait, mbarrier_pending_count,
	    mbarrier_transaction, bulk_copy, bulk_reduce, bulk_prefetch, bulk_commit, bulk_wait,
	    proxy_fence, tensor_copy, tensor_reduce, tensor_prefetch, prefetch, apply_priority,
	    create_policy, convert_pack, binary, unary, logic_binary, logic_not, multiply_add,
	    compare, select, convert, logic_lookup, funnel_shift, convert_address, branch,
	    return_instruction, atomic, bit_unary, bit_field_extract, bit_field_insert, permute,
	    find_nth_set, sign_zero_extend, bit_mask, integer_divide, saturating_arithmetic,
	    multiply24, absolute_difference_add, carry_arithmetic, dot_product, float_convert,
	    narrow_convert, barrier_sync, warp_sync, memory_fence, exit_thread, trap,
	    barrier_arrive, barrier_reduce, elect_sync, grid_dependency_control, breakpoint,
	    nanosleep, shuffle, vote, active_mask, reduce_sync, match_sync, compare_set,
	    half_binary, half_fused_multiply_add, half_unary, video_scalar, video_multiply_add,
	    video_simd, sign_select, vector_load, vector_store, move_pack, move_unpack,
	    float_binary, float_unary, float_multiply_add, float_test, call, space_test,
	    matrix_instruction, cluster_barrier, cluster_fence, map_address, cluster_rank_query,
	    cluster_address_conversion, cluster_space_test, cluster_load, cluster_store,
	    cluster_atomic, async_store, async_reduce, texture_fetch, texture_query,
	    opaque_type_test, surface_load, surface_store, surface_query, indexed_branch,
	    surface_reduce, bulk_store, tensormap_fence, tensormap_copy, tensormap_replace,
	    tensormap_query, packed_integer, carryless_multiply_add, stack_allocation,
	    special_fence, warpgroup_instruction, tcgen05_instruction, multimem_instruction,
	    fabric_instruction, hardware_approximation, stack_pointer, legacy_multiply_add,
	    legacy_shuffle, legacy_vote, discard_cache, bulk_apply_priority, tensor_apply_priority,
	    trace_mark, sparse_compress, sparse_decompress, launch_cancel_request,
	    launch_cancel_query, performance_event, register_limit, mbarrier_layout_check,
	    mixed_arithmetic>;

	struct instruction
	{
		source_span span;
		source_span opcode_span;
		std::optional<predicate_guard> guard;
		instruction_operation operation;
	};
}
