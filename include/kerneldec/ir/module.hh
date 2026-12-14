#pragma once

#include <kerneldec/ir/nodes/approximation.hh>
#include <kerneldec/ir/nodes/async_copy.hh>
#include <kerneldec/ir/nodes/atomic.hh>
#include <kerneldec/ir/nodes/bits.hh>
#include <kerneldec/ir/nodes/bulk.hh>
#include <kerneldec/ir/nodes/cache.hh>
#include <kerneldec/ir/nodes/call.hh>
#include <kerneldec/ir/nodes/cluster.hh>
#include <kerneldec/ir/nodes/compare.hh>
#include <kerneldec/ir/nodes/control.hh>
#include <kerneldec/ir/nodes/fabric.hh>
#include <kerneldec/ir/nodes/float_arithmetic.hh>
#include <kerneldec/ir/nodes/float_convert.hh>
#include <kerneldec/ir/nodes/funnel.hh>
#include <kerneldec/ir/nodes/half.hh>
#include <kerneldec/ir/nodes/integer_extras.hh>
#include <kerneldec/ir/nodes/l2_hint.hh>
#include <kerneldec/ir/nodes/launch_control.hh>
#include <kerneldec/ir/nodes/legacy.hh>
#include <kerneldec/ir/nodes/mbarrier.hh>
#include <kerneldec/ir/nodes/memory.hh>
#include <kerneldec/ir/nodes/mixed.hh>
#include <kerneldec/ir/nodes/move.hh>
#include <kerneldec/ir/nodes/multimem.hh>
#include <kerneldec/ir/nodes/packed_integer.hh>
#include <kerneldec/ir/nodes/sparse.hh>
#include <kerneldec/ir/nodes/stack.hh>
#include <kerneldec/ir/nodes/surface.hh>
#include <kerneldec/ir/nodes/symbols.hh>
#include <kerneldec/ir/nodes/tcgen05.hh>
#include <kerneldec/ir/nodes/tensor.hh>
#include <kerneldec/ir/nodes/texture.hh>
#include <kerneldec/ir/nodes/trace.hh>
#include <kerneldec/ir/nodes/video.hh>
#include <kerneldec/ir/nodes/warp.hh>
#include <kerneldec/ir/nodes/wgmma.hh>
#include <kerneldec/ir/vocabulary.hh>
#include <kerneldec/support/source.hh>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ir
{
	struct variable_read
	{
		variable_id variable;
	};

	struct parameter_read
	{
		parameter_id parameter;
	};

	// The expression's width read from byte `offset` of an aggregate kernel parameter.
	struct parameter_load
	{
		parameter_id parameter;
		std::uint32_t offset{};
	};

	// The 64-bit `.param`-space address of a grid-constant kernel parameter.
	struct parameter_address
	{
		parameter_id parameter;
	};

	struct constant
	{
		std::uint64_t value{};
	};

	struct builtin_read
	{
		builtin kind{};
		dimension component{};
		std::uint8_t index{};
	};

	struct zero_extend
	{
		expression_id value;
	};

	struct sign_extend
	{
		expression_id value;
	};

	struct truncate
	{
		expression_id value;
	};

	struct add
	{
		expression_id left;
		expression_id right;
	};

	struct subtract
	{
		expression_id left;
		expression_id right;
	};

	struct multiply
	{
		expression_id left;
		expression_id right;
	};

	struct multiply_high
	{
		expression_id left;
		expression_id right;
	};

	struct bitwise_and
	{
		expression_id left;
		expression_id right;
	};

	struct bitwise_or
	{
		expression_id left;
		expression_id right;
	};

	struct bitwise_xor
	{
		expression_id left;
		expression_id right;
	};

	struct bitwise_not
	{
		expression_id value;
	};

	struct shift_left
	{
		expression_id value;
		expression_id amount;
	};

	struct shift_right_logical
	{
		expression_id value;
		expression_id amount;
	};

	struct shift_right_arithmetic
	{
		expression_id value;
		expression_id amount;
	};

	struct compare
	{
		comparison relation{};
		expression_id left;
		expression_id right;
	};

	struct select
	{
		expression_id condition;
		expression_id when_true;
		expression_id when_false;
	};

	using expression_operation = std::variant<variable_read, parameter_read, constant,
	    mbarrier_test_wait, mbarrier_pending_count, builtin_read, zero_extend, sign_extend,
	    truncate, add, subtract, multiply, function_address, funnel_shift, multiply_high,
	    bitwise_and, bitwise_or, bitwise_xor, bitwise_not, shift_left, shift_right_logical,
	    shift_right_arithmetic, compare, select, load, generic_to_space, space_to_generic,
	    population_count, count_leading_zeros, bit_reverse, bit_field_extract, bit_field_insert,
	    byte_permute, find_nth_set, sign_zero_extend, bit_mask, divide, remainder,
	    saturate_signed, dot_product, float_convert, float_round_integral, integer_to_float,
	    float_to_integer, float_flush_subnormal, float_canonicalize_nan, float_clamp_unit,
	    float_compare, vector_element, float_binary, float_fused_multiply_add, float_unary,
	    float_approximate, float_approximate_divide, float_saturate, half_arithmetic,
	    half_fused_multiply_add, half_unary, half_extremum, half_compare, float_relu,
	    float_saturate_finite, narrow_pack, narrow_unpack, tf32_convert, video_scalar,
	    video_multiply_add, video_simd, float_extremum, cluster_map, cluster_rank,
	    cluster_address_conversion, cluster_space_test, cluster_ordered_load, resource_query,
	    opaque_type_test, float_negate, float_absolute, symbol_address, space_test,
	    packed_integer, float_pair_binary, float_pair_fused_multiply_add,
	    carryless_multiply_add, parameter_load, parameter_address, stack_allocate,
	    tensormap_query, wide_pack, wide_half>;

	struct expression
	{
		width type{};
		expression_operation operation;
	};

	struct predicate_guard
	{
		variable_id predicate;
		bool negated{};
	};

	struct assign
	{
		variable_id destination;
		expression_id value;
	};

	struct branch
	{
		label_id target;
	};

	struct label
	{
		label_id id;
	};

	struct return_statement
	{
	};

	using statement_operation = std::variant<assign, store, branch, label, return_statement,
	    async_copy, async_copy_commit, async_copy_wait, async_copy_arrive, mbarrier_init,
	    mbarrier_invalidate, mbarrier_arrive, indirect_call, indexed_branch, prefetch,
	    mbarrier_transaction, bulk_copy, bulk_reduce, bulk_prefetch, bulk_commit, bulk_wait,
	    proxy_fence, tensor_copy, tensor_reduce, tensor_prefetch, apply_priority, create_policy,
	    atomic_update, atomic_compare_exchange, assign_with_carry, barrier, warp_barrier,
	    memory_fence, trap, sleep, warp_shuffle, warp_vote, active_mask, warp_reduce,
	    barrier_arrive, barrier_reduce, warp_elect, grid_dependency, warp_match, assign_pair,
	    vector_load, vector_store, assign_elements, tensor_instruction, cluster_barrier,
	    cluster_fence, cluster_load, cluster_store, cluster_atomic, cluster_async_store,
	    cluster_async_reduce, texture_fetch, surface_load, surface_store, call, special_fence,
	    surface_reduce, bulk_store, tensormap_fence, tensormap_copy, tensormap_replace,
	    warpgroup_statement, tcgen05_instruction, multimem_access, multimem_bulk,
	    fabric_transfer, fabric_submit, fabric_wait, hardware_approximation, stack_save,
	    stack_restore, legacy_shuffle, legacy_vote, stack_allocate_aligned,
	    atomic_vector_update, discard_cache, bulk_apply_priority, tensor_apply_priority,
	    trace_mark, sparse_compress, sparse_decompress, launch_cancel_request,
	    launch_cancel_query, convert_instruction, performance_event, register_limit,
	    mbarrier_layout_check, mixed_arithmetic>;

	struct statement
	{
		std::optional<predicate_guard> guard;
		statement_operation operation;
	};

	// Naturally aligned 1-, 2-, 4- and 8-byte scalars are read whole as `type`.
	// Aggregates use parameter_load; address-taken kernel parameters are grid constants.
	struct parameter
	{
		width type{};
		std::uint32_t size_bytes{};
		std::uint32_t alignment{};
		bool grid_constant{};
		// Only explicit kernel `.f32`/`.f64` scalars may render as float/double.
		bool floating{};
		// Absent without `.ptr`; generic if `.ptr` omits the space.
		// `.ptr .align` constrains the pointee, not the parameter.
		std::optional<address_space> pointer_space{};
		std::uint32_t pointer_alignment{};

		[[nodiscard]] bool aggregate() const noexcept
		{
			return alignment != size_bytes || size_bytes * 8 != bit_count( type );
		}

		bool operator==( const parameter& ) const = default;
	};

	// Native callable layout before splitting values into call chunks. Here b8 always
	// denotes a byte array, including a one-byte array.
	struct external_signature
	{
		std::vector<parameter> parameters;
		std::optional<parameter> result;
	};

	// Kernel or device function. External declarations have a signature but no body.
	struct kernel
	{
		std::string name;
		source_span name_span;
		bool external{};
		// A .visible device definition with a representable native calling convention.
		bool exported{};
		std::vector<parameter> parameters;
		std::vector<width> variables;
		std::vector<memory_variable> memory_variables;
		std::vector<variable_id> results;
		// Launch limits from `.maxntid`/`.reqntid` (thread count), `.minnctapersm`, and
		// `.maxnreg`.
		std::optional<std::uint32_t> max_threads;
		std::optional<std::uint32_t> min_blocks;
		std::optional<std::uint32_t> max_registers;
		// `.explicitcluster`, with the `.reqnctapercluster` shape when declared, and the
		// `.maxclusterrank` limit.
		bool explicit_cluster{};
		std::optional<std::array<std::uint32_t, 3>> cluster_shape;
		std::optional<std::uint32_t> max_cluster_rank;
		// Present for `.blocksareclusters`: exact threads per CTA, paired with
		// `cluster_shape` (CTAs per cluster). The launch grid counts clusters.
		std::optional<std::array<std::uint32_t, 3>> cluster_block_threads;
		std::vector<expression> expressions;
		std::vector<statement> statements;
		// Only the declared-register prefix of `variables` has PTX names.
		std::vector<std::string> variable_names;
		bool mma_throughput{};
		bool enable_smem_spilling{};
		// Array ABI for external declarations and representable local functions.
		// Ordinary direct local calls still use the chunk parameters and results.
		std::optional<external_signature> external_abi;
	};

	struct module
	{
		std::vector<memory_variable> memory_variables;
		std::vector<kernel> functions;
		std::vector<kernel> kernels;
	};
}
