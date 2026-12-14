#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	// CTA barrier: `id` and `count` are 32-bit. An aligned barrier is executed by every
	// thread of the CTA at the same instruction.
	struct barrier
	{
		expression_id id;
		std::optional<expression_id> count;
		bool aligned{};
	};

	// Signals arrival of the executing warp at barrier `id` (completing once `count` threads
	// arrived) without waiting.
	struct barrier_arrive
	{
		expression_id id;
		expression_id count;
		bool aligned{};
	};

	enum class barrier_reduction : std::uint8_t
	{
		population_count,
		all,
		any,
	};

	// Without `spelling`, __syncthreads_* uses aligned barrier 0 over the whole CTA.
	// Explicit PTX preserves the barrier, thread count and predicate negation.
	// The result is a 32-bit count or a predicate.
	struct barrier_reduce_spelling
	{
		bool named{};
		bool cta{};
		bool aligned{};
		bool negated{};
		expression_id id;
		std::optional<expression_id> count;
	};

	struct barrier_reduce
	{
		barrier_reduction operation{};
		variable_id destination;
		expression_id predicate;
		std::optional<barrier_reduce_spelling> spelling;
	};

	struct warp_barrier
	{
		expression_id mask;
	};

	// `elected` is true in exactly one thread of `mask`; `destination` receives that
	// thread's lane.
	struct warp_elect
	{
		std::optional<variable_id> destination;
		variable_id elected;
		expression_id mask;
	};

	struct grid_dependency
	{
		bool wait{};
	};

	enum class fence_order : std::uint8_t
	{
		sequentially_consistent,
		acquire_release,
		acquire,
		release,
	};

	enum class fence_scope : std::uint8_t
	{
		block,
		device,
		system,
		cluster,
	};

	struct memory_fence
	{
		fence_order order{};
		fence_scope scope{};
	};

	// The fences of ptx::special_fence_kind, in the same order.
	enum class special_fence_kind : std::uint8_t
	{
		proxy_alias,
		proxy_alias_acquire,
		proxy_alias_release,
		membar_proxy_alias,
		membar_proxy_async,
		mbarrier_init,
		acquire_shared_cluster,
		release_shared_cta,
		async_generic_acquire_shared_cluster,
		async_generic_release_shared_cta,
		async_generic_release_shared_cluster_read,
		generic_fabric_acquire,
		generic_fabric_release,
		fabric_generic_acquire,
		fabric_generic_release,
		fabric_fabric_acquire,
		fabric_fabric_release,
		alias_read_release,
	};

	struct special_fence
	{
		special_fence_kind kind{};
	};

	// Triggers performance monitor event `value`, or the events of the 16-bit `value` mask.
	struct performance_event
	{
		bool mask{};
		std::uint32_t value{};
	};

	// Asks for the warp's per-thread register count to grow or shrink to `count`.
	struct register_limit
	{
		bool increase{};
		std::uint32_t count{};
	};

	struct mbarrier_layout_check
	{
		bool v1{};
		variable_id destination;
		address_space space{};
		expression_id address;
	};

	enum class trap_kind : std::uint8_t
	{
		abort,
		breakpoint,
	};

	struct trap
	{
		trap_kind kind{};
	};

	struct sleep
	{
		expression_id duration;
	};

	enum class shuffle_mode : std::uint8_t
	{
		up,
		down,
		butterfly,
		index,
	};

	// PTX shfl.sync: `lane` is operand b and `control` packs the clamp (bits 4:0) and the
	// segment mask (bits 12:8). `in_range` receives whether the computed source lane was
	// in range; an out-of-range thread reads its own value.
	struct warp_shuffle
	{
		shuffle_mode mode{};
		variable_id destination;
		std::optional<variable_id> in_range;
		expression_id value;
		expression_id lane;
		expression_id control;
		expression_id mask;
	};

	enum class vote_mode : std::uint8_t
	{
		all,
		any,
		uniform,
		ballot,
	};

	struct warp_vote
	{
		vote_mode mode{};
		variable_id destination;
		expression_id predicate;
		expression_id mask;
	};

	struct active_mask
	{
		variable_id destination;
	};

	enum class warp_reduction : std::uint8_t
	{
		add,
		unsigned_minimum,
		unsigned_maximum,
		signed_minimum,
		signed_maximum,
		bitwise_and,
		bitwise_or,
		bitwise_xor,
		float_minimum,
		float_maximum,
	};

	// The float reductions compare `absolute` values and return NaN for any NaN input when
	// `nan` is set.
	struct warp_reduce
	{
		warp_reduction operation{};
		variable_id destination;
		expression_id value;
		expression_id mask;
		bool absolute{};
		bool nan{};
	};

	// `destination` receives the 32-bit lane mask; `all_equal` is only produced by the
	// .all form.
	struct warp_match
	{
		bool all{};
		std::optional<variable_id> destination;
		std::optional<variable_id> all_equal;
		expression_id value;
		expression_id mask;
	};
}
