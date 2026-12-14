#pragma once

#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class barrier_spelling : std::uint8_t
	{
		bar,
		barrier,
	};

	struct barrier_sync
	{
		barrier_spelling spelling{};
		bool cta{};
		bool aligned{};
		operand barrier;
		std::optional<operand> thread_count;
	};

	// bar{.cta}.arrive and barrier{.cta}.arrive{.aligned}: the thread count is required.
	struct barrier_arrive
	{
		barrier_spelling spelling{};
		bool cta{};
		bool aligned{};
		operand barrier;
		operand thread_count;
	};

	enum class barrier_reduction : std::uint8_t
	{
		population_count,
		all,
		any,
	};

	// bar{.cta}.red and barrier{.cta}.red{.aligned}: `destination` is .u32 for .popc and a
	// predicate for .and/.or.
	struct barrier_reduce
	{
		barrier_spelling spelling{};
		bool cta{};
		bool aligned{};
		barrier_reduction operation{};
		scalar_type type;
		register_operand destination;
		operand barrier;
		std::optional<operand> thread_count;
		register_operand predicate;
		bool negated{};
	};

	struct warp_sync
	{
		operand member_mask;
	};

	struct elect_sync
	{
		std::optional<register_operand> destination;
		register_operand elected;
		operand member_mask;
	};

	struct grid_dependency_control
	{
		bool wait{};
	};

	enum class fence_semantics : std::uint8_t
	{
		membar,
		sequentially_consistent,
		acquire_release,
		unqualified,
		acquire,
		release,
	};

	enum class fence_scope : std::uint8_t
	{
		cta,
		gpu,
		system,
		cluster,
	};

	struct memory_fence
	{
		fence_semantics semantics{};
		fence_scope scope{};
	};

	// Fences whose spelling is fixed apart from the kind (PTX ISA 9.7.15.4): proxy fences
	// other than fence.proxy.async{.space} and fence.proxy.tensormap::generic, membar.proxy,
	// and the .op_restrict and .sync_restrict thread fences.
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

	// pmevent a / pmevent.mask a: `value` is an event index or a 16-bit event mask.
	struct performance_event
	{
		bool mask{};
		operand value;
	};

	// setmaxnreg.{inc,dec}.sync.aligned.u32 count;
	struct register_limit
	{
		bool increase{};
		scalar_type type;
		operand count;
	};

	// mbarrier.check_layout.layout::v{0,1}{.shared::cta}.b64 p, [barrier];
	struct mbarrier_layout_check
	{
		bool v1{};
		memory_space space{ memory_space::generic };
		scalar_type type;
		register_operand destination;
		address_operand barrier;
	};

	struct exit_thread
	{
	};

	struct trap
	{
	};

	struct breakpoint
	{
	};

	struct nanosleep
	{
		scalar_type type;
		operand duration;
	};

	enum class shuffle_mode : std::uint8_t
	{
		up,
		down,
		butterfly,
		index,
	};

	struct shuffle
	{
		shuffle_mode mode{};
		scalar_type type;
		register_operand destination;
		std::optional<register_operand> in_range;
		operand value;
		operand lane;
		operand control;
		operand member_mask;
	};

	enum class vote_mode : std::uint8_t
	{
		all,
		any,
		uniform,
		ballot,
	};

	struct vote
	{
		vote_mode mode{};
		scalar_type type;
		register_operand destination;
		register_operand predicate;
		bool negated{};
		operand member_mask;
	};

	struct active_mask
	{
		scalar_type type;
		register_operand destination;
	};

	enum class warp_reduction : std::uint8_t
	{
		add,
		minimum,
		maximum,
		bitwise_and,
		bitwise_or,
		bitwise_xor,
	};

	// `absolute` and `nan` are the .abs and .NaN qualifiers of the .f32 forms.
	struct reduce_sync
	{
		warp_reduction operation{};
		bool absolute{};
		bool nan{};
		scalar_type type;
		register_operand destination;
		operand value;
		operand member_mask;
	};

	struct match_sync
	{
		bool all{};
		scalar_type type;
		std::optional<register_operand> destination;
		std::optional<register_operand> predicate;
		operand value;
		operand member_mask;
	};
}
