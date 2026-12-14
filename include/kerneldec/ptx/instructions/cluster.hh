#pragma once

#include <kerneldec/ptx/instructions/warp.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	enum class cluster_barrier_operation : std::uint8_t
	{
		arrive,
		arrive_release,
		arrive_relaxed,
		wait,
		wait_acquire,
	};

	// barrier.cluster.arrive{.release,.relaxed}{.aligned} and
	// barrier.cluster.wait{.acquire}{.aligned}.
	struct cluster_barrier
	{
		cluster_barrier_operation operation{};
		bool aligned{};
	};

	// fence{.sc,.acq_rel}.cluster.
	struct cluster_fence
	{
		fence_semantics semantics{};
	};

	// mapa{.shared::cluster}.type d, a, b: `a` is a register or, in the shared::cluster
	// form, a .shared variable.
	struct map_address
	{
		bool shared_window{};
		scalar_type type;
		register_operand destination;
		operand source;
		operand rank;
	};

	// getctarank{.shared::cluster}.type d, a.
	struct cluster_rank_query
	{
		bool shared_window{};
		scalar_type type;
		register_operand destination;
		operand source;
	};

	// cvta{.to}.shared::cluster.u64.
	struct cluster_address_conversion
	{
		bool to_generic{};
		scalar_type type;
		register_operand destination;
		operand source;
	};

	// isspacep.shared::cluster.
	struct cluster_space_test
	{
		register_operand destination;
		register_operand source;
	};

	// The state space of a cluster access: `.shared::cluster`, or the spaces whose ordered
	// accesses take the `.cluster` scope.
	enum class cluster_space : std::uint8_t
	{
		shared_cluster,
		global,
		shared,
		shared_cta,
		generic,
	};

	enum class cluster_order : std::uint8_t
	{
		plain,
		weak,
		volatile_access,
		relaxed,
		acquire,
		release,
		acquire_release,
	};

	enum class cluster_scope : std::uint8_t
	{
		none,
		cta,
		cluster,
		gpu,
		system,
	};

	// Only weak accesses take a cache operator.
	enum class cluster_cache : std::uint8_t
	{
		none,
		ca,
		cg,
		cs,
		lu,
		cv,
		wb,
		wt,
	};

	// `elements` holds the destinations of a vector access (count > 1).
	struct cluster_load
	{
		cluster_space state_space{};
		cluster_order order{};
		cluster_scope scope{};
		cluster_cache cache{};
		std::uint8_t count{ 1 };
		scalar_type type;
		register_operand destination;
		vector_operand elements;
		address_operand address;
	};

	struct cluster_store
	{
		cluster_space state_space{};
		cluster_order order{};
		cluster_scope scope{};
		cluster_cache cache{};
		std::uint8_t count{ 1 };
		scalar_type type;
		address_operand address;
		operand source;
		vector_operand elements;
	};

	enum class cluster_atomic_operation : std::uint8_t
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

	// atom{.sem}{.scope}.shared::cluster.op{.noftz}.type and
	// red{.sem}{.scope}.shared::cluster.op{.noftz}.type; `compare` is the `b` operand of cas,
	// whose `value` is `c`.
	struct cluster_atomic
	{
		bool reduction{};
		cluster_order order{};
		cluster_scope scope{};
		cluster_atomic_operation operation{};
		bool no_flush{};
		scalar_type type;
		std::optional<register_operand> destination; // Absent for red and atom with `_`.
		address_operand address;
		operand value;
		std::optional<operand> compare;
	};

	enum class async_route : std::uint8_t
	{
		cluster,
		generic_cluster,
		release_gpu,
		release_sys,
		mmio_release_sys,
	};

	[[nodiscard]] constexpr bool has_async_barrier( async_route route ) noexcept
	{
		return route == async_route::cluster || route == async_route::generic_cluster;
	}

	// Cluster routes complete through `barrier`. Release routes have no barrier and
	// `global` distinguishes explicit .global from generic addressing.
	struct async_store
	{
		bool weak{};
		std::uint8_t count{ 1 };
		scalar_type type;
		address_operand address;
		operand source;
		vector_operand elements;
		address_operand barrier;
		async_route route{};
		bool global{};
	};

	struct async_reduce
	{
		cluster_atomic_operation operation{};
		scalar_type type;
		address_operand address;
		operand value;
		address_operand barrier;
		async_route route{};
		bool global{};
	};
}
