#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	enum class cluster_barrier_operation : std::uint8_t
	{
		arrive,
		arrive_release,
		arrive_relaxed,
		wait,
		wait_acquire,
	};

	// Cluster-wide barrier phase step; an aligned one is executed by every thread of the
	// warp at the same instruction.
	struct cluster_barrier
	{
		cluster_barrier_operation operation{};
		bool aligned{};
	};

	struct cluster_fence
	{
		bool sequentially_consistent{};
	};

	// The address in the cluster CTA `rank` that corresponds to `address`: a generic address,
	// or a shared::cta/shared::cluster window address mapped into the shared::cluster window.
	struct cluster_map
	{
		bool shared_window{};
		expression_id address;
		expression_id rank;
	};

	// The rank of the cluster CTA whose shared memory holds `address` (32-bit result), a
	// generic or shared::cluster window address of `address_type` width.
	struct cluster_rank
	{
		bool shared_window{};
		expression_id address;
		width address_type{};
	};

	// cvta between generic and shared::cluster window addresses (64-bit).
	struct cluster_address_conversion
	{
		bool to_generic{};
		expression_id address;
	};

	// Whether the generic `address` falls within the shared::cluster window.
	struct cluster_space_test
	{
		expression_id address;
	};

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

	enum class cluster_type : std::uint8_t
	{
		bits,
		unsigned_integer,
		signed_integer,
		floating_point,
		// .f16x2, .bf16 and .bf16x2 (`.f16` is a 16-bit floating_point).
		half_pair,
		brain_float,
		brain_float_pair,
	};

	// An ordered `.cluster`-scope load of a .global, .shared::cta or generic address
	// (`relaxed` or `acquire`), as wide as the expression.
	struct cluster_ordered_load
	{
		cluster_space state_space{};
		cluster_order order{};
		expression_id address;
	};

	// shared::cluster loads extend each element to the destination register width.
	struct cluster_load
	{
		cluster_order order{};
		cluster_scope scope{};
		cluster_cache cache{};
		cluster_type type{};
		width element{};
		std::uint8_t count{ 1 };
		expression_id address;
		std::array<variable_id, 4> destinations{};
	};

	// `.cluster`-scope stores use global, shared::cta or generic addresses.
	// Stores to shared::cluster write only the low `element` bits of each value.
	struct cluster_store
	{
		cluster_space state_space{};
		cluster_order order{};
		cluster_scope scope{};
		cluster_cache cache{};
		cluster_type type{};
		width element{};
		std::uint8_t count{ 1 };
		expression_id address;
		std::array<expression_id, 4> values{};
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

	// atom/red on the shared::cluster window; `destination` is absent for red or atom `_`,
	// `compare` present for cas. `no_flush` spells `.add.noftz` (half precision and .f32).
	struct cluster_atomic
	{
		cluster_order order{};
		cluster_scope scope{};
		cluster_atomic_operation operation{};
		cluster_type type{};
		width element{};
		std::optional<variable_id> destination;
		expression_id address;
		expression_id value;
		std::optional<expression_id> compare;
		bool no_flush{};
		bool reduction{};
	};

	// Cluster routes signal `barrier` using either shared::cluster or generic addresses.
	// Release routes have no barrier; `global` distinguishes explicit .global from generic.
	enum class async_route : std::uint8_t
	{
		cluster,
		generic_cluster,
		release_gpu,
		release_sys,
		mmio_release_sys,
	};

	struct cluster_async_store
	{
		bool weak{};
		cluster_type type{};
		width element{};
		std::uint8_t count{ 1 };
		expression_id address;
		std::array<expression_id, 4> values{};
		expression_id barrier;
		async_route route{};
		bool global{};
	};

	struct cluster_async_reduce
	{
		cluster_atomic_operation operation{};
		cluster_type type{};
		width element{};
		expression_id address;
		expression_id value;
		expression_id barrier;
		async_route route{};
		bool global{};
	};
}
