#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	// An explicit `.sem.scope` qualifier pair; `implied` keeps the PTX default (release or
	// acquire at CTA scope) unspelled.
	enum class barrier_semantics : std::uint8_t
	{
		implied,
		release,
		acquire,
		relaxed,
	};

	enum class barrier_scope : std::uint8_t
	{
		cta,
		cluster,
	};

	struct barrier_order
	{
		barrier_semantics semantics{};
		barrier_scope scope{};
	};

	struct mbarrier_init
	{
		address_space space{};
		expression_id address;
		expression_id count;
	};

	struct mbarrier_invalidate
	{
		address_space space{};
		expression_id address;
	};

	// An arrive-on with count one or `count`, which must not complete the phase with
	// `no_complete`; `drop` also lowers the expected count of later phases by the same amount.
	// With `expect_tx`, `count` is the tx-count of a preceding expect-tx and the arrival
	// count is one. A `cluster` barrier is addressed in the .shared::cluster window and
	// returns no state. A multicast targets the CTA ranks selected by `cta_mask`.
	struct mbarrier_arrive
	{
		std::optional<variable_id> state;
		address_space space{};
		expression_id address;
		bool drop{};
		bool no_complete{};
		bool expect_tx{};
		bool cluster{};
		barrier_order order;
		std::optional<expression_id> count;
		std::optional<expression_id> cta_mask;
	};

	// Raises (expect-tx) or lowers (complete-tx) the tx-count of the current phase by
	// `count`, completing it once no arrivals or transactions remain.
	struct mbarrier_transaction
	{
		address_space space{};
		expression_id address;
		bool complete{};
		bool cluster{};
		barrier_order order;
		expression_id count;
	};

	// Whether the phase identified by an arrive state, or with `parity` by the parity of a
	// 32-bit phase number, has completed; `blocking` may suspend up to `time_hint` ns.
	struct mbarrier_test_wait
	{
		address_space space{};
		expression_id address;
		expression_id phase;
		bool parity{};
		bool blocking{};
		barrier_order order;
		std::optional<expression_id> time_hint;
	};

	// The pending arrival count recorded in a non-completing arrive state.
	struct mbarrier_pending_count
	{
		expression_id state;
	};
}
