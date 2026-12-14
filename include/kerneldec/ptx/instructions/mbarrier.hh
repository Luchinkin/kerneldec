#pragma once

#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	// The optional `.sem.scope` qualifier pair; `implied` when the mnemonic omits it.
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
		source_span span;
	};

	// mbarrier.init{.shared{::cta}}.b64 [barrier], count;
	struct mbarrier_init
	{
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		scalar_type type;
		address_operand barrier;
		operand count;
	};

	// mbarrier.inval{.shared{::cta}}.b64 [barrier];
	struct mbarrier_invalidate
	{
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		scalar_type type;
		address_operand barrier;
	};

	// mbarrier.{arrive,arrive_drop}{.expect_tx|.noComplete}{.sem.scope}{.space}
	// {.multicast::cluster::32b}.b64 state|_, [barrier]{, count}{, ctaMask};
	// `count` is the tx-count with .expect_tx.
	struct mbarrier_arrive
	{
		bool drop{};
		bool no_complete{};
		bool expect_tx{};
		barrier_order order;
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		bool cluster_space{};
		scalar_type type;
		std::optional<register_operand> state;
		address_operand barrier;
		std::optional<operand> count;
		std::optional<operand> cta_mask;
	};

	// mbarrier.{expect_tx,complete_tx}{.sem.scope}{.space}.b64 [barrier], tx_count;
	struct mbarrier_transaction
	{
		bool complete{};
		barrier_order order;
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		bool cluster_space{};
		scalar_type type;
		address_operand barrier;
		operand count;
	};

	// mbarrier.{test_wait,try_wait}{.parity}{.sem.scope}{.shared{::cta}}.b64 complete,
	// [barrier], phase{, time_hint}; `phase` is the arrive state or, with .parity, the phase
	// parity.
	struct mbarrier_test_wait
	{
		bool blocking{};
		bool parity{};
		barrier_order order;
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		scalar_type type;
		register_operand destination;
		address_operand barrier;
		operand phase;
		std::optional<operand> time_hint;
	};

	// mbarrier.pending_count.b64 count, state;
	struct mbarrier_pending_count
	{
		scalar_type type;
		register_operand destination;
		operand state;
	};
}
