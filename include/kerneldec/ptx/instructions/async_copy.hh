#pragma once

#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>
#include <kerneldec/support/source.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	// cp.async.{ca,cg}.shared{::cta}.global{.L2::cache_hint}{.L2::64B,128B,256B}
	// [destination], [source], copy_size{, extra}{, policy}; `extra` is src-size, or
	// ignore-src when it is a predicate register.
	struct async_copy
	{
		bool global_level{};
		source_span cache_span;
		bool cta_qualifier{};
		bool hinted{};
		// The .L2::<n>B prefetch size in bytes, or 0.
		std::uint16_t prefetch_size{};
		address_operand destination;
		address_operand source;
		operand copy_size;
		std::optional<operand> extra;
		std::optional<operand> policy;
	};

	struct async_copy_commit
	{
	};

	// cp.async.wait_group pending; or cp.async.wait_all without a count.
	struct async_copy_wait
	{
		std::optional<operand> pending;
	};

	// cp.async.mbarrier.arrive{.noinc}{.shared{::cta}}.b64 [barrier];
	struct async_copy_arrive
	{
		bool no_increment{};
		memory_space space{ memory_space::generic };
		bool cta_qualifier{};
		scalar_type type;
		address_operand barrier;
	};
}
