#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	// Starts copying `size` bytes from the global `source` address to the shared window
	// `destination`. Only the first `source_size` bytes are read, or none when
	// `ignore_source` is true; the remaining bytes are written as zero. `policy` and
	// `prefetch_size` are L2 hints; `global_level` and `cta_qualifier` spell .cg and
	// .shared::cta.
	struct async_copy
	{
		expression_id destination;
		expression_id source;
		std::uint8_t size{};
		bool global_level{};
		std::optional<expression_id> source_size;
		std::optional<expression_id> ignore_source;
		bool cta_qualifier{};
		std::uint16_t prefetch_size{};
		std::optional<expression_id> policy;
	};

	// Closes the thread's uncommitted copies into a new copy group.
	struct async_copy_commit
	{
	};

	// Waits until at most `pending` of the most recent copy groups are incomplete; without
	// a count, commits the uncommitted copies and waits for every group.
	struct async_copy_wait
	{
		std::optional<std::uint64_t> pending;
	};

	// Makes the mbarrier at `address` observe an arrival once the thread's prior copies
	// complete; without `no_increment` its pending count is first raised by one.
	struct async_copy_arrive
	{
		address_space space{};
		expression_id address;
		bool no_increment{};
	};
}
