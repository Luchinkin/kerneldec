#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	// clusterlaunchcontrol.try_cancel (PTX ISA 9.7.15.18): asynchronously requests to
	// cancel a cluster that has not started and writes the 16-byte opaque response at
	// `response`, completing `bytes` on the mbarrier at `barrier` (both in `space`, shared
	// or generic); with `multicast`, into every CTA of the cluster.
	struct launch_cancel_request
	{
		address_space space{};
		bool multicast{};
		expression_id response;
		expression_id barrier;
	};

	enum class cancel_query : std::uint8_t
	{
		is_canceled,
		first_ctaid,
		first_ctaid_x,
		first_ctaid_y,
		first_ctaid_z,
	};

	// clusterlaunchcontrol.query_cancel (PTX ISA 9.7.15.19) of the b128 `response`: the b1
	// is_canceled flag or the b32 ctaid coordinates in `destinations` (x, y, z, and the
	// unspecified fourth element of .v4; sinks are empty).
	struct launch_cancel_query
	{
		cancel_query query{};
		std::array<std::optional<variable_id>, 4> destinations{};
		expression_id response;
	};
}
