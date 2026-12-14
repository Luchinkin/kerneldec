#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	enum class prefetch_level : std::uint8_t
	{
		level1,
		level2,
		level2_evict_last,
		level2_evict_normal,
		// At least 32 bytes into L1; the byte at `address` must be valid.
		level1_32_bytes,
		// A tensor map in the .const window (or generic).
		tensormap,
	};

	// A performance hint without effect on memory (PTX ISA 9.7.10.16): brings the line at
	// `address` (in `space`, or generic for the uniform cache) into a cache level.
	struct prefetch
	{
		address_space space{};
		prefetch_level level{};
		bool uniform{};
		expression_id address;
	};

	// applypriority.L2::evict_normal on the 128 bytes at `address` (PTX ISA 9.7.10.17).
	struct apply_priority
	{
		address_space space{};
		expression_id address;
	};

	enum class eviction_priority : std::uint8_t
	{
		evict_last,
		evict_normal,
		evict_first,
		evict_unchanged,
	};

	enum class policy_kind : std::uint8_t
	{
		fractional,
		range,
		convert,
		fabric_range,
	};

	// Assigns the opaque b64 cache policy createpolicy computes from its operands
	// (PTX ISA 9.7.10.21): an optional b32 fraction (float bits), a range address in
	// `space` with b32 primary and total sizes (for `fabric_range`, a b32 logical
	// `endpoint` and a b64 offset in `address`), or a b64 CUDA access property.
	struct create_policy
	{
		variable_id destination;
		policy_kind kind{};
		address_space space{};
		eviction_priority primary{};
		std::optional<eviction_priority> secondary;
		std::optional<expression_id> fraction;
		expression_id address;
		expression_id endpoint;
		expression_id primary_size;
		expression_id total_size;
		expression_id source;
	};
}
