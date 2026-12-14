#pragma once

#include <kerneldec/ir/nodes/atomic.hh>
#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	// Shared destinations complete their byte count on the destination CTA's
	// mbarrier. Global destinations join the thread's next bulk async-group.
	enum class bulk_route : std::uint8_t
	{
		cluster_from_global,
		cta_from_global,
		global_from_cta,
		cluster_from_cta,
	};

	// The memory semantics a bulk copy spells: none (weak by default), `.weak`, or
	// `.relaxed` at `scope` with 128-bit atomic elements.
	enum class bulk_semantics : std::uint8_t
	{
		unspecified,
		weak,
		relaxed,
	};

	// Multicast to the cluster CTAs whose rank bit is set in a 16- or 32-bit mask, spelled
	// without or with its width.
	enum class bulk_multicast : std::uint8_t
	{
		none,
		cluster,
		cluster_16b,
		cluster_32b,
	};

	enum class bulk_report : std::uint8_t
	{
		none,
		disabled,
		validity_80000000,
		validity_8000,
		validity_80,
		validity_8,
		element_ff,
	};

	// `size` and `.ignore_oob` margins are in bytes; ignored edges are indeterminate.
	// `byte_mask` selects writes within each 16-byte chunk. Multicast uses the
	// same offsets in each selected CTA. `policy` hints at L2 eviction.
	struct bulk_copy
	{
		bulk_route route{};
		bulk_semantics semantics{};
		atomic_scope scope{};
		bulk_report report{};
		bulk_multicast multicast{};
		expression_id destination;
		expression_id source;
		expression_id size;
		std::optional<expression_id> barrier;
		std::optional<expression_id> ignore_left;
		std::optional<expression_id> ignore_right;
		std::optional<expression_id> cta_mask;
		std::optional<expression_id> policy;
		std::optional<expression_id> byte_mask;
	};

	enum class bulk_reduction : std::uint8_t
	{
		add,
		minimum,
		maximum,
		increment,
		decrement,
		bitwise_and,
		bitwise_or,
		bitwise_xor,
	};

	enum class bulk_element : std::uint8_t
	{
		b32,
		u32,
		s32,
		b64,
		u64,
		s64,
		f16,
		bf16,
		f32,
		f64,
	};

	// Reduces `size` bytes from shared memory into global memory or another CTA's
	// shared memory. Explicit `.relaxed.scope` gives per-element atomicity.
	struct bulk_reduce
	{
		bulk_route route{ bulk_route::global_from_cta };
		std::optional<atomic_scope> scope;
		bulk_reduction operation{};
		bulk_element element{};
		bool no_flush{};
		expression_id destination;
		expression_id source;
		expression_id size;
		std::optional<expression_id> barrier;
		std::optional<expression_id> policy;
	};

	// Hints that `size` bytes of global memory at `source` be prefetched to L2.
	struct bulk_prefetch
	{
		expression_id source;
		expression_id size;
		std::optional<expression_id> policy;
		bool evict_last{};
	};

	// Closes the thread's uncommitted bulk-group operations into a new bulk async-group.
	struct bulk_commit
	{
	};

	// Waits until at most `pending` of the most recent bulk async-groups are incomplete, or
	// with `read` until their sources have been read. `async_proxy_only` orders the groups'
	// accesses only before later async-proxy accesses.
	struct bulk_wait
	{
		bool read{};
		bool async_proxy_only{};
		std::uint32_t pending{};
	};

	// Orders the thread's generic-proxy and async-proxy accesses to `space` (all spaces
	// when generic); `cluster` widens .shared to the .shared::cluster window.
	struct proxy_fence
	{
		address_space space{};
		bool cluster{};
	};

	// A release (generic → tensormap proxy) or, for the 128-byte tensor map at `address`,
	// an acquire proxy fence at `scope`.
	struct tensormap_fence
	{
		bool acquire{};
		atomic_scope scope{};
		std::optional<expression_id> address;
	};

	// Zeroes `size` bytes of shared memory via a generic or .shared::cta address.
	struct bulk_store
	{
		bool weak{};
		address_space space{};
		expression_id address;
		expression_id size;
	};

	// Override sizes use the low byte. Above rank one, each lower stride and
	// corresponding nibble of upper_strides give a 36-bit stride in units of 16 bytes.
	struct tensor_attributes
	{
		std::array<expression_id, 5> sizes{};
		std::array<expression_id, 4> lower_strides{};
		expression_id upper_strides;
	};

	// A tensor-map generic address and its coordinates: one signed 32-bit value per
	// dimension, or a column and four rows for gather4/scatter4.
	struct tensor_coordinates
	{
		expression_id map;
		std::uint8_t dimensions{};
		std::uint8_t count{};
		std::array<expression_id, 5> values{};
		std::optional<expression_id> global_address{};
		std::optional<tensor_attributes> attributes{};
	};

	enum class tensor_mode : std::uint8_t
	{
		implicit_tile,
		tile,
		gather4,
		scatter4,
		im2col,
		im2col_w,
		im2col_w_128,
		im2col_no_offs,
		im2col_no_offs_w,
	};

	// The 16-bit im2col offsets (or wHalo and wOffset) of an im2col access.
	struct tensor_offsets
	{
		std::uint8_t count{};
		std::array<expression_id, 3> values{};
	};

	// `shared` is a window address; the tensor map describes the global side.
	struct tensor_copy
	{
		bulk_route route{};
		tensor_mode mode{};
		bulk_report report{};
		bulk_multicast multicast{};
		std::uint8_t cta_group{};
		expression_id shared;
		tensor_coordinates tensor;
		std::optional<expression_id> barrier;
		tensor_offsets offsets;
		std::optional<expression_id> cta_mask;
		std::optional<expression_id> policy;
	};

	// The tensor map determines the element type of the shared source box.
	struct tensor_reduce
	{
		bulk_reduction operation{};
		tensor_mode mode{};
		expression_id source;
		tensor_coordinates tensor;
		std::optional<expression_id> policy;
	};

	// Prefetches a tensor box to L2.
	struct tensor_prefetch
	{
		tensor_mode mode{};
		bool evict_last{};
		tensor_coordinates tensor;
		tensor_offsets offsets;
		std::optional<expression_id> policy;
	};

	// Copies the 128-byte tensor map at the shared::cta window address `source` to global
	// `destination` and releases it to the tensormap proxy at `scope` (warp-synchronous).
	struct tensormap_copy
	{
		atomic_scope scope{};
		expression_id destination;
		expression_id source;
	};

	enum class tensormap_field : std::uint8_t
	{
		rank,
		box_dim,
		global_dim,
		global_stride,
		element_stride,
		elemtype,
		interleave_layout,
		swizzle_mode,
		swizzle_atomicity,
		fill_mode,
		global_address,
		alloc_class,
	};

	enum class tensormap_allocation : std::uint8_t
	{
		none,
		small,
		large,
		same,
	};

	// `ordinal` selects a dimension. Allocation-only changes omit `value`.
	struct tensormap_replace
	{
		tensormap_field field{};
		tensormap_allocation allocation{};
		address_space space{};
		expression_id address;
		std::uint8_t ordinal{};
		std::optional<expression_id> value;
	};

	// True for the large allocation class.
	struct tensormap_query
	{
		address_space space{};
		expression_id address;
	};
}
