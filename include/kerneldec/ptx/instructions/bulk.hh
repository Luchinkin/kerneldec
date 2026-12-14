#pragma once

#include <kerneldec/ptx/instructions/atomic.hh>
#include <kerneldec/ptx/instructions/memory.hh>
#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>
#include <kerneldec/support/source.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	// The `.dst.src` pair of a bulk copy and its completion mechanism: the shared
	// destinations complete on an mbarrier (`.mbarrier::complete_tx::bytes`), the global one
	// through bulk async-groups (`.bulk_group`). `.shared::cluster.shared::cta` copies into
	// another CTA of the cluster.
	enum class bulk_route : std::uint8_t
	{
		cluster_from_global,
		cta_from_global,
		global_from_cta,
		cluster_from_cta,
	};

	// The optional `.weak` or `.relaxed.scope` qualifier of a bulk copy; `.relaxed` comes with
	// the `.b128` element type.
	enum class bulk_semantics : std::uint8_t
	{
		unspecified,
		weak,
		relaxed,
	};

	enum class bulk_multicast : std::uint8_t
	{
		none,
		// `.multicast::cluster`, `.multicast::cluster::16b` and `.multicast::cluster::32b`.
		cluster,
		cluster_16b,
		cluster_32b,
	};

	// `.mbarrier::report::disabled` and `.mbarrier::report::validity::per_*`.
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

	// cp.async.bulk{.sem}{.scope}.dst.src.completion{.report}{.multicast}{.L2::cache_hint}
	// {.ignore_oob}{.cp_mask}{.b128} [destination], [source], size{, left, right}{, [barrier]}
	// {, cta_mask}{, policy}{, byte_mask};
	struct bulk_copy
	{
		bulk_route route{};
		bulk_semantics semantics{};
		atomic_scope scope{};
		bulk_report report{};
		bulk_multicast multicast{};
		bool hinted{};
		bool ignore_oob{};
		address_operand destination;
		address_operand source;
		operand size;
		std::optional<operand> ignore_left;
		std::optional<operand> ignore_right;
		std::optional<address_operand> barrier;
		std::optional<operand> cta_mask;
		std::optional<operand> policy;
		std::optional<operand> byte_mask;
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

	// cp.reduce.async.bulk{.relaxed.scope}.dst.shared::cta.completion{.L2::cache_hint}.op
	// {.noftz}.type [destination], [source], size{, [barrier]}{, policy}; the destination is
	// .global (.bulk_group) or .shared::cluster (.mbarrier::complete_tx::bytes).
	struct bulk_reduce
	{
		bulk_route route{ bulk_route::global_from_cta };
		atomic_scope scope{};
		bulk_reduction operation{};
		bool no_flush{};
		source_span no_flush_span;
		bool hinted{};
		scalar_type type;
		address_operand destination;
		address_operand source;
		operand size;
		std::optional<address_operand> barrier;
		std::optional<operand> policy;
	};

	// cp.async.bulk.prefetch.L2.global{.L2::cache_hint or .L2::evict_last} [source], size{, policy};
	struct bulk_prefetch
	{
		address_operand source;
		operand size;
		std::optional<operand> policy;
		bool evict_last{};
	};

	struct bulk_commit
	{
	};

	// cp.async.bulk.wait_group{.read} pending; or .sync_restrict::proxy::async.
	struct bulk_wait
	{
		bool read{};
		bool async_proxy_only{};
		operand pending;
	};

	// fence.proxy.async{.space}; `space` is generic without a state space, and `cluster`
	// marks `.shared::cluster`.
	struct proxy_fence
	{
		memory_space space{ memory_space::generic };
		bool cluster{};
	};

	// fence.proxy.tensormap::generic.release.scope; or
	// fence.proxy.tensormap::generic.acquire.scope [address], size;
	struct tensormap_fence
	{
		bool acquire{};
		atomic_scope scope{};
		std::optional<address_operand> tensor_map;
		std::optional<operand> size;
	};

	// st.bulk{.weak}{.shared::cta} [address], size, initval;
	struct bulk_store
	{
		bool weak{};
		memory_space space{ memory_space::generic };
		address_operand address;
		operand size;
		operand initial;
	};

	// PTX ISA 9.7.10.28.5.2.2: rank sizes and, above 1D, rank - 1 lower strides
	// and the packed upper nibbles. The qualifier span locates invalid combinations.
	struct tensor_attributes
	{
		source_span qualifier;
		std::array<register_operand, 5> sizes{};
		std::array<register_operand, 4> lower_strides{};
		register_operand upper_strides;
	};

	// `[tensor_map{, global_address{, attributes}}, {coordinates}]`: the generic address
	// of a tensor-map object and one .s32 coordinate per dimension (five for gather4
	// and scatter4). In override forms a coordinate without a register is a literal.
	struct tensor_operand
	{
		register_operand map;
		vector_operand coordinates;
		source_span span;
		std::optional<register_operand> global_address;
		std::optional<tensor_attributes> attributes;
		std::array<immediate, 5> coordinate_literals{};
	};

	// The `.load_mode` of a tensor copy; `implicit_tile` spells none.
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

	// cp.async.bulk.tensor.dim.dst.src{.mode}.completion{.report}{.multicast}{.cta_group}
	// {.L2::cache_hint} [destination], [tensor], [barrier]{, {im2col}}{, cta_mask}{, policy};
	// or, to global, .dim.global.shared::cta{.mode}.bulk_group{.L2::cache_hint} [tensor],
	// [source]{, policy};
	struct tensor_copy
	{
		std::uint8_t dimensions{};
		tensor_mode mode{};
		bulk_route route{};
		bulk_report report{};
		bulk_multicast multicast{};
		// `.cta_group::1` or `.cta_group::2`; zero without one.
		std::uint8_t cta_group{};
		bool hinted{};
		address_operand shared;
		tensor_operand tensor;
		std::optional<address_operand> barrier;
		vector_operand im2col;
		std::optional<operand> cta_mask;
		std::optional<operand> policy;
	};

	// cp.reduce.async.bulk.tensor.dim.global.shared::cta.op{.mode}.bulk_group
	// {.L2::cache_hint} [tensor], [source]{, policy};
	struct tensor_reduce
	{
		std::uint8_t dimensions{};
		tensor_mode mode{};
		bulk_reduction operation{};
		bool hinted{};
		address_operand source;
		tensor_operand tensor;
		std::optional<operand> policy;
	};

	// cp.async.bulk.prefetch.tensor.dim.L2.global{.mode}{.L2::cache_hint or .L2::evict_last}
	// [tensor]{, {im2col}}{, policy};
	struct tensor_prefetch
	{
		std::uint8_t dimensions{};
		tensor_mode mode{};
		bool evict_last{};
		tensor_operand tensor;
		vector_operand im2col;
		std::optional<operand> policy;
	};

	// tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.scope
	// .sync.aligned [destination], [source], size;
	struct tensormap_copy
	{
		atomic_scope scope{};
		address_operand destination;
		address_operand source;
		operand size;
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
		// The allocation class alone: `.alloc_small` or `.alloc_large` without a field.
		alloc_class,
	};

	enum class tensormap_allocation : std::uint8_t
	{
		none,
		small,
		large,
		same,
	};

	// tensormap.replace.tile.field{.alloc}{.ss}.b1024.type [address]{, ordinal}, value;
	// or tensormap.replace.tile.alloc{.ss}.b1024 [address];
	struct tensormap_replace
	{
		tensormap_field field{};
		tensormap_allocation allocation{};
		memory_space space{ memory_space::generic };
		scalar_type type;
		address_operand address;
		std::optional<operand> ordinal;
		std::optional<operand> value;
	};

	// tensormap.query.alloc_class_large{.ss}.b1024 predicate, [address];
	struct tensormap_query
	{
		memory_space space{ memory_space::generic };
		register_operand destination;
		address_operand address;
		bool explicit_entry{};
	};
}
