#pragma once

#include "context.hh"

#include <span>

namespace kerneldec::ptx
{
	[[nodiscard]] std::span<const instruction_rule> cache_rules();
	[[nodiscard]] instruction_view describe( const prefetch& value );
	[[nodiscard]] instruction_view describe( const apply_priority& value );
	[[nodiscard]] instruction_view describe( const create_policy& value );
	[[nodiscard]] lower_result lower( lift_context& context, const prefetch& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const apply_priority& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const create_policy& operation );
	[[nodiscard]] std::span<const instruction_rule> pack_rules();
	[[nodiscard]] instruction_view describe( const convert_pack& value );
	[[nodiscard]] lower_result lower( lift_context& context, const convert_pack& operation );
	[[nodiscard]] std::span<const instruction_rule> async_copy_rules();
	[[nodiscard]] instruction_view describe( const async_copy& value );
	[[nodiscard]] instruction_view describe( const async_copy_commit& value );
	[[nodiscard]] instruction_view describe( const async_copy_wait& value );
	[[nodiscard]] instruction_view describe( const async_copy_arrive& value );
	[[nodiscard]] lower_result lower( lift_context& context, const async_copy& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const async_copy_commit& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const async_copy_wait& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const async_copy_arrive& operation );
	[[nodiscard]] std::span<const instruction_rule> mbarrier_rules();
	[[nodiscard]] instruction_view describe( const mbarrier_init& value );
	[[nodiscard]] instruction_view describe( const mbarrier_invalidate& value );
	[[nodiscard]] instruction_view describe( const mbarrier_arrive& value );
	[[nodiscard]] instruction_view describe( const mbarrier_test_wait& value );
	[[nodiscard]] instruction_view describe( const mbarrier_pending_count& value );
	[[nodiscard]] lower_result lower( lift_context& context, const mbarrier_init& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const mbarrier_invalidate& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const mbarrier_arrive& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const mbarrier_test_wait& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const mbarrier_pending_count& operation );
	[[nodiscard]] instruction_view describe( const mbarrier_transaction& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const mbarrier_transaction& operation );
	[[nodiscard]] std::span<const instruction_rule> bulk_rules();
	[[nodiscard]] instruction_view describe( const bulk_copy& value );
	[[nodiscard]] instruction_view describe( const bulk_reduce& value );
	[[nodiscard]] instruction_view describe( const bulk_prefetch& value );
	[[nodiscard]] instruction_view describe( const bulk_commit& value );
	[[nodiscard]] instruction_view describe( const bulk_wait& value );
	[[nodiscard]] instruction_view describe( const proxy_fence& value );
	[[nodiscard]] instruction_view describe( const tensor_copy& value );
	[[nodiscard]] instruction_view describe( const tensor_reduce& value );
	[[nodiscard]] instruction_view describe( const tensor_prefetch& value );
	[[nodiscard]] lower_result lower( lift_context& context, const bulk_copy& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const bulk_reduce& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const bulk_prefetch& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const bulk_commit& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const bulk_wait& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const proxy_fence& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const tensor_copy& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const tensor_reduce& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const tensor_prefetch& operation );
	[[nodiscard]] instruction_view describe( const tensormap_fence& value );
	[[nodiscard]] instruction_view describe( const bulk_store& value );
	[[nodiscard]] instruction_view describe( const tensormap_copy& value );
	[[nodiscard]] instruction_view describe( const tensormap_replace& value );
	[[nodiscard]] instruction_view describe( const tensormap_query& value );
	[[nodiscard]] lower_result lower( lift_context& context, const tensormap_fence& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const bulk_store& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const tensormap_copy& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const tensormap_replace& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const tensormap_query& operation );
	[[nodiscard]] std::span<const instruction_rule> memory_rules();
	[[nodiscard]] std::string memory_mnemonic( const instruction_view& instruction );
	[[nodiscard]] instruction_view describe( const load& value );
	[[nodiscard]] instruction_view describe( const store& value );
	[[nodiscard]] instruction_view describe( const convert_address& value );
	[[nodiscard]] instruction_view describe( const space_test& value );
	[[nodiscard]] lower_result lower( lift_context& context, const load& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const store& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const convert_address& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const space_test& operation );

	[[nodiscard]] std::span<const instruction_rule> move_rules();
	[[nodiscard]] instruction_view describe( const move_value& value );
	[[nodiscard]] lower_result lower( lift_context& context, const move_value& operation );

	[[nodiscard]] std::span<const instruction_rule> special_register_rules();
	[[nodiscard]] read_result read_special_source(
	    lift_context& context, const special_register_operand& source, scalar_type type );
	[[nodiscard]] instruction_view describe( const move_special_register& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const move_special_register& operation );

	[[nodiscard]] std::span<const instruction_rule> arithmetic_rules();
	[[nodiscard]] instruction_view describe( const binary& value );
	[[nodiscard]] instruction_view describe( const unary& value );
	[[nodiscard]] instruction_view describe( const multiply_add& value );
	[[nodiscard]] lower_result lower( lift_context& context, const binary& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const unary& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const multiply_add& operation );

	[[nodiscard]] std::span<const instruction_rule> logic_rules();
	[[nodiscard]] instruction_view describe( const logic_binary& value );
	[[nodiscard]] instruction_view describe( const logic_not& value );
	[[nodiscard]] lower_result lower( lift_context& context, const logic_binary& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const logic_not& operation );
	[[nodiscard]] instruction_view describe( const logic_lookup& value );
	[[nodiscard]] lower_result lower( lift_context& context, const logic_lookup& operation );
	[[nodiscard]] std::span<const instruction_rule> funnel_rules();
	[[nodiscard]] instruction_view describe( const funnel_shift& value );
	[[nodiscard]] lower_result lower( lift_context& context, const funnel_shift& operation );

	[[nodiscard]] std::span<const instruction_rule> compare_rules();
	[[nodiscard]] instruction_view describe( const compare& value );
	[[nodiscard]] instruction_view describe( const select& value );
	[[nodiscard]] lower_result lower( lift_context& context, const compare& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const select& operation );

	[[nodiscard]] std::span<const instruction_rule> convert_rules();
	[[nodiscard]] instruction_view describe( const convert& value );
	[[nodiscard]] lower_result lower( lift_context& context, const convert& operation );
	[[nodiscard]] instruction_view describe( const float_convert& value );
	[[nodiscard]] lower_result lower( lift_context& context, const float_convert& operation );
	[[nodiscard]] instruction_view describe( const narrow_convert& value );
	[[nodiscard]] lower_result lower( lift_context& context, const narrow_convert& operation );

	[[nodiscard]] std::span<const instruction_rule> control_rules();
	[[nodiscard]] instruction_view describe( const branch& value );
	[[nodiscard]] instruction_view describe( const return_instruction& value );
	[[nodiscard]] lower_result lower( lift_context& context, const branch& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const return_instruction& operation );
	[[nodiscard]] instruction_view describe( const indexed_branch& value );
	[[nodiscard]] lower_result lower( lift_context& context, const indexed_branch& operation );

	[[nodiscard]] std::span<const instruction_rule> atomic_rules();
	[[nodiscard]] read_result read_cas_replacement(
	    lift_context& context, const operand& source, scalar_type type );
	[[nodiscard]] instruction_view describe( const atomic& value );
	[[nodiscard]] lower_result lower( lift_context& context, const atomic& operation );

	[[nodiscard]] std::span<const instruction_rule> float_arithmetic_rules();
	[[nodiscard]] instruction_view describe( const float_binary& value );
	[[nodiscard]] lower_result lower( lift_context& context, const float_binary& operation );
	[[nodiscard]] instruction_view describe( const float_unary& value );
	[[nodiscard]] lower_result lower( lift_context& context, const float_unary& operation );
	[[nodiscard]] instruction_view describe( const float_multiply_add& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const float_multiply_add& operation );
	[[nodiscard]] instruction_view describe( const float_test& value );
	[[nodiscard]] lower_result lower( lift_context& context, const float_test& operation );
	[[nodiscard]] std::span<const instruction_rule> mixed_rules();
	[[nodiscard]] instruction_view describe( const mixed_arithmetic& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const mixed_arithmetic& operation );
	[[nodiscard]] bool native_call_parameter( const parameter_declaration& value );
	[[nodiscard]] bool native_array_abi( const entry& function );
	[[nodiscard]] std::span<const instruction_rule> call_rules();
	[[nodiscard]] instruction_view describe( const call& value );
	[[nodiscard]] lower_result lower( lift_context& context, const call& operation );
	[[nodiscard]] std::span<const instruction_rule> video_rules();
	[[nodiscard]] instruction_view describe( const video_scalar& value );
	[[nodiscard]] instruction_view describe( const video_multiply_add& value );
	[[nodiscard]] instruction_view describe( const video_simd& value );
	[[nodiscard]] lower_result lower( lift_context& context, const video_scalar& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const video_multiply_add& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const video_simd& operation );
	[[nodiscard]] instruction_view describe( const vector_load& value );
	[[nodiscard]] instruction_view describe( const vector_store& value );
	[[nodiscard]] instruction_view describe( const move_pack& value );
	[[nodiscard]] instruction_view describe( const move_unpack& value );
	[[nodiscard]] lower_result lower( lift_context& context, const vector_load& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const vector_store& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const move_pack& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const move_unpack& operation );
	[[nodiscard]] instruction_view describe( const compare_set& value );
	[[nodiscard]] instruction_view describe( const sign_select& value );
	[[nodiscard]] lower_result lower( lift_context& context, const compare_set& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const sign_select& operation );

	[[nodiscard]] std::span<const instruction_rule> warp_rules();
	[[nodiscard]] instruction_view describe( const barrier_sync& value );
	[[nodiscard]] lower_result lower( lift_context& context, const barrier_sync& operation );
	[[nodiscard]] instruction_view describe( const warp_sync& value );
	[[nodiscard]] lower_result lower( lift_context& context, const warp_sync& operation );
	[[nodiscard]] instruction_view describe( const memory_fence& value );
	[[nodiscard]] lower_result lower( lift_context& context, const memory_fence& operation );
	[[nodiscard]] instruction_view describe( const exit_thread& value );
	[[nodiscard]] lower_result lower( lift_context& context, const exit_thread& operation );
	[[nodiscard]] instruction_view describe( const trap& value );
	[[nodiscard]] lower_result lower( lift_context& context, const trap& operation );
	[[nodiscard]] instruction_view describe( const breakpoint& value );
	[[nodiscard]] lower_result lower( lift_context& context, const breakpoint& operation );
	[[nodiscard]] instruction_view describe( const nanosleep& value );
	[[nodiscard]] lower_result lower( lift_context& context, const nanosleep& operation );
	[[nodiscard]] instruction_view describe( const shuffle& value );
	[[nodiscard]] lower_result lower( lift_context& context, const shuffle& operation );
	[[nodiscard]] instruction_view describe( const vote& value );
	[[nodiscard]] lower_result lower( lift_context& context, const vote& operation );
	[[nodiscard]] instruction_view describe( const active_mask& value );
	[[nodiscard]] lower_result lower( lift_context& context, const active_mask& operation );
	[[nodiscard]] instruction_view describe( const reduce_sync& value );
	[[nodiscard]] lower_result lower( lift_context& context, const reduce_sync& operation );
	[[nodiscard]] instruction_view describe( const match_sync& value );
	[[nodiscard]] lower_result lower( lift_context& context, const match_sync& operation );
	[[nodiscard]] instruction_view describe( const barrier_arrive& value );
	[[nodiscard]] lower_result lower( lift_context& context, const barrier_arrive& operation );
	[[nodiscard]] instruction_view describe( const barrier_reduce& value );
	[[nodiscard]] lower_result lower( lift_context& context, const barrier_reduce& operation );
	[[nodiscard]] instruction_view describe( const elect_sync& value );
	[[nodiscard]] lower_result lower( lift_context& context, const elect_sync& operation );
	[[nodiscard]] instruction_view describe( const grid_dependency_control& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const grid_dependency_control& operation );
	[[nodiscard]] instruction_view describe( const special_fence& value );
	[[nodiscard]] lower_result lower( lift_context& context, const special_fence& operation );
	[[nodiscard]] instruction_view describe( const performance_event& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const performance_event& operation );
	[[nodiscard]] instruction_view describe( const register_limit& value );
	[[nodiscard]] lower_result lower( lift_context& context, const register_limit& operation );
	[[nodiscard]] instruction_view describe( const mbarrier_layout_check& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const mbarrier_layout_check& operation );

	[[nodiscard]] std::span<const instruction_rule> integer_extra_rules();
	[[nodiscard]] instruction_view describe( const integer_divide& value );
	[[nodiscard]] lower_result lower( lift_context& context, const integer_divide& operation );
	[[nodiscard]] instruction_view describe( const saturating_arithmetic& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const saturating_arithmetic& operation );
	[[nodiscard]] instruction_view describe( const multiply24& value );
	[[nodiscard]] lower_result lower( lift_context& context, const multiply24& operation );
	[[nodiscard]] instruction_view describe( const absolute_difference_add& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const absolute_difference_add& operation );
	[[nodiscard]] instruction_view describe( const carry_arithmetic& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const carry_arithmetic& operation );
	[[nodiscard]] instruction_view describe( const dot_product& value );
	[[nodiscard]] lower_result lower( lift_context& context, const dot_product& operation );
	[[nodiscard]] instruction_view describe( const carryless_multiply_add& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const carryless_multiply_add& operation );
	[[nodiscard]] std::span<const instruction_rule> packed_integer_rules();
	[[nodiscard]] instruction_view describe( const packed_integer& value );
	[[nodiscard]] lower_result lower( lift_context& context, const packed_integer& operation );
	[[nodiscard]] std::span<const instruction_rule> stack_rules();
	[[nodiscard]] instruction_view describe( const stack_allocation& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const stack_allocation& operation );
	[[nodiscard]] std::span<const instruction_rule> half_rules();
	[[nodiscard]] instruction_view describe( const half_binary& value );
	[[nodiscard]] lower_result lower( lift_context& context, const half_binary& operation );
	[[nodiscard]] instruction_view describe( const half_fused_multiply_add& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const half_fused_multiply_add& operation );
	[[nodiscard]] instruction_view describe( const half_unary& value );
	[[nodiscard]] lower_result lower( lift_context& context, const half_unary& operation );

	[[nodiscard]] std::span<const instruction_rule> bits_rules();
	[[nodiscard]] instruction_view describe( const bit_unary& value );
	[[nodiscard]] lower_result lower( lift_context& context, const bit_unary& operation );
	[[nodiscard]] instruction_view describe( const bit_field_extract& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const bit_field_extract& operation );
	[[nodiscard]] instruction_view describe( const bit_field_insert& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const bit_field_insert& operation );
	[[nodiscard]] instruction_view describe( const permute& value );
	[[nodiscard]] lower_result lower( lift_context& context, const permute& operation );
	[[nodiscard]] instruction_view describe( const find_nth_set& value );
	[[nodiscard]] lower_result lower( lift_context& context, const find_nth_set& operation );
	[[nodiscard]] instruction_view describe( const sign_zero_extend& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const sign_zero_extend& operation );
	[[nodiscard]] instruction_view describe( const bit_mask& value );
	[[nodiscard]] lower_result lower( lift_context& context, const bit_mask& operation );
	[[nodiscard]] std::span<const instruction_rule> tensor_rules();
	[[nodiscard]] instruction_view describe( const matrix_instruction& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const matrix_instruction& operation );
	[[nodiscard]] std::span<const instruction_rule> wgmma_rules();
	[[nodiscard]] instruction_view describe( const warpgroup_instruction& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const warpgroup_instruction& operation );
	[[nodiscard]] std::span<const instruction_rule> tcgen05_rules();
	[[nodiscard]] instruction_view describe( const tcgen05_instruction& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const tcgen05_instruction& operation );
	[[nodiscard]] std::span<const instruction_rule> texture_rules();
	[[nodiscard]] instruction_view describe( const texture_fetch& value );
	[[nodiscard]] instruction_view describe( const texture_query& value );
	[[nodiscard]] instruction_view describe( const opaque_type_test& value );
	[[nodiscard]] lower_result lower( lift_context& context, const texture_fetch& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const texture_query& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const opaque_type_test& operation );
	[[nodiscard]] std::span<const instruction_rule> surface_rules();
	[[nodiscard]] instruction_view describe( const surface_load& value );
	[[nodiscard]] instruction_view describe( const surface_store& value );
	[[nodiscard]] instruction_view describe( const surface_query& value );
	[[nodiscard]] lower_result lower( lift_context& context, const surface_load& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const surface_store& operation );
	[[nodiscard]] instruction_view describe( const surface_reduce& value );
	[[nodiscard]] lower_result lower( lift_context& context, const surface_reduce& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const surface_query& operation );
	[[nodiscard]] std::span<const instruction_rule> cluster_rules();
	[[nodiscard]] instruction_view describe( const cluster_barrier& value );
	[[nodiscard]] instruction_view describe( const cluster_fence& value );
	[[nodiscard]] instruction_view describe( const map_address& value );
	[[nodiscard]] instruction_view describe( const cluster_rank_query& value );
	[[nodiscard]] instruction_view describe( const cluster_address_conversion& value );
	[[nodiscard]] instruction_view describe( const cluster_space_test& value );
	[[nodiscard]] instruction_view describe( const cluster_load& value );
	[[nodiscard]] instruction_view describe( const cluster_store& value );
	[[nodiscard]] instruction_view describe( const cluster_atomic& value );
	[[nodiscard]] instruction_view describe( const async_store& value );
	[[nodiscard]] instruction_view describe( const async_reduce& value );
	[[nodiscard]] lower_result lower( lift_context& context, const cluster_barrier& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const cluster_fence& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const map_address& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const cluster_rank_query& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const cluster_address_conversion& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const cluster_space_test& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const cluster_load& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const cluster_store& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const cluster_atomic& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const async_store& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const async_reduce& operation );
	[[nodiscard]] std::span<const instruction_rule> multimem_rules();
	[[nodiscard]] instruction_view describe( const multimem_instruction& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const multimem_instruction& operation );
	[[nodiscard]] std::span<const instruction_rule> fabric_rules();
	[[nodiscard]] instruction_view describe( const fabric_instruction& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const fabric_instruction& operation );
	[[nodiscard]] std::span<const instruction_rule> approximation_rules();
	[[nodiscard]] instruction_view describe( const hardware_approximation& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const hardware_approximation& operation );
	[[nodiscard]] instruction_view describe( const stack_pointer& value );
	[[nodiscard]] lower_result lower( lift_context& context, const stack_pointer& operation );
	[[nodiscard]] std::span<const instruction_rule> legacy_rules();
	[[nodiscard]] instruction_view describe( const legacy_multiply_add& value );
	[[nodiscard]] instruction_view describe( const legacy_shuffle& value );
	[[nodiscard]] instruction_view describe( const legacy_vote& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const legacy_multiply_add& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const legacy_shuffle& operation );
	[[nodiscard]] lower_result lower( lift_context& context, const legacy_vote& operation );
	[[nodiscard]] std::span<const instruction_rule> l2_hint_rules();
	[[nodiscard]] instruction_view describe( const discard_cache& value );
	[[nodiscard]] instruction_view describe( const bulk_apply_priority& value );
	[[nodiscard]] instruction_view describe( const tensor_apply_priority& value );
	[[nodiscard]] lower_result lower( lift_context& context, const discard_cache& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const bulk_apply_priority& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const tensor_apply_priority& operation );
	[[nodiscard]] std::span<const instruction_rule> trace_rules();
	[[nodiscard]] instruction_view describe( const trace_mark& value );
	[[nodiscard]] lower_result lower( lift_context& context, const trace_mark& operation );
	[[nodiscard]] std::span<const instruction_rule> sparse_rules();
	[[nodiscard]] instruction_view describe( const sparse_compress& value );
	[[nodiscard]] instruction_view describe( const sparse_decompress& value );
	[[nodiscard]] lower_result lower( lift_context& context, const sparse_compress& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const sparse_decompress& operation );
	[[nodiscard]] std::span<const instruction_rule> launch_control_rules();
	[[nodiscard]] instruction_view describe( const launch_cancel_request& value );
	[[nodiscard]] instruction_view describe( const launch_cancel_query& value );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const launch_cancel_request& operation );
	[[nodiscard]] lower_result lower(
	    lift_context& context, const launch_cancel_query& operation );
}
