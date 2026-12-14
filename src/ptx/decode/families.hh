#pragma once

#include "context.hh"

namespace kerneldec::ptx::decode
{
	using family_decoder
	    = bool ( * )( mnemonic& modifiers, context& input, instruction_operation& result );

	bool load_destination( context& input, register_operand& result );
	bool store_source( context& input, operand& result );
	bool decode_memory( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_async_copy(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_cache( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_pack( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_mbarrier( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_bulk( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_bulk_reduce(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_proxy_fence( mnemonic& modifiers, instruction_operation& result );
	bool decode_tensormap_fence(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_bulk_store(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_tensormap( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_move( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_arithmetic(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_logic( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_funnel( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_compare( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_convert( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_control( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_atomic( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_bits( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_warp( mnemonic& modifiers, context& input, instruction_operation& result );
	bool is_mixed_arithmetic( const mnemonic& modifiers );
	bool decode_mixed( mnemonic& modifiers, context& input, instruction_operation& result );
	bool is_float_arithmetic( const mnemonic& modifiers );
	bool decode_float_arithmetic(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_call( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_video( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_matrix( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_wgmma( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_tcgen05( mnemonic& modifiers, context& input, instruction_operation& result );
	bool is_half_precision( const mnemonic& modifiers );
	bool decode_half_precision(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool is_packed_integer( const mnemonic& modifiers );
	bool decode_packed_integer(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_stack( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_texture( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_surface( mnemonic& modifiers, context& input, instruction_operation& result );
	[[nodiscard]] bool is_cluster_instruction( std::string_view opcode );
	bool decode_cluster( mnemonic& modifiers, context& input, instruction_operation& result );

	[[nodiscard]] bool is_special_register( const token& value );
	[[nodiscard]] std::optional<special_register_kind> special_vector( std::string_view name );
	bool decode_special_source( context& input, special_register_operand& result );
	bool decode_special_register_move( scalar_type type, const register_operand& destination,
	    context& input, instruction_operation& result );
	bool decode_multimem( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_fabric( mnemonic& modifiers, context& input, instruction_operation& result );
	[[nodiscard]] bool is_hardware_approximation( std::string_view opcode );
	bool decode_hardware_approximation(
	    mnemonic& modifiers, context& input, instruction_operation& result );
	[[nodiscard]] bool is_legacy_instruction( std::string_view opcode );
	bool decode_legacy( mnemonic& modifiers, context& input, instruction_operation& result );
	[[nodiscard]] bool is_bulk_apply_priority( std::string_view opcode );
	bool decode_l2_hint( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_trace( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_sparse( mnemonic& modifiers, context& input, instruction_operation& result );
	bool decode_launch_control(
	    mnemonic& modifiers, context& input, instruction_operation& result );
}
