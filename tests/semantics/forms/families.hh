#pragma once

#include "semantics/probes.hh"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	using lane_function
	    = std::uint64_t ( * )( const form& item, const input& values, std::size_t thread );

	[[nodiscard]] constexpr std::uint64_t mask( unsigned bits ) noexcept
	{
		return bits == 64 ? ~std::uint64_t{} : ( std::uint64_t{ 1 } << bits ) - 1;
	}

	[[nodiscard]] constexpr std::uint64_t extend(
	    std::uint64_t value, unsigned bits, bool sign ) noexcept
	{
		value &= mask( bits );
		if ( sign && ( value & ( std::uint64_t{ 1 } << ( bits - 1 ) ) ) != 0 )
		{
			value |= ~mask( bits );
		}
		return value;
	}

	[[nodiscard]] scalar make_scalar( char kind, unsigned bits );
	[[nodiscard]] form make_form( std::string spelling, scalar value_type,
	    std::string_view operands, unsigned result_bits = 0 );

	[[nodiscard]] std::vector<std::uint64_t> boundary_values(
	    unsigned bits, unsigned destination_bits );
	[[nodiscard]] std::vector<input> boundary_inputs(
	    std::span<const std::uint64_t> left, std::span<const std::uint64_t> right );
	[[nodiscard]] std::vector<input> standard_boundaries( unsigned bits );

	[[nodiscard]] bool is_active( const input& values, unsigned guard_mode );

	template <typename Compute>
	[[nodiscard]] reference_function lane_reference( Compute compute )
	{
		return [ compute = std::move( compute ) ]( const form& item,
		           std::span<const input> launch_inputs, std::size_t thread,
		           unsigned guard_mode ) -> std::uint64_t
		{
			const auto& values = launch_inputs[ thread ];
			if ( !is_active( values, guard_mode ) )
			{
				return output_sentinel & mask( item.destination_bits );
			}
			return compute( item, values, thread ) & mask( item.destination_bits );
		};
	}

	void write_dispatch( std::ostream& out, std::string_view instruction,
	    std::string_view after_instruction = {} );
	void write_value( std::ostream& out, const form& item );
	void write_result( std::ostream& out, const form& item );
	void write_standard_body( const form& item, std::ostream& out );

	[[nodiscard]] std::vector<form> arithmetic_forms();
	[[nodiscard]] std::vector<form> logic_forms();
	[[nodiscard]] std::vector<form> funnel_forms();
	[[nodiscard]] std::vector<form> compare_forms();
	[[nodiscard]] std::vector<form> move_forms();
	[[nodiscard]] std::vector<form> special_register_forms();
	[[nodiscard]] std::vector<form> convert_forms();
	[[nodiscard]] std::vector<form> memory_forms();
	[[nodiscard]] std::vector<form> cache_forms();
	[[nodiscard]] std::vector<form> pack_forms();
	[[nodiscard]] std::vector<form> control_forms();
	[[nodiscard]] std::vector<form> atomic_forms();
	[[nodiscard]] std::vector<form> async_copy_forms();
	[[nodiscard]] std::vector<form> mbarrier_forms();
	[[nodiscard]] std::vector<form> bulk_forms();
	[[nodiscard]] std::vector<form> bits_forms();
	[[nodiscard]] std::vector<form> warp_forms();
	[[nodiscard]] std::vector<form> float_arithmetic_forms();
	[[nodiscard]] std::vector<form> mixed_forms();
	[[nodiscard]] std::vector<form> half_forms();
	[[nodiscard]] std::vector<form> call_forms();
	[[nodiscard]] std::vector<form> video_forms();
	[[nodiscard]] std::vector<form> tensor_forms();
	[[nodiscard]] std::vector<form> wgmma_forms();
	[[nodiscard]] std::vector<form> tcgen05_forms();
	[[nodiscard]] std::vector<form> packed_integer_forms();
	[[nodiscard]] std::vector<form> stack_forms();
	[[nodiscard]] std::vector<form> cluster_forms();
	[[nodiscard]] std::vector<form> multimem_forms();
	[[nodiscard]] std::vector<form> fabric_forms();
	[[nodiscard]] std::vector<form> approximation_forms();
	[[nodiscard]] std::vector<form> legacy_forms();
	[[nodiscard]] std::vector<form> l2_hint_forms();
	[[nodiscard]] std::vector<form> trace_forms();
	[[nodiscard]] std::vector<form> sparse_forms();
	[[nodiscard]] std::vector<form> launch_control_forms();
	[[nodiscard]] std::vector<form> texture_forms();
	[[nodiscard]] std::vector<form> surface_forms();
	[[nodiscard]] std::vector<form> declarations_forms();
}
