#include "families.hh"
#include "memory.hh"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role address_pair_roles[]{ address, address };
		constexpr operand_role predicate_roles[]{ predicate };

		constexpr type_set response_type{ class_bit( type_class::bit ), 128, 128 };
		constexpr type_set predicate_response_types{
		    class_bit( type_class::predicate ) | class_bit( type_class::bit ), 128, 128 };
		constexpr type_set coordinate_response_types{
		    class_bit( type_class::bit ), 32, 128 };

		// PTX ISA 9.7.15.18: .multicast::cluster::all on sm_100a, sm_101a (sm_110a), sm_120a
		// and, from PTX 8.8, the sm_100f, sm_110f, and sm_120f families.
		constexpr std::string_view multicast_targets[]{
		    "sm_100a", "sm_101a", "sm_110a", "sm_120a", "sm_100f", "sm_110f", "sm_120f" };

		// PTX ISA 9.7.15.18-19: PTX 8.6 and sm_100.
		constexpr instruction_rule rules[]{
		    { "clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes",
		        response_type, address_pair_roles, { 8, 6 }, 100 },
		    { "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::"
		      "bytes",
		        response_type, {}, { 8, 6 }, 100 },
		    { "clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes."
		      "multicast::"
		      "cluster::all",
		        response_type, address_pair_roles, { 8, 6 }, 100, multicast_targets },
		    { "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::"
		      "bytes."
		      "multicast::cluster::all",
		        response_type, {}, { 8, 6 }, 100, multicast_targets },
		    { "clusterlaunchcontrol.query_cancel.is_canceled", predicate_response_types,
		        predicate_roles, { 8, 6 }, 100 },
		    { "clusterlaunchcontrol.query_cancel.get_first_ctaid.v4",
		        coordinate_response_types, {}, { 8, 6 }, 100 },
		    { "clusterlaunchcontrol.query_cancel.get_first_ctaid::x",
		        coordinate_response_types, {}, { 8, 6 }, 100 },
		    { "clusterlaunchcontrol.query_cancel.get_first_ctaid::y",
		        coordinate_response_types, {}, { 8, 6 }, 100 },
		    { "clusterlaunchcontrol.query_cancel.get_first_ctaid::z",
		        coordinate_response_types, {}, { 8, 6 }, 100 },
		};
		constexpr std::size_t query_first = 4;

		constexpr scalar_type b32{ type_class::bit, 32 };
		constexpr scalar_type b128{ type_class::bit, 128 };
	}

	std::span<const instruction_rule> launch_control_rules()
	{
		return rules;
	}

	instruction_view describe( const launch_cancel_request& value )
	{
		const auto& rule = rules[ ( value.multicast ? 2 : 0 )
		    + ( value.space == memory_space::shared ? 1 : 0 ) ];
		if ( value.space == memory_space::shared )
		{
			return { &rule, { value.type }, 1, {} };
		}
		return { &rule, { value.type }, 1, { &value.response, &value.barrier } };
	}

	// The 16-byte response and the mbarrier are both .shared::cta (or generic) addresses.
	lower_result lower( lift_context& context, const launch_cancel_request& operation )
	{
		const auto response
		    = read_memory_address( context, operation.response, operation.space );
		if ( !response )
		{
			return std::unexpected( response.error() );
		}
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		return ir::launch_cancel_request{
		    lower_space( operation.space ), operation.multicast, *response, *barrier };
	}

	instruction_view describe( const launch_cancel_query& value )
	{
		const auto& rule = rules[ query_first + static_cast<std::size_t>( value.query ) ];
		if ( value.query == cancel_query::is_canceled )
		{
			return {
			    &rule, { value.result_type, value.type }, 2, { &value.predicate } };
		}
		return { &rule, { value.result_type, value.type }, 2, {} };
	}

	// The response is opaque: a .b128 register loaded from the try_cancel location.
	lower_result lower( lift_context& context, const launch_cancel_query& operation )
	{
		if ( operation.query != cancel_query::is_canceled && operation.result_type != b32 )
		{
			return lift_context::failure( operation.coordinate.span.length != 0
			        ? operation.coordinate.span
			        : operation.ctaid.span,
			    "clusterlaunchcontrol.query_cancel.get_first_ctaid returns .b32 "
			    "values" );
		}
		if ( operation.type != b128 )
		{
			return lift_context::failure( operation.response.span,
			    "the try_cancel response is a .b128 register" );
		}
		if ( auto checked = context.check_register( operation.response, exact, b128 );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		ir::launch_cancel_query result{};
		result.query = static_cast<ir::cancel_query>( operation.query );
		result.response = context.read_register( operation.response.id );
		switch ( operation.query )
		{
		case cancel_query::is_canceled:
			result.destinations[ 0 ] = ir::variable_id{ operation.predicate.id.index };
			break;
		case cancel_query::first_ctaid:
			for ( std::size_t index = 0; index < operation.ctaid.count; ++index )
			{
				const auto& element = operation.ctaid.elements[ index ];
				if ( !element.id )
				{
					continue;
				}
				const register_operand coordinate{ *element.id, element.span };
				if ( auto checked
				    = context.check_register( coordinate, exact, b32 );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				result.destinations[ index ] = ir::variable_id{ element.id->index };
			}
			break;
		default:
			if ( auto checked
			    = context.check_register( operation.coordinate, exact, b32 );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			result.destinations[ 0 ] = ir::variable_id{ operation.coordinate.id.index };
			break;
		}
		return result;
	}
}
