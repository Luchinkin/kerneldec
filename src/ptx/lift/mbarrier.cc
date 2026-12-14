// Multicast arrivals: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
#include "families.hh"
#include "memory.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto word = shift_amount;

		constexpr type_set bit64{ class_bit( type_class::bit ), 64, 64 };
		constexpr std::uint64_t maximum_count = ( std::uint64_t{ 1 } << 20 ) - 1;

		// Generic, .shared, .shared::cta, then .shared::cluster.
		constexpr std::size_t space_count = 4;
		constexpr std::string_view space_names[ space_count ]{
		    "", ".shared", ".shared::cta", ".shared::cluster" };
		constexpr std::size_t cluster_space = 3;

		// Unqualified, then the release (or, for waits, acquire) and relaxed `.sem.scope`
		// pairs at CTA and cluster scope.
		constexpr std::size_t order_count = 5;
		constexpr std::size_t implied_order = 0;
		constexpr std::string_view release_orders[ order_count ]{
		    "", ".release.cta", ".release.cluster", ".relaxed.cta", ".relaxed.cluster" };
		constexpr std::string_view acquire_orders[ order_count ]{
		    "", ".acquire.cta", ".acquire.cluster", ".relaxed.cta", ".relaxed.cluster" };

		enum class shape_kind : std::uint8_t
		{
			plain,
			arrival,
			sink_arrival,
			multicast,
			no_complete,
			waiting,
			transaction,
		};

		struct shape
		{
			std::string_view name;
			std::span<const operand_role> generic_roles;
			std::span<const operand_role> window_roles;
			isa_version version;
			unsigned architecture{};
			shape_kind kind{};
		};

		constexpr operand_role init_roles[]{ address, word };
		constexpr operand_role window_init_roles[]{ word };
		constexpr operand_role invalidate_roles[]{ address };
		constexpr operand_role arrive_roles[]{ exact, address };
		constexpr operand_role window_arrive_roles[]{ exact };
		constexpr operand_role counted_arrive_roles[]{ exact, address, word };
		constexpr operand_role window_counted_arrive_roles[]{ exact, word };
		constexpr operand_role sink_counted_arrive_roles[]{ address, word };
		constexpr operand_role window_sink_counted_arrive_roles[]{ word };
		constexpr operand_role multicast_counted_roles[]{ address, word, word };
		constexpr operand_role window_multicast_counted_roles[]{ word, word };
		constexpr std::string_view multicast_targets[]{ "sm_107f" };
		constexpr operand_role wait_roles[]{ predicate, address, exact };
		constexpr operand_role window_wait_roles[]{ predicate, exact };
		constexpr operand_role parity_roles[]{ predicate, address, word };
		constexpr operand_role window_parity_roles[]{ predicate, word };
		constexpr operand_role hinted_wait_roles[]{ predicate, address, exact, word };
		constexpr operand_role window_hinted_wait_roles[]{ predicate, exact, word };
		constexpr operand_role hinted_parity_roles[]{ predicate, address, word, word };
		constexpr operand_role window_hinted_parity_roles[]{ predicate, word, word };
		constexpr operand_role pending_count_roles[]{ word, exact };

		using enum shape_kind;

		// PTX ISA 9.7.15.16.12-19. Arrival rows alternate state and sink destinations.
		constexpr shape shapes[]{
		    { "mbarrier.init", init_roles, window_init_roles, { 7, 0 }, 80, plain },
		    { "mbarrier.inval", invalidate_roles, {}, { 7, 0 }, 80, plain },
		    { "mbarrier.arrive", arrive_roles, window_arrive_roles, { 7, 0 }, 80, arrival },
		    { "mbarrier.arrive", invalidate_roles, {}, { 7, 1 }, 80, sink_arrival },
		    { "mbarrier.arrive.noComplete", counted_arrive_roles,
		        window_counted_arrive_roles, { 7, 0 }, 80, no_complete },
		    { "mbarrier.arrive.noComplete", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 7, 1 }, 80, no_complete },
		    { "mbarrier.arrive_drop", arrive_roles, window_arrive_roles, { 7, 0 }, 80,
		        arrival },
		    { "mbarrier.arrive_drop", invalidate_roles, {}, { 7, 0 }, 80, sink_arrival },
		    { "mbarrier.arrive_drop.noComplete", counted_arrive_roles,
		        window_counted_arrive_roles, { 7, 0 }, 80, no_complete },
		    { "mbarrier.arrive_drop.noComplete", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 7, 0 }, 80, no_complete },
		    { "mbarrier.test_wait", wait_roles, window_wait_roles, { 7, 0 }, 80, waiting },
		    { "mbarrier.test_wait.parity", parity_roles, window_parity_roles, { 7, 1 }, 80,
		        waiting },
		    { "mbarrier.try_wait", wait_roles, window_wait_roles, { 7, 8 }, 90, waiting },
		    { "mbarrier.try_wait", hinted_wait_roles, window_hinted_wait_roles, { 7, 8 },
		        90, waiting },
		    { "mbarrier.try_wait.parity", parity_roles, window_parity_roles, { 7, 8 }, 90,
		        waiting },
		    { "mbarrier.try_wait.parity", hinted_parity_roles, window_hinted_parity_roles,
		        { 7, 8 }, 90, waiting },
		    { "mbarrier.arrive", counted_arrive_roles, window_counted_arrive_roles,
		        { 7, 8 }, 90, arrival },
		    { "mbarrier.arrive", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 7, 8 }, 90, sink_arrival },
		    { "mbarrier.arrive_drop", counted_arrive_roles, window_counted_arrive_roles,
		        { 7, 8 }, 90, arrival },
		    { "mbarrier.arrive_drop", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 7, 8 }, 90, sink_arrival },
		    { "mbarrier.arrive.expect_tx", counted_arrive_roles,
		        window_counted_arrive_roles, { 8, 0 }, 90, arrival },
		    { "mbarrier.arrive.expect_tx", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 8, 0 }, 90, sink_arrival },
		    { "mbarrier.arrive_drop.expect_tx", counted_arrive_roles,
		        window_counted_arrive_roles, { 8, 0 }, 90, arrival },
		    { "mbarrier.arrive_drop.expect_tx", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 8, 0 }, 90, sink_arrival },
		    { "mbarrier.expect_tx", init_roles, window_init_roles, { 8, 0 }, 90,
		        transaction },
		    { "mbarrier.complete_tx", init_roles, window_init_roles, { 8, 0 }, 90,
		        transaction },
		    // PTX 9.4: multicast has a mandatory 32-bit CTA mask after any count.
		    { "mbarrier.arrive", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 9, 4 }, 100, multicast },
		    { "mbarrier.arrive_drop", sink_counted_arrive_roles,
		        window_sink_counted_arrive_roles, { 9, 4 }, 100, multicast },
		    { "mbarrier.arrive", multicast_counted_roles, window_multicast_counted_roles,
		        { 9, 4 }, 100, multicast },
		    { "mbarrier.arrive_drop", multicast_counted_roles,
		        window_multicast_counted_roles, { 9, 4 }, 100, multicast },
		    { "mbarrier.arrive.expect_tx", multicast_counted_roles,
		        window_multicast_counted_roles, { 9, 4 }, 100, multicast },
		    { "mbarrier.arrive_drop.expect_tx", multicast_counted_roles,
		        window_multicast_counted_roles, { 9, 4 }, 100, multicast },
		};
		constexpr std::size_t shape_count = std::size( shapes );

		enum shape_index : std::size_t
		{
			init_shape,
			invalidate_shape,
			arrive_shape,
			no_complete_shape = arrive_shape + 2,
			wait_shape = arrive_shape + 8,
			counted_shape = wait_shape + 6,
			expect_tx_shape = counted_shape + 4,
			transaction_shape = expect_tx_shape + 4,
			multicast_shape = transaction_shape + 2,
		};

		// The synchronization scope is independent of the barrier's address space.
		constexpr bool legal( shape_kind kind, std::size_t order, std::size_t space )
		{
			switch ( kind )
			{
			case plain:
				return order == implied_order && space != cluster_space;
			case arrival:
			case waiting:
				return space != cluster_space;
			case sink_arrival:
				return true;
			case multicast:
				return space == 0 || space == cluster_space;
			case no_complete:
				return order <= 1 && space != cluster_space;
			case transaction:
				return order == implied_order || order >= 3;
			}
			return false;
		}

		constexpr std::size_t rule_slots = shape_count * order_count * space_count;
		constexpr std::size_t no_rule = rule_slots;

		constexpr auto rule_indices = []
		{
			std::array<std::size_t, rule_slots> result{};
			std::size_t next = 0;
			for ( std::size_t index = 0; index < shape_count; ++index )
			{
				for ( std::size_t order = 0; order < order_count; ++order )
				{
					for ( std::size_t space = 0; space < space_count; ++space )
					{
						const auto slot
						    = ( index * order_count + order ) * space_count
						    + space;
						result[ slot ]
						    = legal( shapes[ index ].kind, order, space )
						    ? next++
						    : no_rule;
					}
				}
			}
			return result;
		}();

		constexpr std::size_t rule_count = []
		{
			std::size_t count = 0;
			for ( const auto index : rule_indices )
			{
				count += index != no_rule ? 1 : 0;
			}
			return count;
		}();

		constexpr std::size_t pending_count_rule = rule_count;

		constexpr auto names = []
		{
			std::array<std::array<char, 87>, rule_count> result{};
			for ( std::size_t slot = 0; slot < rule_slots; ++slot )
			{
				if ( rule_indices[ slot ] == no_rule )
				{
					continue;
				}
				const auto space = slot % space_count;
				const auto order = slot / space_count % order_count;
				const auto& source = shapes[ slot / space_count / order_count ];
				const auto orders
				    = source.kind == waiting ? acquire_orders : release_orders;
				auto& text = result[ rule_indices[ slot ] ];
				std::size_t length = 0;
				const std::string_view suffix
				    = source.kind == multicast ? ".multicast::cluster::32b" : "";
				for ( const auto part :
				    { source.name, orders[ order ], space_names[ space ], suffix } )
				{
					for ( const char character : part )
					{
						text[ length++ ] = character;
					}
				}
			}
			return result;
		}();

		constexpr auto rules = []
		{
			std::array<instruction_rule, rule_count + 1> result{};
			for ( std::size_t slot = 0; slot < rule_slots; ++slot )
			{
				const auto index = rule_indices[ slot ];
				if ( index == no_rule )
				{
					continue;
				}
				const auto space = slot % space_count;
				const auto order = slot / space_count % order_count;
				const auto& source = shapes[ slot / space_count / order_count ];
				auto& rule = result[ index ];
				rule.mnemonic = std::string_view( names[ index ].data() );
				rule.types = bit64;
				rule.roles
				    = space == 0 ? source.generic_roles : source.window_roles;
				// `::cta` needs PTX 7.8, `::cluster` and `.sem.scope` PTX 8.0, `.relaxed`
				// PTX 8.6; `::cluster`, `.cluster` scope and `.relaxed` need sm_90.
				auto version = source.version;
				const auto raise = [ &version ]( isa_version minimum )
				{
					if ( version < minimum )
					{
						version = minimum;
					}
				};
				if ( space == 2 )
				{
					raise( { 7, 8 } );
				}
				if ( space == cluster_space || order != implied_order )
				{
					raise( { 8, 0 } );
				}
				if ( order >= 3 )
				{
					raise( { 8, 6 } );
				}
				rule.version = version;
				rule.architecture = source.architecture;
				if ( source.kind == multicast )
				{
					rule.targets = multicast_targets;
					rule.doc_derived = true;
				}
				else if ( space == cluster_space || order >= 2 )
				{
					rule.architecture = 90;
				}
			}
			// PTX ISA 9.7.15.16.20 (mbarrier.pending_count): PTX 7.0 and sm_80.
			result[ pending_count_rule ] = {
			    "mbarrier.pending_count", bit64, pending_count_roles, { 7, 0 }, 80 };
			return result;
		}();

		std::size_t space_offset( memory_space space, bool cta_qualifier, bool cluster )
		{
			if ( space == memory_space::generic )
			{
				return 0;
			}
			if ( cluster )
			{
				return cluster_space;
			}
			return cta_qualifier ? 2 : 1;
		}

		// Waits exclude release; arrivals exclude acquire.
		std::optional<std::size_t> order_offset(
		    shape_kind kind, const barrier_order& value )
		{
			const std::size_t scope = value.scope == barrier_scope::cluster ? 1 : 0;
			switch ( value.semantics )
			{
			case barrier_semantics::implied:
				return implied_order;
			case barrier_semantics::relaxed:
				return 3 + scope;
			case barrier_semantics::release:
				if ( kind == waiting || kind == transaction )
				{
					return std::nullopt;
				}
				return 1 + scope;
			case barrier_semantics::acquire:
				if ( kind != waiting )
				{
					return std::nullopt;
				}
				return 1 + scope;
			}
			return std::nullopt;
		}

		// Preserve generic vs. window operand roles on invalid combinations so
		// lower() can diagnose the qualifier.
		const instruction_rule* rule_for( std::size_t shape, const barrier_order& order,
		    memory_space space, bool cta_qualifier, bool cluster )
		{
			const auto offset = order_offset( shapes[ shape ].kind, order );
			const auto space_slot = space_offset( space, cta_qualifier, cluster );
			if ( offset )
			{
				const auto index
				    = rule_indices[ ( shape * order_count + *offset ) * space_count
				        + space_slot ];
				if ( index != no_rule )
				{
					return &rules[ index ];
				}
			}
			for ( std::size_t slot = shape * order_count * space_count;; ++slot )
			{
				const bool generic = slot % space_count == 0;
				if ( rule_indices[ slot ] != no_rule
				    && generic == ( space_slot == 0 ) )
				{
					return &rules[ rule_indices[ slot ] ];
				}
			}
		}

		check_result check_legal( std::size_t shape, const barrier_order& order,
		    memory_space space, bool cta_qualifier, bool cluster,
		    const address_operand& barrier )
		{
			const auto offset = order_offset( shapes[ shape ].kind, order );
			if ( !offset )
			{
				return lift_context::failure(
				    order.span, "unsupported mbarrier memory semantics" );
			}
			const auto slot = ( shape * order_count + *offset ) * space_count
			    + space_offset( space, cta_qualifier, cluster );
			if ( rule_indices[ slot ] == no_rule )
			{
				return lift_context::failure(
				    order.semantics == barrier_semantics::implied ? barrier.span
				                                                  : order.span,
				    "unsupported mbarrier qualifier combination" );
			}
			return {};
		}

		ir::barrier_order lower_order( const barrier_order& value )
		{
			constexpr ir::barrier_semantics semantics[]{ ir::barrier_semantics::implied,
			    ir::barrier_semantics::release, ir::barrier_semantics::acquire,
			    ir::barrier_semantics::relaxed };
			return { semantics[ static_cast<std::size_t>( value.semantics ) ],
			    value.scope == barrier_scope::cluster ? ir::barrier_scope::cluster
			                                          : ir::barrier_scope::cta };
		}

		// Counts lie in 1..2^20-1 (PTX ISA 9.7.15.16.3, Table 43, .layout::v0).
		check_result check_count( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			if ( literal != nullptr
			    && ( literal->value == 0 || literal->value > maximum_count ) )
			{
				return lift_context::failure(
				    value.span, "mbarrier count must be in the range 1..1048575" );
			}
			return {};
		}

		// The tx-count stays within +-(2^20-1) (Table 43); a single expect-tx or complete-tx
		// therefore moves it by at most 2^20-1.
		check_result check_transaction_count( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			if ( literal != nullptr && literal->value > maximum_count )
			{
				return lift_context::failure( value.span,
				    "mbarrier tx-count must be in the range 0..1048575" );
			}
			return {};
		}

		std::size_t arrive_shape_of( const mbarrier_arrive& value )
		{
			const std::size_t sink = value.state ? 0 : 1;
			const std::size_t drop = value.drop ? 1 : 0;
			if ( value.cta_mask )
			{
				return multicast_shape
				    + ( value.expect_tx   ? 4
				            : value.count ? 2
				                          : 0 )
				    + drop;
			}
			if ( value.expect_tx )
			{
				return expect_tx_shape + 2 * drop + sink;
			}
			if ( value.no_complete )
			{
				return no_complete_shape + 4 * drop + sink;
			}
			if ( value.count )
			{
				return counted_shape + 2 * drop + sink;
			}
			return arrive_shape + 4 * drop + sink;
		}

		std::size_t wait_shape_of( const mbarrier_test_wait& value )
		{
			return value.blocking ? wait_shape + 2 + ( value.parity ? 2 : 0 )
			        + ( value.time_hint ? 1 : 0 )
			                      : wait_shape + ( value.parity ? 1 : 0 );
		}
	}

	std::span<const instruction_rule> mbarrier_rules()
	{
		return rules;
	}

	instruction_view describe( const mbarrier_init& value )
	{
		instruction_view view{
		    rule_for( init_shape, {}, value.space, value.cta_qualifier, false ),
		    { value.type }, 1, {} };
		std::size_t count = 0;
		if ( value.space == memory_space::generic )
		{
			view.operands[ count++ ] = &value.barrier;
		}
		view.operands[ count ] = &value.count;
		return view;
	}

	lower_result lower( lift_context& context, const mbarrier_init& operation )
	{
		if ( auto checked = check_count( operation.count ); !checked )
		{
			return std::unexpected( checked.error() );
		}
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		return ir::mbarrier_init{ lower_space( operation.space ), *barrier,
		    context.read_operand( operation.count, 32 ) };
	}

	instruction_view describe( const mbarrier_invalidate& value )
	{
		instruction_view view{
		    rule_for( invalidate_shape, {}, value.space, value.cta_qualifier, false ),
		    { value.type }, 1, {} };
		if ( value.space == memory_space::generic )
		{
			view.operands[ 0 ] = &value.barrier;
		}
		return view;
	}

	lower_result lower( lift_context& context, const mbarrier_invalidate& operation )
	{
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		return ir::mbarrier_invalidate{ lower_space( operation.space ), *barrier };
	}

	instruction_view describe( const mbarrier_arrive& value )
	{
		instruction_view view{ rule_for( arrive_shape_of( value ), value.order, value.space,
		                           value.cta_qualifier, value.cluster_space ),
		    { value.type }, 1, {} };
		std::size_t count = 0;
		if ( value.state && !value.cta_mask )
		{
			view.operands[ count++ ] = &*value.state;
		}
		if ( value.space == memory_space::generic )
		{
			view.operands[ count++ ] = &value.barrier;
		}
		if ( value.count )
		{
			view.operands[ count++ ] = &*value.count;
		}
		if ( value.cta_mask )
		{
			view.operands[ count ] = &*value.cta_mask;
		}
		return view;
	}

	lower_result lower( lift_context& context, const mbarrier_arrive& operation )
	{
		if ( operation.cta_mask && operation.state )
		{
			return lift_context::failure(
			    operation.state->span, "a multicast arrival requires the sink '_'" );
		}
		// PTX ISA 9.7.15.16.16: an arrival on a .shared::cluster mbarrier returns no state.
		if ( operation.cluster_space && operation.state )
		{
			return lift_context::failure( operation.state->span,
			    "an arrive-on of a .shared::cluster mbarrier requires the sink '_'" );
		}
		if ( auto checked
		    = check_legal( arrive_shape_of( operation ), operation.order, operation.space,
		        operation.cta_qualifier, operation.cluster_space, operation.barrier );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		if ( operation.count )
		{
			auto checked = operation.expect_tx
			    ? check_transaction_count( *operation.count )
			    : check_count( *operation.count );
			if ( !checked )
			{
				return std::unexpected( checked.error() );
			}
		}
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		std::optional<ir::expression_id> count;
		if ( operation.count )
		{
			count = context.read_operand( *operation.count, 32 );
		}
		std::optional<ir::variable_id> state;
		if ( operation.state )
		{
			state = ir::variable_id{ operation.state->id.index };
		}
		std::optional<ir::expression_id> mask;
		if ( operation.cta_mask )
		{
			mask = context.read_operand( *operation.cta_mask, 32 );
		}
		return ir::mbarrier_arrive{ state, lower_space( operation.space ), *barrier,
		    operation.drop, operation.no_complete, operation.expect_tx,
		    operation.cluster_space, lower_order( operation.order ), count, mask };
	}

	instruction_view describe( const mbarrier_transaction& value )
	{
		instruction_view view{
		    rule_for( transaction_shape + ( value.complete ? 1 : 0 ), value.order,
		        value.space, value.cta_qualifier, value.cluster_space ),
		    { value.type }, 1, {} };
		std::size_t count = 0;
		if ( value.space == memory_space::generic )
		{
			view.operands[ count++ ] = &value.barrier;
		}
		view.operands[ count ] = &value.count;
		return view;
	}

	lower_result lower( lift_context& context, const mbarrier_transaction& operation )
	{
		if ( auto checked = check_legal( transaction_shape + ( operation.complete ? 1 : 0 ),
		         operation.order, operation.space, operation.cta_qualifier,
		         operation.cluster_space, operation.barrier );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		if ( auto checked = check_transaction_count( operation.count ); !checked )
		{
			return std::unexpected( checked.error() );
		}
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		return ir::mbarrier_transaction{ lower_space( operation.space ), *barrier,
		    operation.complete, operation.cluster_space, lower_order( operation.order ),
		    context.read_operand( operation.count, 32 ) };
	}

	instruction_view describe( const mbarrier_test_wait& value )
	{
		instruction_view view{ rule_for( wait_shape_of( value ), value.order, value.space,
		                           value.cta_qualifier, false ),
		    { value.type }, 1, { &value.destination } };
		std::size_t count = 1;
		if ( value.space == memory_space::generic )
		{
			view.operands[ count++ ] = &value.barrier;
		}
		view.operands[ count++ ] = &value.phase;
		if ( value.time_hint )
		{
			view.operands[ count ] = &*value.time_hint;
		}
		return view;
	}

	lower_result lower( lift_context& context, const mbarrier_test_wait& operation )
	{
		if ( auto checked = check_legal( wait_shape_of( operation ), operation.order,
		         operation.space, operation.cta_qualifier, false, operation.barrier );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		const auto phase
		    = context.read_operand( operation.phase, operation.parity ? 32 : 64 );
		std::optional<ir::expression_id> time_hint;
		if ( operation.time_hint )
		{
			time_hint = context.read_operand( *operation.time_hint, 32 );
		}
		const auto complete = context.append( ir::width::b1,
		    ir::mbarrier_test_wait{ lower_space( operation.space ), *barrier, phase,
		        operation.parity, operation.blocking, lower_order( operation.order ),
		        time_hint } );
		return lift_context::assign( operation.destination.id, complete );
	}

	instruction_view describe( const mbarrier_pending_count& value )
	{
		return { &rules[ pending_count_rule ], { value.type }, 1,
		    { &value.destination, &value.state } };
	}

	lower_result lower( lift_context& context, const mbarrier_pending_count& operation )
	{
		const auto count = context.append( ir::width::b32,
		    ir::mbarrier_pending_count{ context.read_operand( operation.state, 64 ) } );
		return lift_context::assign( operation.destination.id, count );
	}
}
