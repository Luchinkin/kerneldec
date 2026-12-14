#include "families.hh"
#include "memory.hh"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto word = shift_amount;

		constexpr operand_role barrier_roles[]{ word };
		constexpr operand_role counted_barrier_roles[]{ word, word };
		constexpr operand_role mask_roles[]{ word };
		constexpr operand_role sleep_roles[]{ exact };
		constexpr operand_role shuffle_roles[]{ exact, exact, word, word, word };
		constexpr operand_role shuffle_in_range_roles[]{
		    exact, predicate, exact, word, word, word };
		constexpr operand_role vote_roles[]{ predicate, predicate, word };
		constexpr operand_role ballot_roles[]{ exact, predicate, word };
		constexpr operand_role active_mask_roles[]{ exact };
		constexpr operand_role reduce_roles[]{ exact, exact, word };
		constexpr operand_role match_roles[]{ word, exact, word };
		constexpr operand_role match_all_roles[]{ word, predicate, exact, word };
		constexpr operand_role match_predicate_roles[]{ predicate, exact, word };
		constexpr operand_role count_reduce_roles[]{ exact, word, predicate };
		constexpr operand_role counted_count_reduce_roles[]{ exact, word, word, predicate };
		constexpr operand_role predicate_reduce_roles[]{ predicate, word, predicate };
		constexpr operand_role counted_predicate_reduce_roles[]{
		    predicate, word, word, predicate };
		constexpr operand_role elect_roles[]{ exact, predicate, word };
		constexpr operand_role elect_predicate_roles[]{ predicate, word };
		constexpr operand_role immediate_roles[]{ word };
		constexpr operand_role layout_roles[]{ predicate, address };
		constexpr operand_role window_layout_roles[]{ predicate };

		constexpr type_set bit32{ class_bit( type_class::bit ), 32, 32 };
		constexpr type_set match_types{ class_bit( type_class::bit ), 32, 64 };
		constexpr type_set integer32{ type_sets::integer_classes, 32, 32 };
		constexpr type_set unsigned32{ class_bit( type_class::unsigned_integer ), 32, 32 };
		constexpr type_set predicates{ class_bit( type_class::predicate ), 1, 1 };
		constexpr type_set float32{ class_bit( type_class::floating_point ), 32, 32 };
		constexpr type_set bit64{ class_bit( type_class::bit ), 64, 64 };

		// PTX ISA 9.7.21.5 (setmaxnreg): sm_90a, sm_100a, sm_101a (sm_110a), sm_120a, and from
		// PTX 8.8 the sm_100f, sm_101f (sm_110f), sm_120f and sm_110f families.
		constexpr std::string_view register_limit_targets[]{
		    "sm_90a", "sm_100f", "sm_101f", "sm_110f", "sm_120f" };
		// PTX ISA 9.7.15.13 (redux.sync): .f32, .abs and .NaN need sm_100a, and from PTX 8.8
		// sm_100f or a later target of its family.
		constexpr std::string_view float_reduce_targets[]{ "sm_100f" };

		constexpr scalar_type u32{ type_class::unsigned_integer, 32 };
		constexpr scalar_type b32{ type_class::bit, 32 };

		enum rule_index : std::size_t
		{
			bar_immediate,
			bar_register,
			bar_counted,
			bar_cta_immediate,
			bar_cta_register,
			bar_cta_counted,
			barrier_first,
			membar_first = barrier_first + 8,
			fence_first = membar_first + 3,
			warp_sync_rule = fence_first + 9,
			exit_rule,
			trap_rule,
			breakpoint_rule,
			nanosleep_rule,
			shuffle_first,
			vote_first = shuffle_first + 8,
			active_mask_rule = vote_first + 4,
			reduce_first,
			match_any_rule = reduce_first + 6,
			match_all_rule,
			match_all_mask_rule,
			match_all_predicate_rule,
			arrive_first,
			barrier_reduce_first = arrive_first + 6,
			elect_rule = barrier_reduce_first + 24,
			elect_predicate_rule,
			grid_launch_rule,
			grid_wait_rule,
			ordered_fence_first,
			special_fence_first = ordered_fence_first + 8,
			unaligned_reduce_first = special_fence_first + 18,
			float_reduce_first = unaligned_reduce_first + 12,
			pmevent_rule = float_reduce_first + 8,
			pmevent_mask_rule,
			register_limit_first,
			layout_first = register_limit_first + 2,
			rule_count = layout_first + 4,
		};

		// PTX ISA 9.7.15.1: only bar.sync with an immediate ID and no thread count
		// dates to PTX 1.0. Register operands and counts require PTX 2.0 and sm_20.
		constexpr instruction_rule rules[]{
		    { "bar.sync", {}, barrier_roles },
		    { "bar.sync", {}, barrier_roles, { 2, 0 }, 20 },
		    { "bar.sync", {}, counted_barrier_roles, { 2, 0 }, 20 },
		    { "bar.cta.sync", {}, barrier_roles, { 7, 8 } },
		    { "bar.cta.sync", {}, barrier_roles, { 7, 8 }, 20 },
		    { "bar.cta.sync", {}, counted_barrier_roles, { 7, 8 }, 20 },
		    { "barrier.sync", {}, barrier_roles, { 6, 0 }, 30 },
		    { "barrier.sync", {}, counted_barrier_roles, { 6, 0 }, 30 },
		    { "barrier.sync.aligned", {}, barrier_roles, { 6, 0 }, 30 },
		    { "barrier.sync.aligned", {}, counted_barrier_roles, { 6, 0 }, 30 },
		    { "barrier.cta.sync", {}, barrier_roles, { 7, 8 }, 30 },
		    { "barrier.cta.sync", {}, counted_barrier_roles, { 7, 8 }, 30 },
		    { "barrier.cta.sync.aligned", {}, barrier_roles, { 7, 8 }, 30 },
		    { "barrier.cta.sync.aligned", {}, counted_barrier_roles, { 7, 8 }, 30 },
		    { "membar.cta", {}, {}, { 1, 4 } },
		    { "membar.gl", {}, {}, { 1, 4 } },
		    { "membar.sys", {}, {}, { 2, 0 }, 20 },
		    { "fence.sc.cta", {}, {}, { 6, 0 }, 70 },
		    { "fence.sc.gpu", {}, {}, { 6, 0 }, 70 },
		    { "fence.sc.sys", {}, {}, { 6, 0 }, 70 },
		    { "fence.acq_rel.cta", {}, {}, { 6, 0 }, 70 },
		    { "fence.acq_rel.gpu", {}, {}, { 6, 0 }, 70 },
		    { "fence.acq_rel.sys", {}, {}, { 6, 0 }, 70 },
		    { "fence.cta", {}, {}, { 6, 0 }, 70 },
		    { "fence.gpu", {}, {}, { 6, 0 }, 70 },
		    { "fence.sys", {}, {}, { 6, 0 }, 70 },
		    { "bar.warp.sync", {}, mask_roles, { 6, 0 }, 30 },
		    { "exit", {}, {} },
		    { "trap", {}, {} },
		    { "brkpt", {}, {}, { 1, 0 }, 11 },
		    { "nanosleep", unsigned32, sleep_roles, { 6, 3 }, 70 },
		    { "shfl.sync.up", bit32, shuffle_roles, { 6, 0 }, 30 },
		    { "shfl.sync.down", bit32, shuffle_roles, { 6, 0 }, 30 },
		    { "shfl.sync.bfly", bit32, shuffle_roles, { 6, 0 }, 30 },
		    { "shfl.sync.idx", bit32, shuffle_roles, { 6, 0 }, 30 },
		    { "shfl.sync.up", bit32, shuffle_in_range_roles, { 6, 0 }, 30 },
		    { "shfl.sync.down", bit32, shuffle_in_range_roles, { 6, 0 }, 30 },
		    { "shfl.sync.bfly", bit32, shuffle_in_range_roles, { 6, 0 }, 30 },
		    { "shfl.sync.idx", bit32, shuffle_in_range_roles, { 6, 0 }, 30 },
		    { "vote.sync.all", predicates, vote_roles, { 6, 0 }, 30 },
		    { "vote.sync.any", predicates, vote_roles, { 6, 0 }, 30 },
		    { "vote.sync.uni", predicates, vote_roles, { 6, 0 }, 30 },
		    { "vote.sync.ballot", bit32, ballot_roles, { 6, 0 }, 30 },
		    { "activemask", bit32, active_mask_roles, { 6, 2 }, 30 },
		    { "redux.sync.add", integer32, reduce_roles, { 7, 0 }, 80 },
		    { "redux.sync.min", integer32, reduce_roles, { 7, 0 }, 80 },
		    { "redux.sync.max", integer32, reduce_roles, { 7, 0 }, 80 },
		    { "redux.sync.and", bit32, reduce_roles, { 7, 0 }, 80 },
		    { "redux.sync.or", bit32, reduce_roles, { 7, 0 }, 80 },
		    { "redux.sync.xor", bit32, reduce_roles, { 7, 0 }, 80 },
		    { "match.any.sync", match_types, match_roles, { 6, 0 }, 70 },
		    { "match.all.sync", match_types, match_all_roles, { 6, 0 }, 70 },
		    { "match.all.sync", match_types, match_roles, { 6, 0 }, 70 },
		    { "match.all.sync", match_types, match_predicate_roles, { 6, 0 }, 70 },
		    { "bar.arrive", {}, counted_barrier_roles, { 2, 0 }, 20 },
		    { "bar.cta.arrive", {}, counted_barrier_roles, { 7, 8 }, 20 },
		    { "barrier.arrive", {}, counted_barrier_roles, { 6, 0 }, 30 },
		    { "barrier.arrive.aligned", {}, counted_barrier_roles, { 6, 0 }, 30 },
		    { "barrier.cta.arrive", {}, counted_barrier_roles, { 7, 8 }, 30 },
		    { "barrier.cta.arrive.aligned", {}, counted_barrier_roles, { 7, 8 }, 30 },
		    { "bar.red.popc", unsigned32, count_reduce_roles, { 2, 0 }, 20 },
		    { "bar.red.popc", unsigned32, counted_count_reduce_roles, { 2, 0 }, 20 },
		    { "bar.red.and", predicates, predicate_reduce_roles, { 2, 0 }, 20 },
		    { "bar.red.and", predicates, counted_predicate_reduce_roles, { 2, 0 }, 20 },
		    { "bar.red.or", predicates, predicate_reduce_roles, { 2, 0 }, 20 },
		    { "bar.red.or", predicates, counted_predicate_reduce_roles, { 2, 0 }, 20 },
		    { "bar.cta.red.popc", unsigned32, count_reduce_roles, { 7, 8 }, 20 },
		    { "bar.cta.red.popc", unsigned32, counted_count_reduce_roles, { 7, 8 }, 20 },
		    { "bar.cta.red.and", predicates, predicate_reduce_roles, { 7, 8 }, 20 },
		    { "bar.cta.red.and", predicates, counted_predicate_reduce_roles, { 7, 8 }, 20 },
		    { "bar.cta.red.or", predicates, predicate_reduce_roles, { 7, 8 }, 20 },
		    { "bar.cta.red.or", predicates, counted_predicate_reduce_roles, { 7, 8 }, 20 },
		    { "barrier.red.popc.aligned", unsigned32, count_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.popc.aligned", unsigned32, counted_count_reduce_roles, { 6, 0 },
		        30 },
		    { "barrier.red.and.aligned", predicates, predicate_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.and.aligned", predicates, counted_predicate_reduce_roles,
		        { 6, 0 }, 30 },
		    { "barrier.red.or.aligned", predicates, predicate_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.or.aligned", predicates, counted_predicate_reduce_roles,
		        { 6, 0 }, 30 },
		    { "barrier.cta.red.popc.aligned", unsigned32, count_reduce_roles, { 7, 8 },
		        30 },
		    { "barrier.cta.red.popc.aligned", unsigned32, counted_count_reduce_roles,
		        { 7, 8 }, 30 },
		    { "barrier.cta.red.and.aligned", predicates, predicate_reduce_roles, { 7, 8 },
		        30 },
		    { "barrier.cta.red.and.aligned", predicates, counted_predicate_reduce_roles,
		        { 7, 8 }, 30 },
		    { "barrier.cta.red.or.aligned", predicates, predicate_reduce_roles, { 7, 8 },
		        30 },
		    { "barrier.cta.red.or.aligned", predicates, counted_predicate_reduce_roles,
		        { 7, 8 }, 30 },
		    { "elect.sync", {}, elect_roles, { 8, 0 }, 90 },
		    { "elect.sync", {}, elect_predicate_roles, { 8, 0 }, 90 },
		    { "griddepcontrol.launch_dependents", {}, {}, { 7, 8 }, 90 },
		    { "griddepcontrol.wait", {}, {}, { 7, 8 }, 90 },
		    { "fence.acquire.cta", {}, {}, { 8, 6 }, 90 },
		    { "fence.acquire.cluster", {}, {}, { 8, 6 }, 90 },
		    { "fence.acquire.gpu", {}, {}, { 8, 6 }, 90 },
		    { "fence.acquire.sys", {}, {}, { 8, 6 }, 90 },
		    { "fence.release.cta", {}, {}, { 8, 6 }, 90 },
		    { "fence.release.cluster", {}, {}, { 8, 6 }, 90 },
		    { "fence.release.gpu", {}, {}, { 8, 6 }, 90 },
		    { "fence.release.sys", {}, {}, { 8, 6 }, 90 },
		    { "fence.proxy.alias", {}, {}, { 7, 5 }, 70 },
		    { "fence.proxy.alias.acquire.sys", {}, {}, { 9, 4 }, 90 },
		    { "fence.proxy.alias.release.sys", {}, {}, { 9, 4 }, 90 },
		    { "membar.proxy.alias", {}, {}, { 7, 5 }, 60 },
		    { "membar.proxy.async", {}, {}, { 8, 0 }, 90 },
		    { "fence.mbarrier_init.release.cluster", {}, {}, { 8, 0 }, 90 },
		    { "fence.acquire.sync_restrict::shared::cluster.cluster", {}, {}, { 8, 6 },
		        90 },
		    { "fence.release.sync_restrict::shared::cta.cluster", {}, {}, { 8, 6 }, 90 },
		    { "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster",
		        {}, {}, { 8, 6 }, 90 },
		    { "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster", {},
		        {}, { 8, 6 }, 90 },
		    { "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read."
		      "cluster",
		        {}, {}, { 9, 4 }, 90 },
		    { "fence.proxy.generic::fabric.alias.acquire.sys", {}, {}, { 9, 3 }, 100 },
		    { "fence.proxy.generic::fabric.alias.release.sys", {}, {}, { 9, 3 }, 100 },
		    { "fence.proxy.fabric::generic.alias.acquire.sys", {}, {}, { 9, 3 }, 100 },
		    { "fence.proxy.fabric::generic.alias.release.sys", {}, {}, { 9, 3 }, 100 },
		    { "fence.proxy.fabric::fabric.alias.acquire.sys", {}, {}, { 9, 3 }, 100 },
		    { "fence.proxy.fabric::fabric.alias.release.sys", {}, {}, { 9, 3 }, 100 },
		    { "fence.alias.sync_restrict::read.release.sys", {}, {}, { 9, 5 }, 90 },
		    { "barrier.red.popc", unsigned32, count_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.popc", unsigned32, counted_count_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.and", predicates, predicate_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.and", predicates, counted_predicate_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.or", predicates, predicate_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.red.or", predicates, counted_predicate_reduce_roles, { 6, 0 }, 30 },
		    { "barrier.cta.red.popc", unsigned32, count_reduce_roles, { 7, 8 }, 30 },
		    { "barrier.cta.red.popc", unsigned32, counted_count_reduce_roles, { 7, 8 },
		        30 },
		    { "barrier.cta.red.and", predicates, predicate_reduce_roles, { 7, 8 }, 30 },
		    { "barrier.cta.red.and", predicates, counted_predicate_reduce_roles, { 7, 8 },
		        30 },
		    { "barrier.cta.red.or", predicates, predicate_reduce_roles, { 7, 8 }, 30 },
		    { "barrier.cta.red.or", predicates, counted_predicate_reduce_roles, { 7, 8 },
		        30 },
		    // Doc-derived: sm_100f is not runnable on the test GPU.
		    { "redux.sync.min", float32, reduce_roles, { 8, 6 }, 100, float_reduce_targets,
		        true },
		    { "redux.sync.min.abs", float32, reduce_roles, { 8, 6 }, 100,
		        float_reduce_targets, true },
		    { "redux.sync.min.NaN", float32, reduce_roles, { 8, 6 }, 100,
		        float_reduce_targets, true },
		    { "redux.sync.min.abs.NaN", float32, reduce_roles, { 8, 6 }, 100,
		        float_reduce_targets, true },
		    { "redux.sync.max", float32, reduce_roles, { 8, 6 }, 100, float_reduce_targets,
		        true },
		    { "redux.sync.max.abs", float32, reduce_roles, { 8, 6 }, 100,
		        float_reduce_targets, true },
		    { "redux.sync.max.NaN", float32, reduce_roles, { 8, 6 }, 100,
		        float_reduce_targets, true },
		    { "redux.sync.max.abs.NaN", float32, reduce_roles, { 8, 6 }, 100,
		        float_reduce_targets, true },
		    { "pmevent", {}, immediate_roles, { 1, 4 } },
		    { "pmevent.mask", {}, immediate_roles, { 3, 0 }, 20 },
		    { "setmaxnreg.inc.sync.aligned", unsigned32, immediate_roles, { 8, 0 }, 90,
		        register_limit_targets },
		    { "setmaxnreg.dec.sync.aligned", unsigned32, immediate_roles, { 8, 0 }, 90,
		        register_limit_targets },
		    { "mbarrier.check_layout.layout::v0", bit64, layout_roles, { 9, 3 }, 90 },
		    { "mbarrier.check_layout.layout::v0.shared::cta", bit64, window_layout_roles,
		        { 9, 3 }, 90 },
		    { "mbarrier.check_layout.layout::v1", bit64, layout_roles, { 9, 3 }, 90 },
		    { "mbarrier.check_layout.layout::v1.shared::cta", bit64, window_layout_roles,
		        { 9, 3 }, 90 },
		};
		static_assert( std::size( rules ) == rule_count );

		std::size_t barrier_row( const barrier_sync& value )
		{
			const bool counted = value.thread_count.has_value();
			if ( value.spelling == barrier_spelling::bar )
			{
				const std::size_t first
				    = value.cta ? bar_cta_immediate : bar_immediate;
				if ( counted )
				{
					return first + 2;
				}
				return first
				    + ( std::holds_alternative<register_id>( value.barrier.value )
				            ? 1
				            : 0 );
			}
			return barrier_first
			    + 2 * ( ( value.cta ? 2 : 0 ) + ( value.aligned ? 1 : 0 ) )
			    + ( counted ? 1 : 0 );
		}

		std::size_t fence_row( const memory_fence& value )
		{
			const auto scope = static_cast<std::size_t>( value.scope );
			if ( value.semantics == fence_semantics::membar )
			{
				return membar_first + scope;
			}
			if ( value.semantics == fence_semantics::acquire
			    || value.semantics == fence_semantics::release )
			{
				// Rows are ordered .cta, .cluster, .gpu, .sys.
				const std::size_t ordered = value.scope == fence_scope::cluster ? 1
				    : value.scope == fence_scope::cta                           ? 0
				                                      : scope + 1;
				return ordered_fence_first
				    + ( value.semantics == fence_semantics::release ? 4 : 0 )
				    + ordered;
			}
			return fence_first + 3 * ( static_cast<std::size_t>( value.semantics ) - 1 )
			    + scope;
		}

		std::size_t match_row( const match_sync& value )
		{
			if ( !value.all )
			{
				return match_any_rule;
			}
			if ( !value.predicate )
			{
				return match_all_mask_rule;
			}
			return value.destination ? match_all_rule : match_all_predicate_rule;
		}

		std::optional<std::uint32_t> literal_word( const operand& value )
		{
			if ( const auto* literal = std::get_if<immediate>( &value.value ) )
			{
				return static_cast<std::uint32_t>( literal->value );
			}
			return std::nullopt;
		}

		ir::variable_id variable( const register_operand& value )
		{
			return { value.id.index };
		}

		std::optional<ir::variable_id> variable(
		    const std::optional<register_operand>& value )
		{
			if ( !value )
			{
				return std::nullopt;
			}
			return variable( *value );
		}

		bool float_reduction( const reduce_sync& value )
		{
			return value.type.kind == type_class::floating_point || value.absolute
			    || value.nan;
		}

		ir::warp_reduction reduction( const reduce_sync& value )
		{
			const bool signed_operands = is_signed( value.type );
			const bool floating = float_reduction( value );
			switch ( value.operation )
			{
			case warp_reduction::add:
				return ir::warp_reduction::add;
			case warp_reduction::minimum:
				if ( floating )
				{
					return ir::warp_reduction::float_minimum;
				}
				return signed_operands ? ir::warp_reduction::signed_minimum
				                       : ir::warp_reduction::unsigned_minimum;
			case warp_reduction::maximum:
				if ( floating )
				{
					return ir::warp_reduction::float_maximum;
				}
				return signed_operands ? ir::warp_reduction::signed_maximum
				                       : ir::warp_reduction::unsigned_maximum;
			case warp_reduction::bitwise_and:
				return ir::warp_reduction::bitwise_and;
			case warp_reduction::bitwise_or:
				return ir::warp_reduction::bitwise_or;
			case warp_reduction::bitwise_xor:
				return ir::warp_reduction::bitwise_xor;
			}
			std::unreachable();
		}
	}

	std::span<const instruction_rule> warp_rules()
	{
		return rules;
	}

	instruction_view describe( const barrier_sync& value )
	{
		instruction_view view{
		    &rules[ barrier_row( value ) ], { u32 }, 0, { &value.barrier } };
		if ( value.thread_count )
		{
			view.operands[ 1 ] = &*value.thread_count;
		}
		return view;
	}

	lower_result lower( lift_context& context, const barrier_sync& operation )
	{
		if ( const auto id = literal_word( operation.barrier ); id && *id > 15 )
		{
			return lift_context::failure(
			    operation.barrier.span, "barrier number must be in the range 0..15" );
		}
		std::optional<ir::expression_id> count;
		if ( operation.thread_count )
		{
			if ( const auto threads = literal_word( *operation.thread_count );
			    threads && *threads % 32 != 0 )
			{
				return lift_context::failure( operation.thread_count->span,
				    "barrier thread count must be a multiple of the warp size" );
			}
			count = context.read_operand( *operation.thread_count, 32 );
		}
		return ir::barrier{
		    context.read_operand( operation.barrier, 32 ), count, operation.aligned };
	}

	instruction_view describe( const warp_sync& value )
	{
		return { &rules[ warp_sync_rule ], { u32 }, 0, { &value.member_mask } };
	}

	lower_result lower( lift_context& context, const warp_sync& operation )
	{
		return ir::warp_barrier{ context.read_operand( operation.member_mask, 32 ) };
	}

	instruction_view describe( const memory_fence& value )
	{
		return { &rules[ fence_row( value ) ], {}, 0, {} };
	}

	lower_result lower( lift_context&, const memory_fence& operation )
	{
		// PTX ISA 9.7.15.4: membar is fence.sc on sm_70 and newer, and an unqualified fence
		// is fence.acq_rel.
		ir::fence_order order{};
		switch ( operation.semantics )
		{
		case fence_semantics::membar:
		case fence_semantics::sequentially_consistent:
			order = ir::fence_order::sequentially_consistent;
			break;
		case fence_semantics::acquire_release:
		case fence_semantics::unqualified:
			order = ir::fence_order::acquire_release;
			break;
		case fence_semantics::acquire:
			order = ir::fence_order::acquire;
			break;
		case fence_semantics::release:
			order = ir::fence_order::release;
			break;
		}
		switch ( operation.scope )
		{
		case fence_scope::cta:
			return ir::memory_fence{ order, ir::fence_scope::block };
		case fence_scope::gpu:
			return ir::memory_fence{ order, ir::fence_scope::device };
		case fence_scope::system:
			return ir::memory_fence{ order, ir::fence_scope::system };
		case fence_scope::cluster:
			return ir::memory_fence{ order, ir::fence_scope::cluster };
		}
		std::unreachable();
	}

	instruction_view describe( const exit_thread& )
	{
		return { &rules[ exit_rule ], {}, 0, {} };
	}

	lower_result lower( lift_context&, const exit_thread& )
	{
		// Every lifted function is an entry, where exit and ret both end the thread.
		return ir::return_statement{};
	}

	instruction_view describe( const trap& )
	{
		return { &rules[ trap_rule ], {}, 0, {} };
	}

	lower_result lower( lift_context&, const trap& )
	{
		return ir::trap{ ir::trap_kind::abort };
	}

	instruction_view describe( const breakpoint& )
	{
		return { &rules[ breakpoint_rule ], {}, 0, {} };
	}

	lower_result lower( lift_context&, const breakpoint& )
	{
		return ir::trap{ ir::trap_kind::breakpoint };
	}

	instruction_view describe( const nanosleep& value )
	{
		return { &rules[ nanosleep_rule ], { value.type }, 1, { &value.duration } };
	}

	lower_result lower( lift_context& context, const nanosleep& operation )
	{
		return ir::sleep{ context.read_operand( operation.duration, 32 ) };
	}

	instruction_view describe( const shuffle& value )
	{
		const auto mode = static_cast<std::size_t>( value.mode );
		if ( value.in_range )
		{
			return { &rules[ shuffle_first + 4 + mode ], { value.type }, 1,
			    { &value.destination, &*value.in_range, &value.value, &value.lane,
			        &value.control, &value.member_mask } };
		}
		return { &rules[ shuffle_first + mode ], { value.type }, 1,
		    { &value.destination, &value.value, &value.lane, &value.control,
		        &value.member_mask } };
	}

	lower_result lower( lift_context& context, const shuffle& operation )
	{
		const auto value = context.read_operand( operation.value, b32 );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		ir::shuffle_mode mode{};
		switch ( operation.mode )
		{
		case shuffle_mode::up:
			mode = ir::shuffle_mode::up;
			break;
		case shuffle_mode::down:
			mode = ir::shuffle_mode::down;
			break;
		case shuffle_mode::butterfly:
			mode = ir::shuffle_mode::butterfly;
			break;
		case shuffle_mode::index:
			mode = ir::shuffle_mode::index;
			break;
		}
		return ir::warp_shuffle{ mode, variable( operation.destination ),
		    variable( operation.in_range ), *value,
		    context.read_operand( operation.lane, 32 ),
		    context.read_operand( operation.control, 32 ),
		    context.read_operand( operation.member_mask, 32 ) };
	}

	instruction_view describe( const vote& value )
	{
		return { &rules[ vote_first + static_cast<std::size_t>( value.mode ) ],
		    { value.type }, 1,
		    { &value.destination, &value.predicate, &value.member_mask } };
	}

	lower_result lower( lift_context& context, const vote& operation )
	{
		auto source = context.read_register( operation.predicate.id );
		if ( operation.negated )
		{
			source = context.append( ir::width::b1, ir::bitwise_not{ source } );
		}
		ir::vote_mode mode{};
		switch ( operation.mode )
		{
		case vote_mode::all:
			mode = ir::vote_mode::all;
			break;
		case vote_mode::any:
			mode = ir::vote_mode::any;
			break;
		case vote_mode::uniform:
			mode = ir::vote_mode::uniform;
			break;
		case vote_mode::ballot:
			mode = ir::vote_mode::ballot;
			break;
		}
		return ir::warp_vote{ mode, variable( operation.destination ), source,
		    context.read_operand( operation.member_mask, 32 ) };
	}

	instruction_view describe( const active_mask& value )
	{
		return { &rules[ active_mask_rule ], { value.type }, 1, { &value.destination } };
	}

	lower_result lower( lift_context&, const active_mask& operation )
	{
		return ir::active_mask{ variable( operation.destination ) };
	}

	instruction_view describe( const reduce_sync& value )
	{
		// Float rows: min, min.abs, min.NaN, min.abs.NaN, then the same for max. Other
		// operations have no float row, so .f32 reports against their integer row.
		const bool extremum = value.operation == warp_reduction::minimum
		    || value.operation == warp_reduction::maximum;
		const std::size_t row = extremum && float_reduction( value )
		    ? float_reduce_first + ( value.operation == warp_reduction::maximum ? 4 : 0 )
		        + ( value.absolute ? 1 : 0 ) + ( value.nan ? 2 : 0 )
		    : reduce_first + static_cast<std::size_t>( value.operation );
		return { &rules[ row ], { value.type }, 1,
		    { &value.destination, &value.value, &value.member_mask } };
	}

	lower_result lower( lift_context& context, const reduce_sync& operation )
	{
		const auto value = context.read_operand( operation.value, operation.type );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		return ir::warp_reduce{ reduction( operation ), variable( operation.destination ),
		    *value, context.read_operand( operation.member_mask, 32 ), operation.absolute,
		    operation.nan };
	}

	instruction_view describe( const special_fence& value )
	{
		return { &rules[ special_fence_first + static_cast<std::size_t>( value.kind ) ], {},
		    0, {} };
	}

	lower_result lower( lift_context&, const special_fence& operation )
	{
		// ir::special_fence_kind lists the same fences in the same order.
		return ir::special_fence{ static_cast<ir::special_fence_kind>( operation.kind ) };
	}

	instruction_view describe( const performance_event& value )
	{
		return { &rules[ value.mask ? pmevent_mask_rule : pmevent_rule ], {}, 0,
		    { &value.value } };
	}

	// PTX ISA 9.7.21.3: the operand is an immediate event index in 0..15 or a 16-bit event
	// mask.
	lower_result lower( lift_context&, const performance_event& operation )
	{
		const auto* literal = std::get_if<immediate>( &operation.value.value );
		if ( !literal )
		{
			return lift_context::failure(
			    operation.value.span, "pmevent requires an immediate operand" );
		}
		if ( literal->value > ( operation.mask ? 0xffffu : 15u ) )
		{
			return lift_context::failure( operation.value.span,
			    operation.mask ? "pmevent mask must be in the range 0..0xffff"
			                   : "pmevent index must be in the range 0..15" );
		}
		return ir::performance_event{
		    operation.mask, static_cast<std::uint32_t>( literal->value ) };
	}

	instruction_view describe( const register_limit& value )
	{
		return { &rules[ register_limit_first + ( value.increase ? 0 : 1 ) ],
		    { value.type }, 1, { &value.count } };
	}

	// PTX ISA 9.7.21.5: the count is an integer constant in 24..256 and a multiple of 8.
	lower_result lower( lift_context&, const register_limit& operation )
	{
		const auto* literal = std::get_if<immediate>( &operation.count.value );
		if ( !literal )
		{
			return lift_context::failure( operation.count.span,
			    "setmaxnreg requires an immediate register count" );
		}
		if ( literal->value < 24 || literal->value > 256 || literal->value % 8 != 0 )
		{
			return lift_context::failure( operation.count.span,
			    "register count must be a multiple of 8 in the range 24..256" );
		}
		return ir::register_limit{
		    operation.increase, static_cast<std::uint32_t>( literal->value ) };
	}

	instruction_view describe( const mbarrier_layout_check& value )
	{
		const std::size_t row = layout_first + ( value.v1 ? 2 : 0 )
		    + ( value.space == memory_space::shared ? 1 : 0 );
		instruction_view view{ &rules[ row ], { value.type }, 1, { &value.destination } };
		if ( value.space == memory_space::generic )
		{
			view.operands[ 1 ] = &value.barrier;
		}
		return view;
	}

	lower_result lower( lift_context& context, const mbarrier_layout_check& operation )
	{
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		return ir::mbarrier_layout_check{ operation.v1, variable( operation.destination ),
		    lower_space( operation.space ), *barrier };
	}

	instruction_view describe( const match_sync& value )
	{
		instruction_view view{ &rules[ match_row( value ) ], { value.type }, 1, {} };
		std::size_t count = 0;
		if ( value.destination )
		{
			view.operands[ count++ ] = &*value.destination;
		}
		if ( value.predicate )
		{
			view.operands[ count++ ] = &*value.predicate;
		}
		view.operands[ count++ ] = &value.value;
		view.operands[ count ] = &value.member_mask;
		return view;
	}

	lower_result lower( lift_context& context, const match_sync& operation )
	{
		const auto value = context.read_operand( operation.value, operation.type );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		return ir::warp_match{ operation.all, variable( operation.destination ),
		    variable( operation.predicate ), *value,
		    context.read_operand( operation.member_mask, 32 ) };
	}

	instruction_view describe( const barrier_arrive& value )
	{
		const std::size_t row = value.spelling == barrier_spelling::bar
		    ? ( value.cta ? 1 : 0 )
		    : 2 + ( value.cta ? 2 : 0 ) + ( value.aligned ? 1 : 0 );
		return { &rules[ arrive_first + row ], { u32 }, 0,
		    { &value.barrier, &value.thread_count } };
	}

	lower_result lower( lift_context& context, const barrier_arrive& operation )
	{
		// arrive requires an explicit, nonzero multiple of the warp size.
		if ( const auto id = literal_word( operation.barrier ); id && *id > 15 )
		{
			return lift_context::failure(
			    operation.barrier.span, "barrier number must be in the range 0..15" );
		}
		if ( const auto threads = literal_word( operation.thread_count );
		    threads && ( *threads == 0 || *threads % 32 != 0 ) )
		{
			return lift_context::failure( operation.thread_count.span,
			    "barrier thread count must be a non-zero multiple of the warp size" );
		}
		return ir::barrier_arrive{ context.read_operand( operation.barrier, 32 ),
		    context.read_operand( operation.thread_count, 32 ), operation.aligned };
	}

	instruction_view describe( const barrier_reduce& value )
	{
		const std::size_t row
		    = value.spelling == barrier_spelling::barrier && !value.aligned
		    ? unaligned_reduce_first + ( value.cta ? 6 : 0 )
		        + static_cast<std::size_t>( value.operation ) * 2
		        + ( value.thread_count ? 1 : 0 )
		    : barrier_reduce_first
		        + ( value.spelling == barrier_spelling::bar ? ( value.cta ? 1 : 0 )
		                                                    : ( value.cta ? 3 : 2 ) )
		            * 6
		        + static_cast<std::size_t>( value.operation ) * 2
		        + ( value.thread_count ? 1 : 0 );
		instruction_view view{
		    &rules[ row ], { value.type }, 1, { &value.destination, &value.barrier } };
		std::size_t count = 2;
		if ( value.thread_count )
		{
			view.operands[ count++ ] = &*value.thread_count;
		}
		view.operands[ count ] = &value.predicate;
		return view;
	}

	lower_result lower( lift_context& context, const barrier_reduce& operation )
	{
		const auto id = literal_word( operation.barrier );
		if ( id && *id > 15 )
		{
			return lift_context::failure(
			    operation.barrier.span, "barrier number must be in the range 0..15" );
		}
		if ( operation.thread_count )
		{
			if ( const auto threads = literal_word( *operation.thread_count );
			    threads && *threads % 32 != 0 )
			{
				return lift_context::failure( operation.thread_count->span,
				    "barrier thread count must be a multiple of the warp size" );
			}
		}
		ir::barrier_reduction reduction{};
		switch ( operation.operation )
		{
		case barrier_reduction::population_count:
			reduction = ir::barrier_reduction::population_count;
			break;
		case barrier_reduction::all:
			reduction = ir::barrier_reduction::all;
			break;
		case barrier_reduction::any:
			reduction = ir::barrier_reduction::any;
			break;
		}
		const auto predicate = context.read_register( operation.predicate.id );
		// __syncthreads_count/and/or are the aligned CTA-wide reductions on barrier 0; every
		// other barrier, thread count or unaligned form keeps its own instruction.
		if ( operation.aligned && id == 0u && !operation.thread_count )
		{
			const auto source = operation.negated
			    ? context.append( ir::width::b1, ir::bitwise_not{ predicate } )
			    : predicate;
			return ir::barrier_reduce{
			    reduction, variable( operation.destination ), source, std::nullopt };
		}
		std::optional<ir::expression_id> count;
		if ( operation.thread_count )
		{
			count = context.read_operand( *operation.thread_count, 32 );
		}
		return ir::barrier_reduce{ reduction, variable( operation.destination ), predicate,
		    ir::barrier_reduce_spelling{ operation.spelling == barrier_spelling::barrier,
		        operation.cta, operation.aligned, operation.negated,
		        context.read_operand( operation.barrier, 32 ), count } };
	}

	instruction_view describe( const elect_sync& value )
	{
		if ( value.destination )
		{
			return { &rules[ elect_rule ], { u32 }, 0,
			    { &*value.destination, &value.elected, &value.member_mask } };
		}
		return { &rules[ elect_predicate_rule ], { u32 }, 0,
		    { &value.elected, &value.member_mask } };
	}

	lower_result lower( lift_context& context, const elect_sync& operation )
	{
		return ir::warp_elect{ variable( operation.destination ),
		    variable( operation.elected ),
		    context.read_operand( operation.member_mask, 32 ) };
	}

	instruction_view describe( const grid_dependency_control& value )
	{
		return { &rules[ value.wait ? grid_wait_rule : grid_launch_rule ], {}, 0, {} };
	}

	lower_result lower( lift_context&, const grid_dependency_control& operation )
	{
		return ir::grid_dependency{ operation.wait };
	}
}
