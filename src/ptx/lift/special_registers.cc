#include "families.hh"

#include <string>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role special_roles[]{ exact, special };

		constexpr type_set bits_16{ type_sets::data_classes, 16, 16 };
		constexpr type_set bits_32{ type_sets::data_classes, 32, 32 };
		constexpr type_set bits_64{ type_sets::data_classes, 64, 64 };
		constexpr type_set predicate_type{ class_bit( type_class::predicate ), 1, 1 };

		enum class rule_index : unsigned
		{
			vector,
			vector_legacy,
			lane,
			warp,
			warp_count,
			sm,
			sm_count,
			grid_legacy_16,
			grid_legacy_32,
			grid,
			lane_mask,
			clock,
			clock_high,
			clock64,
			global_timer,
			global_timer_half,
			shared_memory_size,
			environment,
			cluster,
			explicit_cluster,
			performance_monitor,
			performance_monitor_extended,
			performance_monitor64,
			reserved_shared_memory,
			aggregate_shared_memory_size,
			current_graph_exec,
			locality_domain,
		};

		// Versions and targets follow PTX ISA sections 10.1-10.37; types follow each .sreg
		// declaration plus the legacy 16/32-bit reads allowed for %tid, %ntid, %ctaid,
		// %nctaid and %gridid. %pm0-%pm3 need PTX 1.3 and %pm4-%pm7 PTX 3.0 and sm_20.
		constexpr instruction_rule rules[]{
		    { "mov", bits_32, special_roles, { 2, 0 } },
		    { "mov", bits_16, special_roles, { 1, 0 } },
		    { "mov", bits_32, special_roles, { 1, 3 } },
		    { "mov", bits_32, special_roles, { 1, 3 } },
		    { "mov", bits_32, special_roles, { 2, 0 }, 20 },
		    { "mov", bits_32, special_roles, { 1, 3 } },
		    { "mov", bits_32, special_roles, { 2, 0 }, 20 },
		    { "mov", bits_16, special_roles, { 1, 0 } },
		    { "mov", bits_32, special_roles, { 1, 3 } },
		    { "mov", bits_64, special_roles, { 3, 0 } },
		    { "mov", bits_32, special_roles, { 2, 0 }, 20 },
		    { "mov", bits_32, special_roles, { 1, 0 } },
		    { "mov", bits_32, special_roles, { 5, 0 }, 20 },
		    { "mov", bits_64, special_roles, { 2, 0 }, 20 },
		    { "mov", bits_64, special_roles, { 3, 1 }, 30 },
		    { "mov", bits_32, special_roles, { 3, 1 }, 30 },
		    { "mov", bits_32, special_roles, { 4, 1 }, 20 },
		    { "mov", bits_32, special_roles, { 2, 1 } },
		    { "mov", bits_32, special_roles, { 7, 8 }, 90 },
		    { "mov", predicate_type, special_roles, { 7, 8 }, 90 },
		    { "mov", bits_32, special_roles, { 1, 3 } },
		    { "mov", bits_32, special_roles, { 3, 0 }, 20 },
		    { "mov", bits_64, special_roles, { 4, 0 }, 50 },
		    { "mov", bits_32, special_roles, { 7, 6 }, 80 },
		    { "mov", bits_32, special_roles, { 8, 1 }, 90 },
		    { "mov", bits_64, special_roles, { 8, 0 }, 50 },
		    { "mov", bits_32, special_roles, { 9, 5 }, 100 },
		};

		rule_index rule_of( const special_register_operand& source, unsigned bits )
		{
			using enum special_register_kind;
			switch ( source.kind )
			{
			case tid:
			case ntid:
			case ctaid:
			case nctaid:
				return bits == 16 ? rule_index::vector_legacy : rule_index::vector;
			case laneid:
				return rule_index::lane;
			case warpid:
				return rule_index::warp;
			case nwarpid:
				return rule_index::warp_count;
			case smid:
				return rule_index::sm;
			case nsmid:
				return rule_index::sm_count;
			case gridid:
				return bits == 64 ? rule_index::grid
				    : bits == 32  ? rule_index::grid_legacy_32
				                  : rule_index::grid_legacy_16;
			case lanemask_eq:
			case lanemask_le:
			case lanemask_lt:
			case lanemask_ge:
			case lanemask_gt:
				return rule_index::lane_mask;
			case clock:
				return rule_index::clock;
			case clock_hi:
				return rule_index::clock_high;
			case clock64:
				return rule_index::clock64;
			case globaltimer:
				return rule_index::global_timer;
			case globaltimer_lo:
			case globaltimer_hi:
				return rule_index::global_timer_half;
			case dynamic_smem_size:
			case total_smem_size:
				return rule_index::shared_memory_size;
			case envreg:
				return rule_index::environment;
			case clusterid:
			case nclusterid:
			case cluster_ctaid:
			case cluster_nctaid:
			case cluster_ctarank:
			case cluster_nctarank:
				return rule_index::cluster;
			case is_explicit_cluster:
				return rule_index::explicit_cluster;
			case performance_monitor:
				return source.index < 4 ? rule_index::performance_monitor
				                        : rule_index::performance_monitor_extended;
			case performance_monitor64:
				return rule_index::performance_monitor64;
			case reserved_smem_offset_begin:
			case reserved_smem_offset_end:
			case reserved_smem_offset_cap:
			case reserved_smem_offset:
				return rule_index::reserved_shared_memory;
			case aggr_smem_size:
				return rule_index::aggregate_shared_memory_size;
			case current_graph_exec:
				return rule_index::current_graph_exec;
			case locality_domain_id:
			case locality_domain_supplemental_sm:
				return rule_index::locality_domain;
			}
			std::unreachable();
		}

		const instruction_rule& special_rule(
		    const special_register_operand& source, scalar_type type )
		{
			return rules[ std::to_underlying( rule_of( source, type.bits ) ) ];
		}

		ir::builtin builtin_of( special_register_kind kind )
		{
			using enum special_register_kind;
			switch ( kind )
			{
			case tid:
				return ir::builtin::thread_index;
			case ntid:
				return ir::builtin::block_dimension;
			case ctaid:
				return ir::builtin::block_index;
			case nctaid:
				return ir::builtin::grid_dimension;
			case laneid:
				return ir::builtin::lane_index;
			case warpid:
				return ir::builtin::warp_index;
			case nwarpid:
				return ir::builtin::warp_count;
			case smid:
				return ir::builtin::sm_index;
			case nsmid:
				return ir::builtin::sm_count;
			case gridid:
				return ir::builtin::grid_launch;
			case lanemask_eq:
				return ir::builtin::lane_mask_equal;
			case lanemask_le:
				return ir::builtin::lane_mask_less_equal;
			case lanemask_lt:
				return ir::builtin::lane_mask_less;
			case lanemask_ge:
				return ir::builtin::lane_mask_greater_equal;
			case lanemask_gt:
				return ir::builtin::lane_mask_greater;
			case clock:
				return ir::builtin::clock;
			case clock_hi:
				return ir::builtin::clock_high;
			case clock64:
				return ir::builtin::clock64;
			case globaltimer:
				return ir::builtin::global_timer;
			case globaltimer_lo:
				return ir::builtin::global_timer_low;
			case globaltimer_hi:
				return ir::builtin::global_timer_high;
			case dynamic_smem_size:
				return ir::builtin::dynamic_shared_memory_size;
			case total_smem_size:
				return ir::builtin::total_shared_memory_size;
			case envreg:
				return ir::builtin::environment;
			case clusterid:
				return ir::builtin::cluster_index;
			case nclusterid:
				return ir::builtin::cluster_count;
			case cluster_ctaid:
				return ir::builtin::cluster_block_index;
			case cluster_nctaid:
				return ir::builtin::cluster_block_count;
			case cluster_ctarank:
				return ir::builtin::cluster_block_rank;
			case cluster_nctarank:
				return ir::builtin::cluster_block_rank_count;
			case is_explicit_cluster:
				return ir::builtin::explicit_cluster;
			case performance_monitor:
				return ir::builtin::performance_monitor;
			case performance_monitor64:
				return ir::builtin::performance_monitor64;
			case reserved_smem_offset_begin:
				return ir::builtin::reserved_shared_memory_begin;
			case reserved_smem_offset_end:
				return ir::builtin::reserved_shared_memory_end;
			case reserved_smem_offset_cap:
				return ir::builtin::reserved_shared_memory_capacity;
			case reserved_smem_offset:
				return ir::builtin::reserved_shared_memory_offset;
			case aggr_smem_size:
				return ir::builtin::aggregate_shared_memory_size;
			case current_graph_exec:
				return ir::builtin::current_graph_exec;
			case locality_domain_id:
				return ir::builtin::locality_domain;
			case locality_domain_supplemental_sm:
				return ir::builtin::locality_domain_supplemental;
			}
			std::unreachable();
		}

		ir::dimension dimension_of( special_register_component component )
		{
			switch ( component )
			{
			case special_register_component::x:
				return ir::dimension::x;
			case special_register_component::y:
				return ir::dimension::y;
			case special_register_component::z:
				return ir::dimension::z;
			case special_register_component::w:
				break;
			}
			std::unreachable();
		}

		ir::width natural_width( special_register_kind kind )
		{
			using enum special_register_kind;
			if ( kind == is_explicit_cluster )
			{
				return ir::width::b1;
			}
			return kind == gridid || kind == clock64 || kind == globaltimer
			        || kind == performance_monitor64 || kind == current_graph_exec
			    ? ir::width::b64
			    : ir::width::b32;
		}

		ir::expression_id read_checked_source( lift_context& context,
		    const special_register_operand& source, scalar_type type )
		{
			// The fourth component of every .v4 special register is always zero.
			if ( source.component == special_register_component::w )
			{
				return context.constant( type.bits, 0 );
			}
			const auto value = context.append( natural_width( source.kind ),
			    ir::builtin_read{ builtin_of( source.kind ),
			        dimension_of( source.component ), source.index } );
			return context.resize( value, type.bits );
		}
	}

	std::span<const instruction_rule> special_register_rules()
	{
		return rules;
	}

	instruction_view describe( const move_special_register& value )
	{
		return { &special_rule( value.source, value.type ), { value.type }, 1,
		    { &value.destination, &value.source } };
	}

	read_result read_special_source(
	    lift_context& context, const special_register_operand& source, scalar_type type )
	{
		// Vector moves have their own instruction rule, not the scalar source's.
		const auto& rule = special_rule( source, type );
		if ( !rule.types.contains( type ) )
		{
			return lift_context::failure(
			    source.span, "'mov' does not support type ." + type_name( type ) );
		}
		const auto& header = context.program().header;
		if ( isa_version{ header.version_major, header.version_minor } < rule.version )
		{
			return lift_context::failure( source.span,
			    "'mov' requires PTX " + std::to_string( rule.version.major ) + "."
			        + std::to_string( rule.version.minor ) + " or newer" );
		}
		if ( rule.architecture > 10
		    && find_target( header.target )->architecture < rule.architecture )
		{
			return lift_context::failure( source.span,
			    "'mov' requires sm_" + std::to_string( rule.architecture )
			        + " or newer" );
		}
		if ( auto checked = context.check_operand( source, rule.roles[ 1 ], type );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		return read_checked_source( context, source, type );
	}

	lower_result lower( lift_context& context, const move_special_register& operation )
	{
		return lift_context::assign( operation.destination.id,
		    read_checked_source( context, operation.source, operation.type ) );
	}
}
