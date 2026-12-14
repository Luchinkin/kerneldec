#include "families.hh"

#include <utility>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role branch_roles[]{ label };
		constexpr operand_role indexed_roles[]{ exact };

		// `.uni` asserts a non-divergent branch or return, a performance hint; a plain
		// goto/return is exact. brx.idx (PTX 6.0, sm_30) takes a .u32 index.
		constexpr instruction_rule rules[]{
		    { "bra", {}, branch_roles },
		    { "bra.uni", {}, branch_roles },
		    { "ret", {}, {} },
		    { "ret.uni", {}, {} },
		    { "brx.idx", {}, indexed_roles, { 6, 0 }, 30 },
		    { "brx.idx.uni", {}, indexed_roles, { 6, 0 }, 30 },
		};
	}

	std::span<const instruction_rule> control_rules()
	{
		return rules;
	}

	instruction_view describe( const branch& value )
	{
		return { &rules[ value.uniform ? 1 : 0 ], {}, 0, { &value.target } };
	}

	instruction_view describe( const return_instruction& value )
	{
		return { &rules[ value.uniform ? 3 : 2 ], {}, 0, {} };
	}

	instruction_view describe( const indexed_branch& value )
	{
		return { &rules[ value.uniform ? 5 : 4 ],
		    { scalar_type{ type_class::unsigned_integer, 32 } }, 0, { &value.index } };
	}

	lower_result lower( lift_context&, const branch& operation )
	{
		return ir::branch{ { operation.target.id.index } };
	}

	lower_result lower( lift_context&, const return_instruction& )
	{
		return ir::return_statement{};
	}

	// PTX leaves an out-of-range index undefined; falling through is a refinement.
	lower_result lower( lift_context& context, const indexed_branch& operation )
	{
		const auto& lists = context.scope().branch_targets;
		if ( operation.table >= lists.size() )
		{
			return lift_context::failure(
			    operation.table_span, "branch target list ID is out of range" );
		}
		std::vector<ir::label_id> targets;
		targets.reserve( lists[ operation.table ].labels.size() );
		for ( const auto& target : lists[ operation.table ].labels )
		{
			if ( target.id.index >= context.scope().labels.size() )
			{
				return lift_context::failure(
				    target.span, "label ID is out of range" );
			}
			targets.push_back( { target.id.index } );
		}
		return ir::indexed_branch{
		    context.read_register( operation.index.id ), std::move( targets ) };
	}
}
