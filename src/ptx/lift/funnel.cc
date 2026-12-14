#include "families.hh"

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr type_set bit32{ class_bit( type_class::bit ), 32, 32 };
		constexpr operand_role funnel_roles[]{ exact, exact, exact, shift_amount };

		// PTX ISA 9.7.9.7: shf dates to PTX 3.1 and requires sm_32.
		constexpr instruction_rule rules[]{
		    { "shf.l.clamp", bit32, funnel_roles, { 3, 1 }, 32 },
		    { "shf.l.wrap", bit32, funnel_roles, { 3, 1 }, 32 },
		    { "shf.r.clamp", bit32, funnel_roles, { 3, 1 }, 32 },
		    { "shf.r.wrap", bit32, funnel_roles, { 3, 1 }, 32 },
		};
	}

	std::span<const instruction_rule> funnel_rules()
	{
		return rules;
	}

	instruction_view describe( const funnel_shift& value )
	{
		const auto left = value.direction == funnel_direction::left;
		return { &rules[ ( left ? 0 : 2 ) + ( value.clamp ? 0 : 1 ) ], { value.type }, 1,
		    { &value.destination, &value.low, &value.high, &value.shift } };
	}

	lower_result lower( lift_context& context, const funnel_shift& operation )
	{
		const auto low = context.read_operand( operation.low, 32 );
		const auto high = context.read_operand( operation.high, 32 );
		// Immediate shifts keep their low 32 bits, as ptxas does.
		const auto shift = context.read_operand( operation.shift, 32 );
		const auto direction = operation.direction == funnel_direction::left
		    ? ir::funnel_direction::left
		    : ir::funnel_direction::right;
		return lift_context::assign( operation.destination.id,
		    context.append( ir::width::b32,
		        ir::funnel_shift{ low, high, shift, direction, operation.clamp } ) );
	}
}
