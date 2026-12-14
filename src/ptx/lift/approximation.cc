#include "families.hh"

#include <cstddef>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role unary_roles[]{ exact, exact };

		constexpr type_set double_type{ class_bit( type_class::floating_point ), 64, 64 };
		constexpr type_set single_type{ class_bit( type_class::floating_point ), 32, 32 };
		constexpr type_set half_type{ class_bit( type_class::floating_point ), 16, 16 };
		constexpr type_set half_pair_type{ class_bit( type_class::half_pair ), 32, 32 };
		constexpr type_set brain_type{ class_bit( type_class::brain_float ), 16, 16 };
		constexpr type_set brain_pair_type{
		    class_bit( type_class::brain_float_pair ), 32, 32 };

		// PTX ISA 9.7.3.14-17 and 9.7.4.10. Explicit .approx on sqrt dates to PTX 1.4.
		constexpr instruction_rule rules[]{
		    { "rcp.approx.ftz", double_type, unary_roles, { 2, 1 }, 20 },
		    { "rsqrt.approx.ftz", double_type, unary_roles, { 4, 0 }, 20 },
		    { "sqrt.approx", single_type, unary_roles, { 1, 4 } },
		    { "sqrt.approx.ftz", single_type, unary_roles, { 1, 4 } },
		    { "ex2.approx", half_type, unary_roles, { 7, 0 }, 75 },
		    { "ex2.approx", half_pair_type, unary_roles, { 7, 0 }, 75 },
		    { "ex2.approx.ftz", brain_type, unary_roles, { 7, 8 }, 90 },
		    { "ex2.approx.ftz", brain_pair_type, unary_roles, { 7, 8 }, 90 },
		};

		bool is_pair( scalar_type type )
		{
			return type.kind == type_class::half_pair
			    || type.kind == type_class::brain_float_pair;
		}

		std::size_t rule_index( const hardware_approximation& value )
		{
			switch ( value.function )
			{
			case approximation_function::reciprocal:
				return 0;
			case approximation_function::reciprocal_square_root:
				return 1;
			case approximation_function::square_root:
				return value.flush_subnormals ? 3 : 2;
			case approximation_function::base2_exponential:
				break;
			}
			return ( value.flush_subnormals ? 6 : 4 )
			    + ( is_pair( value.type ) ? 1 : 0 );
		}
	}

	std::span<const instruction_rule> approximation_rules()
	{
		return rules;
	}

	instruction_view describe( const hardware_approximation& value )
	{
		return { &rules[ rule_index( value ) ], { value.type }, 1,
		    { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const hardware_approximation& operation )
	{
		const auto source = context.read_operand( operation.source, operation.type );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		return ir::hardware_approximation{
		    static_cast<ir::approximation_kind>( rule_index( operation ) ),
		    { operation.destination.id.index }, *source };
	}
}
