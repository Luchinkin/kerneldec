#include "families.hh"

#include <array>
#include <cstddef>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		// PTX ISA 9.7.4: .f16/.f16x2 operands are .f16/.f16x2 or same-size bit registers;
		// .bf16/.bf16x2 require .b16/.b32 registers.
		constexpr type_set binary16_types{
		    class_bit( type_class::floating_point ) | class_bit( type_class::half_pair ),
		    16, 32 };
		constexpr type_set bfloat16_types{ class_bit( type_class::brain_float )
		        | class_bit( type_class::brain_float_pair ),
		    16, 32 };

		constexpr operand_role unary_roles[]{ exact, exact };
		constexpr operand_role binary_roles[]{ exact, exact, exact };
		constexpr operand_role fused_roles[]{ exact, exact, exact, exact };

		constexpr isa_version ptx42{ 4, 2 };
		constexpr isa_version ptx60{ 6, 0 };
		constexpr isa_version ptx65{ 6, 5 };
		constexpr isa_version ptx70{ 7, 0 };
		constexpr isa_version ptx72{ 7, 2 };
		constexpr isa_version ptx78{ 7, 8 };
		constexpr isa_version ptx81{ 8, 1 };

		// add/sub/mul: plain, .ftz, .sat, .ftz.sat on .f16{x2} (PTX 4.2, sm_53), then
		// .bf16{x2} (PTX 7.8, sm_90). .rn is the default rounding and needs no row.
		constexpr std::size_t arithmetic_offset = 0;
		constexpr std::size_t arithmetic_rows = 5;
		// fma.rn: {.ftz}{.sat} and {.ftz}.relu on .f16{x2}, {.relu} on .bf16{x2}; .relu
		// needs PTX 7.0 and sm_80 (PTX ISA 9.7.4.4); .oob{.relu} on both formats needs
		// PTX 8.1 and sm_90.
		constexpr std::size_t fused_offset = arithmetic_offset + 3 * arithmetic_rows;
		constexpr std::size_t fused_rows = 12;
		// neg/abs: {.ftz} on .f16{x2}, then .bf16{x2} (PTX 7.0, sm_80).
		constexpr std::size_t sign_offset = fused_offset + fused_rows;
		constexpr std::size_t sign_rows = 3;
		// min/max: {.ftz}{.NaN}{.xorsign.abs} on .f16{x2}, {.NaN}{.xorsign.abs} on .bf16{x2};
		// PTX 7.0 and sm_80, .xorsign.abs PTX 7.2 and sm_86.
		constexpr std::size_t extremum_offset = sign_offset + 2 * sign_rows;
		constexpr std::size_t extremum_rows = 12;
		// tanh.approx: .f16{x2} PTX 7.0 and sm_75, .bf16{x2} PTX 7.8 and sm_90.
		constexpr std::size_t tangent_offset = extremum_offset + 2 * extremum_rows;
		constexpr std::size_t rule_count = tangent_offset + 2;

		constexpr std::array<instruction_rule, rule_count> rules{
		    instruction_rule{ "add", binary16_types, binary_roles, ptx42, 53 },
		    { "add.ftz", binary16_types, binary_roles, ptx42, 53 },
		    { "add.sat", binary16_types, binary_roles, ptx42, 53 },
		    { "add.ftz.sat", binary16_types, binary_roles, ptx42, 53 },
		    { "add", bfloat16_types, binary_roles, ptx78, 90 },
		    { "sub", binary16_types, binary_roles, ptx42, 53 },
		    { "sub.ftz", binary16_types, binary_roles, ptx42, 53 },
		    { "sub.sat", binary16_types, binary_roles, ptx42, 53 },
		    { "sub.ftz.sat", binary16_types, binary_roles, ptx42, 53 },
		    { "sub", bfloat16_types, binary_roles, ptx78, 90 },
		    { "mul", binary16_types, binary_roles, ptx42, 53 },
		    { "mul.ftz", binary16_types, binary_roles, ptx42, 53 },
		    { "mul.sat", binary16_types, binary_roles, ptx42, 53 },
		    { "mul.ftz.sat", binary16_types, binary_roles, ptx42, 53 },
		    { "mul", bfloat16_types, binary_roles, ptx78, 90 },
		    { "fma.rn", binary16_types, fused_roles, ptx42, 53 },
		    { "fma.rn.ftz", binary16_types, fused_roles, ptx42, 53 },
		    { "fma.rn.sat", binary16_types, fused_roles, ptx42, 53 },
		    { "fma.rn.ftz.sat", binary16_types, fused_roles, ptx42, 53 },
		    { "fma.rn.relu", binary16_types, fused_roles, ptx70, 80 },
		    { "fma.rn.ftz.relu", binary16_types, fused_roles, ptx70, 80 },
		    { "fma.rn", bfloat16_types, fused_roles, ptx70, 80 },
		    { "fma.rn.relu", bfloat16_types, fused_roles, ptx70, 80 },
		    { "fma.rn.oob", binary16_types, fused_roles, ptx81, 90 },
		    { "fma.rn.oob.relu", binary16_types, fused_roles, ptx81, 90 },
		    { "fma.rn.oob", bfloat16_types, fused_roles, ptx81, 90 },
		    { "fma.rn.oob.relu", bfloat16_types, fused_roles, ptx81, 90 },
		    { "neg", binary16_types, unary_roles, ptx60, 53 },
		    { "neg.ftz", binary16_types, unary_roles, ptx60, 53 },
		    { "neg", bfloat16_types, unary_roles, ptx70, 80 },
		    { "abs", binary16_types, unary_roles, ptx65, 53 },
		    { "abs.ftz", binary16_types, unary_roles, ptx65, 53 },
		    { "abs", bfloat16_types, unary_roles, ptx70, 80 },
		    { "min", binary16_types, binary_roles, ptx70, 80 },
		    { "min.ftz", binary16_types, binary_roles, ptx70, 80 },
		    { "min.NaN", binary16_types, binary_roles, ptx70, 80 },
		    { "min.ftz.NaN", binary16_types, binary_roles, ptx70, 80 },
		    { "min.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "min.ftz.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "min.NaN.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "min.ftz.NaN.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "min", bfloat16_types, binary_roles, ptx70, 80 },
		    { "min.NaN", bfloat16_types, binary_roles, ptx70, 80 },
		    { "min.xorsign.abs", bfloat16_types, binary_roles, ptx72, 86 },
		    { "min.NaN.xorsign.abs", bfloat16_types, binary_roles, ptx72, 86 },
		    { "max", binary16_types, binary_roles, ptx70, 80 },
		    { "max.ftz", binary16_types, binary_roles, ptx70, 80 },
		    { "max.NaN", binary16_types, binary_roles, ptx70, 80 },
		    { "max.ftz.NaN", binary16_types, binary_roles, ptx70, 80 },
		    { "max.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "max.ftz.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "max.NaN.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "max.ftz.NaN.xorsign.abs", binary16_types, binary_roles, ptx72, 86 },
		    { "max", bfloat16_types, binary_roles, ptx70, 80 },
		    { "max.NaN", bfloat16_types, binary_roles, ptx70, 80 },
		    { "max.xorsign.abs", bfloat16_types, binary_roles, ptx72, 86 },
		    { "max.NaN.xorsign.abs", bfloat16_types, binary_roles, ptx72, 86 },
		    { "tanh.approx", binary16_types, unary_roles, ptx70, 75 },
		    { "tanh.approx", bfloat16_types, unary_roles, ptx78, 90 },
		};

		bool is_bfloat16( scalar_type type )
		{
			return type.kind == type_class::brain_float
			    || type.kind == type_class::brain_float_pair;
		}

		ir::half_format format_of( scalar_type type )
		{
			return is_bfloat16( type ) ? ir::half_format::bfloat16
			                           : ir::half_format::binary16;
		}

		std::size_t arithmetic_rule( half_binary_operation operation, scalar_type type,
		    const half_modifiers& modifiers )
		{
			const auto base
			    = arithmetic_offset + std::to_underlying( operation ) * arithmetic_rows;
			const auto variant = ( modifiers.flush_subnormals ? 1u : 0u )
			    + ( modifiers.saturate ? 2u : 0u );
			return base + ( variant == 0 && is_bfloat16( type ) ? 4 : variant );
		}

		std::size_t extremum_rule(
		    bool maximum, scalar_type type, const half_modifiers& flags )
		{
			const auto base = extremum_offset + ( maximum ? extremum_rows : 0 );
			const auto nan = flags.propagate_nan ? 1u : 0u;
			const auto xorsign = flags.xor_sign_absolute ? 1u : 0u;
			if ( is_bfloat16( type ) && !flags.flush_subnormals )
			{
				return base + 8 + nan + 2 * xorsign;
			}
			return base + ( flags.flush_subnormals ? 1u : 0u ) + 2 * nan + 4 * xorsign;
		}

		std::size_t fused_rule( scalar_type type, const half_modifiers& flags )
		{
			if ( flags.out_of_bounds )
			{
				return fused_offset + 8 + ( is_bfloat16( type ) ? 2 : 0 )
				    + ( flags.relu ? 1 : 0 );
			}
			if ( is_bfloat16( type ) && !flags.flush_subnormals && !flags.saturate )
			{
				return fused_offset + ( flags.relu ? 7 : 6 );
			}
			const auto flush = flags.flush_subnormals ? 1u : 0u;
			return fused_offset
			    + ( flags.relu ? 4 + flush : flush + ( flags.saturate ? 2 : 0 ) );
		}

		ir::width value_width( scalar_type type )
		{
			return width_of( type.bits );
		}
	}

	std::span<const instruction_rule> half_rules()
	{
		return rules;
	}

	instruction_view describe( const half_binary& value )
	{
		std::size_t rule;
		switch ( value.operation )
		{
		case half_binary_operation::minimum:
		case half_binary_operation::maximum:
			rule = extremum_rule( value.operation == half_binary_operation::maximum,
			    value.type, value.modifiers );
			break;
		default:
			rule = arithmetic_rule( value.operation, value.type, value.modifiers );
			break;
		}
		return { &rules[ rule ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right } };
	}

	instruction_view describe( const half_fused_multiply_add& value )
	{
		return { &rules[ fused_rule( value.type, value.modifiers ) ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	instruction_view describe( const half_unary& value )
	{
		std::size_t rule;
		if ( value.operation == half_unary_operation::hyperbolic_tangent )
		{
			rule = tangent_offset + ( is_bfloat16( value.type ) ? 1 : 0 );
		}
		else
		{
			const auto base = sign_offset
			    + ( value.operation == half_unary_operation::absolute ? sign_rows : 0 );
			rule = base
			    + ( value.modifiers.flush_subnormals ? 1
			            : is_bfloat16( value.type )  ? 2
			                                         : 0 );
		}
		return { &rules[ rule ], { value.type }, 1, { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const half_binary& operation )
	{
		const auto left = context.read_operand( operation.left, operation.type );
		if ( !left )
		{
			return std::unexpected( left.error() );
		}
		const auto right = context.read_operand( operation.right, operation.type );
		if ( !right )
		{
			return std::unexpected( right.error() );
		}
		const auto& flags = operation.modifiers;
		const auto format = format_of( operation.type );
		const auto type = value_width( operation.type );
		ir::expression_id value;
		switch ( operation.operation )
		{
		case half_binary_operation::minimum:
		case half_binary_operation::maximum:
			value = context.append( type,
			    ir::half_extremum{
			        operation.operation == half_binary_operation::maximum, format,
			        flags.flush_subnormals, flags.propagate_nan,
			        flags.xor_sign_absolute, *left, *right } );
			break;
		default:
			value = context.append( type,
			    ir::half_arithmetic{ static_cast<ir::half_operation>(
			                             std::to_underlying( operation.operation ) ),
			        format, flags.flush_subnormals, flags.saturate, *left, *right } );
			break;
		}
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const half_fused_multiply_add& operation )
	{
		const auto left = context.read_operand( operation.left, operation.type );
		if ( !left )
		{
			return std::unexpected( left.error() );
		}
		const auto right = context.read_operand( operation.right, operation.type );
		if ( !right )
		{
			return std::unexpected( right.error() );
		}
		const auto addend = context.read_operand( operation.addend, operation.type );
		if ( !addend )
		{
			return std::unexpected( addend.error() );
		}
		const auto& flags = operation.modifiers;
		return lift_context::assign( operation.destination.id,
		    context.append( value_width( operation.type ),
		        ir::half_fused_multiply_add{ format_of( operation.type ),
		            flags.flush_subnormals, flags.saturate, flags.relu, flags.out_of_bounds,
		            *left, *right, *addend } ) );
	}

	lower_result lower( lift_context& context, const half_unary& operation )
	{
		const auto source = context.read_operand( operation.source, operation.type );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		return lift_context::assign( operation.destination.id,
		    context.append( value_width( operation.type ),
		        ir::half_unary{ static_cast<ir::half_function>(
		                            std::to_underlying( operation.operation ) ),
		            format_of( operation.type ), operation.modifiers.flush_subnormals,
		            *source } ) );
	}
}
