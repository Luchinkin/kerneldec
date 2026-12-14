#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr type_set words{ type_sets::integer_classes, 32, 32 };
		constexpr operand_role binary_roles[]{ exact, exact, exact };
		constexpr operand_role ternary_roles[]{ exact, exact, exact, exact };
		constexpr isa_version scalar_version{ 2, 0 };
		constexpr isa_version simd_version{ 3, 0 };

		// PTX ISA 9.7.20: scalar rows come in pairs, without and with operand c
		// (secondary operation or merge).
		constexpr instruction_rule rules[]{
		    { "vadd", words, binary_roles, scalar_version, 20 },
		    { "vadd", words, ternary_roles, scalar_version, 20 },
		    { "vsub", words, binary_roles, scalar_version, 20 },
		    { "vsub", words, ternary_roles, scalar_version, 20 },
		    { "vabsdiff", words, binary_roles, scalar_version, 20 },
		    { "vabsdiff", words, ternary_roles, scalar_version, 20 },
		    { "vmin", words, binary_roles, scalar_version, 20 },
		    { "vmin", words, ternary_roles, scalar_version, 20 },
		    { "vmax", words, binary_roles, scalar_version, 20 },
		    { "vmax", words, ternary_roles, scalar_version, 20 },
		    { "vshl", words, binary_roles, scalar_version, 20 },
		    { "vshl", words, ternary_roles, scalar_version, 20 },
		    { "vshr", words, binary_roles, scalar_version, 20 },
		    { "vshr", words, ternary_roles, scalar_version, 20 },
		    { "vset", words, binary_roles, scalar_version, 20 },
		    { "vset", words, ternary_roles, scalar_version, 20 },
		    { "vmad", words, ternary_roles, scalar_version, 20 },
		    { "vadd2", words, ternary_roles, simd_version, 30 },
		    { "vsub2", words, ternary_roles, simd_version, 30 },
		    { "vavrg2", words, ternary_roles, simd_version, 30 },
		    { "vabsdiff2", words, ternary_roles, simd_version, 30 },
		    { "vmin2", words, ternary_roles, simd_version, 30 },
		    { "vmax2", words, ternary_roles, simd_version, 30 },
		    { "vset2", words, ternary_roles, simd_version, 30 },
		    { "vadd4", words, ternary_roles, simd_version, 30 },
		    { "vsub4", words, ternary_roles, simd_version, 30 },
		    { "vavrg4", words, ternary_roles, simd_version, 30 },
		    { "vabsdiff4", words, ternary_roles, simd_version, 30 },
		    { "vmin4", words, ternary_roles, simd_version, 30 },
		    { "vmax4", words, ternary_roles, simd_version, 30 },
		    { "vset4", words, ternary_roles, simd_version, 30 },
		};

		constexpr std::size_t multiply_add_row = 16;
		constexpr std::size_t simd_base = 17;
		static_assert( std::size( rules ) == simd_base + 14 );

		unsigned simd_row( video_operation operation )
		{
			switch ( operation )
			{
			case video_operation::add:
				return 0;
			case video_operation::subtract:
				return 1;
			case video_operation::average:
				return 2;
			case video_operation::absolute_difference:
				return 3;
			case video_operation::minimum:
				return 4;
			case video_operation::maximum:
				return 5;
			case video_operation::compare:
				return 6;
			case video_operation::shift_left:
			case video_operation::shift_right:
				break;
			}
			std::unreachable();
		}

		ir::comparison relation_of( comparison relation )
		{
			switch ( relation )
			{
			case comparison::eq:
				return ir::comparison::eq;
			case comparison::ne:
				return ir::comparison::ne;
			case comparison::lt:
				return ir::comparison::slt;
			case comparison::le:
				return ir::comparison::sle;
			case comparison::gt:
				return ir::comparison::sgt;
			case comparison::ge:
				return ir::comparison::sge;
			default:
				break;
			}
			std::unreachable();
		}

		// The `__byte_perm` selector gathering each result lane's source lane of {b, a}.
		std::uint16_t byte_selector(
		    const std::array<std::uint8_t, 4>& lanes, std::uint8_t count )
		{
			const unsigned width = 4u / count;
			unsigned result = 0;
			for ( unsigned lane = 0; lane < count; ++lane )
			{
				for ( unsigned byte = 0; byte < width; ++byte )
				{
					result |= ( lanes[ lane ] * width + byte )
					    << ( 4u * ( lane * width + byte ) );
				}
			}
			return static_cast<std::uint16_t>( result );
		}
	}

	std::span<const instruction_rule> video_rules()
	{
		return rules;
	}

	instruction_view describe( const video_scalar& value )
	{
		const auto row
		    = static_cast<unsigned>( value.operation ) * 2u + ( value.addend ? 1u : 0u );
		instruction_view view{ &rules[ row ], {}, 0,
		    { &value.destination, &value.left.value, &value.right.value } };
		if ( value.addend )
		{
			view.operands[ 3 ] = &value.addend->value;
		}
		if ( value.operation == video_operation::compare )
		{
			view.types = { value.left_type, value.right_type };
			view.type_count = 2;
		}
		else
		{
			view.types = { value.destination_type, value.left_type, value.right_type };
			view.type_count = 3;
		}
		return view;
	}

	instruction_view describe( const video_multiply_add& value )
	{
		return { &rules[ multiply_add_row ],
		    { value.destination_type, value.left_type, value.right_type }, 3,
		    { &value.destination, &value.left.value, &value.right.value,
		        &value.addend.value } };
	}

	instruction_view describe( const video_simd& value )
	{
		const auto row
		    = simd_base + ( value.lanes == 4 ? 7u : 0u ) + simd_row( value.operation );
		instruction_view view{ &rules[ row ], {}, 0,
		    { &value.destination, &value.left, &value.right, &value.addend } };
		if ( value.operation == video_operation::compare )
		{
			view.types = { value.left_type, value.right_type };
			view.type_count = 2;
		}
		else
		{
			view.types = { value.destination_type, value.left_type, value.right_type };
			view.type_count = 3;
		}
		return view;
	}

	// ISA 9.7.20.1 describes register sources. On sm_120, scalar immediates (including
	// vmad) behave like registers loaded with the low 32 bits, before sign extension.
	lower_result lower( lift_context& context, const video_scalar& operation )
	{
		ir::video_scalar node{};
		node.operation = static_cast<ir::video_operation>( operation.operation );
		node.left_signed = is_signed( operation.left_type );
		node.right_signed = is_signed( operation.right_type );
		// Hardware: vset's secondary min/max compares signed when `atype` is signed, although
		// PTX ISA 9.7.20.1.4 calls the comparison result unsigned.
		node.destination_signed = operation.operation == video_operation::compare
		    ? node.left_signed
		    : is_signed( operation.destination_type );
		if ( operation.operation == video_operation::compare )
		{
			node.relation = relation_of( operation.relation );
		}
		node.saturate = operation.saturate;
		node.clamp_shift = operation.clamp_shift;
		node.destination_part = static_cast<ir::video_part>( operation.destination_part );
		node.left_part = static_cast<ir::video_part>( operation.left.part );
		node.right_part = static_cast<ir::video_part>( operation.right.part );
		node.secondary = static_cast<ir::video_secondary>( operation.secondary );
		node.left = context.read_operand( operation.left.value, 32 );
		node.right = context.read_operand( operation.right.value, 32 );
		if ( operation.addend )
		{
			node.addend = context.read_operand( operation.addend->value, 32 );
		}
		return lift_context::assign(
		    operation.destination.id, context.append( ir::width::b32, node ) );
	}

	lower_result lower( lift_context& context, const video_multiply_add& operation )
	{
		ir::video_multiply_add node{};
		// Hardware sign-extends whole-word `a` and `b` even when their type is `.u32`.
		node.left_signed
		    = is_signed( operation.left_type ) || operation.left.part == video_part::word;
		node.right_signed
		    = is_signed( operation.right_type ) || operation.right.part == video_part::word;
		node.left_part = static_cast<ir::video_part>( operation.left.part );
		node.right_part = static_cast<ir::video_part>( operation.right.part );
		node.negate_product = operation.left.negated != operation.right.negated;
		node.negate_addend = operation.addend.negated;
		node.plus_one = operation.plus_one;
		node.shift = operation.scale == video_scale::shift7 ? 7
		    : operation.scale == video_scale::shift15       ? 15
		                                                    : 0;
		node.saturate = operation.saturate;
		node.signed_result = is_signed( operation.left_type )
		    || is_signed( operation.right_type ) || node.negate_product
		    || node.negate_addend;
		node.left = context.read_operand( operation.left.value, 32 );
		node.right = context.read_operand( operation.right.value, 32 );
		node.addend = context.read_operand( operation.addend.value, 32 );
		return lift_context::assign(
		    operation.destination.id, context.append( ir::width::b32, node ) );
	}

	lower_result lower( lift_context& context, const video_simd& operation )
	{
		ir::video_simd node{};
		node.operation = static_cast<ir::video_operation>( operation.operation );
		if ( operation.operation == video_operation::compare )
		{
			node.relation = relation_of( operation.relation );
		}
		node.lanes = operation.lanes;
		node.destination_signed = is_signed( operation.destination_type );
		node.left_signed = is_signed( operation.left_type );
		node.right_signed = is_signed( operation.right_type );
		node.saturate = operation.saturate;
		node.accumulate = operation.accumulate;
		node.mask = operation.mask;
		node.left_select = byte_selector( operation.left_lanes, operation.lanes );
		node.right_select = byte_selector( operation.right_lanes, operation.lanes );
		node.left = context.read_register( operation.left.id );
		node.right = context.read_register( operation.right.id );
		node.addend = context.read_register( operation.addend.id );
		return lift_context::assign(
		    operation.destination.id, context.append( ir::width::b32, node ) );
	}
}
