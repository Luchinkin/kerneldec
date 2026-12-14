#include "families.hh"

#include <cstdint>
#include <initializer_list>
#include <span>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto word = shift_amount;

		constexpr type_set bit_words{ class_bit( type_class::bit ), 32, 64 };
		constexpr type_set integer_words{ type_sets::integer_classes, 32, 64 };
		constexpr type_set bit32{ class_bit( type_class::bit ), 32, 32 };
		constexpr type_set integer32{ type_sets::integer_classes, 32, 32 };

		constexpr operand_role count_roles[]{ word, exact };
		constexpr operand_role unary_roles[]{ exact, exact };
		constexpr operand_role extract_roles[]{ exact, exact, word, word };
		constexpr operand_role insert_roles[]{ exact, exact, exact, word, word };
		constexpr operand_role quad_roles[]{ exact, exact, exact, exact };
		constexpr operand_role extend_roles[]{ exact, exact, word };
		constexpr operand_role mask_roles[]{ exact, exact, exact };

		// PTX ISA 9.7.1.15-23, 9.7.9.5 and 9.7.10.7.
		constexpr instruction_rule rules[]{
		    { "popc", bit_words, count_roles, { 2, 0 }, 20 },
		    { "clz", bit_words, count_roles, { 2, 0 }, 20 },
		    { "bfind", integer_words, count_roles, { 2, 0 }, 20 },
		    { "bfind.shiftamt", integer_words, count_roles, { 2, 0 }, 20 },
		    { "brev", bit_words, unary_roles, { 2, 0 }, 20 },
		    { "cnot", type_sets::bits, unary_roles },
		    { "bfe", integer_words, extract_roles, { 2, 0 }, 20 },
		    { "bfi", bit_words, insert_roles, { 2, 0 }, 20 },
		    { "prmt", bit32, quad_roles, { 2, 0 }, 20 },
		    { "fns", bit32, quad_roles, { 6, 0 }, 30 },
		    { "szext.clamp", integer32, extend_roles, { 7, 6 }, 70 },
		    { "szext.wrap", integer32, extend_roles, { 7, 6 }, 70 },
		    { "bmsk.clamp", bit32, mask_roles, { 7, 6 }, 70 },
		    { "bmsk.wrap", bit32, mask_roles, { 7, 6 }, 70 },
		};
		constexpr auto unary_rules = std::span( rules ).first<6>();
		constexpr const instruction_rule& extract_rule = rules[ 6 ];
		constexpr const instruction_rule& insert_rule = rules[ 7 ];
		constexpr const instruction_rule& permute_rule = rules[ 8 ];
		constexpr const instruction_rule& find_rule = rules[ 9 ];
		constexpr auto extend_rules = std::span( rules ).subspan<10, 2>();
		constexpr auto mask_rules = std::span( rules ).subspan<12, 2>();

		ir::permute_mode permute_mode_of( permute_mode mode )
		{
			switch ( mode )
			{
			case permute_mode::generic:
				return ir::permute_mode::generic;
			case permute_mode::f4e:
				return ir::permute_mode::forward_four_extract;
			case permute_mode::b4e:
				return ir::permute_mode::backward_four_extract;
			case permute_mode::rc8:
				return ir::permute_mode::replicate_eight;
			case permute_mode::ecl:
				return ir::permute_mode::edge_clamp_left;
			case permute_mode::ecr:
				return ir::permute_mode::edge_clamp_right;
			case permute_mode::rc16:
				return ir::permute_mode::replicate_sixteen;
			}
			std::unreachable();
		}

		ir::expression_id lower_find_most_significant(
		    lift_context& context, const bit_unary& operation, ir::expression_id source )
		{
			const auto bits = operation.type.bits;
			const auto type = width_of( bits );
			const auto msb = bits - 1u;
			if ( is_signed( operation.type ) )
			{
				const auto negative = context.append( ir::width::b1,
				    ir::compare{ ir::comparison::uge, source,
				        context.constant( bits, std::uint64_t{ 1 } << msb ) } );
				source = context.append( type,
				    ir::select{ negative,
				        context.append( type, ir::bitwise_not{ source } ),
				        source } );
			}
			const auto zeros
			    = context.append( ir::width::b32, ir::count_leading_zeros{ source } );
			if ( operation.operation == bit_unary_operation::find_most_significant )
			{
				return context.append( ir::width::b32,
				    ir::subtract{ context.constant( 32, msb ), zeros } );
			}
			const auto empty = context.append( ir::width::b1,
			    ir::compare{
			        ir::comparison::eq, source, context.constant( bits, 0 ) } );
			return context.append( ir::width::b32,
			    ir::select{ empty, context.constant( 32, 0xffffffffu ), zeros } );
		}

		check_result check_field_immediates(
		    const operand& position, const operand& length )
		{
			for ( const auto* field : { &position, &length } )
			{
				const auto* literal = std::get_if<immediate>( &field->value );
				if ( literal && literal->value > 255 )
				{
					return lift_context::failure( field->span,
					    "bit field position and length immediates must be in "
					    "the range "
					    "0..255" );
				}
			}
			return {};
		}
	}

	std::span<const instruction_rule> bits_rules()
	{
		return rules;
	}

	instruction_view describe( const bit_unary& value )
	{
		return { &unary_rules[ static_cast<unsigned>( value.operation ) ], { value.type },
		    1, { &value.destination, &value.source } };
	}

	instruction_view describe( const bit_field_extract& value )
	{
		return { &extract_rule, { value.type }, 1,
		    { &value.destination, &value.source, &value.position, &value.length } };
	}

	instruction_view describe( const bit_field_insert& value )
	{
		return { &insert_rule, { value.type }, 1,
		    { &value.destination, &value.insert, &value.base, &value.position,
		        &value.length } };
	}

	instruction_view describe( const permute& value )
	{
		return { &permute_rule, { value.type }, 1,
		    { &value.destination, &value.low, &value.high, &value.selector } };
	}

	instruction_view describe( const find_nth_set& value )
	{
		return { &find_rule, { value.type }, 1,
		    { &value.destination, &value.mask, &value.base, &value.offset } };
	}

	instruction_view describe( const sign_zero_extend& value )
	{
		return { &extend_rules[ static_cast<unsigned>( value.mode ) ], { value.type }, 1,
		    { &value.destination, &value.source, &value.size } };
	}

	instruction_view describe( const bit_mask& value )
	{
		return { &mask_rules[ static_cast<unsigned>( value.mode ) ], { value.type }, 1,
		    { &value.destination, &value.start, &value.size } };
	}

	lower_result lower( lift_context& context, const bit_unary& operation )
	{
		using enum bit_unary_operation;
		const auto bits = operation.type.bits;
		const auto type = width_of( bits );
		const auto source = context.read_operand( operation.source, bits );
		ir::expression_id value;
		switch ( operation.operation )
		{
		case population_count:
			value = context.append( ir::width::b32, ir::population_count{ source } );
			break;
		case count_leading_zeros:
			value = context.append( ir::width::b32, ir::count_leading_zeros{ source } );
			break;
		case find_most_significant:
		case find_most_significant_shift:
			value = lower_find_most_significant( context, operation, source );
			break;
		case bit_reverse:
			value = context.append( type, ir::bit_reverse{ source } );
			break;
		case logical_not:
		{
			const auto zero = context.append( ir::width::b1,
			    ir::compare{
			        ir::comparison::eq, source, context.constant( bits, 0 ) } );
			value = context.append( type,
			    ir::select{
			        zero, context.constant( bits, 1 ), context.constant( bits, 0 ) } );
			break;
		}
		default:
			std::unreachable();
		}
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const bit_field_extract& operation )
	{
		if ( const auto checked
		    = check_field_immediates( operation.position, operation.length );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		const auto bits = operation.type.bits;
		const auto source = context.read_operand( operation.source, bits );
		const auto position = context.read_operand( operation.position, 32 );
		const auto length = context.read_operand( operation.length, 32 );
		return lift_context::assign( operation.destination.id,
		    context.append( width_of( bits ),
		        ir::bit_field_extract{
		            source, position, length, is_signed( operation.type ) } ) );
	}

	lower_result lower( lift_context& context, const bit_field_insert& operation )
	{
		if ( const auto checked
		    = check_field_immediates( operation.position, operation.length );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		const auto bits = operation.type.bits;
		const auto insert = context.read_operand( operation.insert, bits );
		const auto base = context.read_operand( operation.base, bits );
		const auto position = context.read_operand( operation.position, 32 );
		const auto length = context.read_operand( operation.length, 32 );
		return lift_context::assign( operation.destination.id,
		    context.append( width_of( bits ),
		        ir::bit_field_insert{ insert, base, position, length } ) );
	}

	lower_result lower( lift_context& context, const permute& operation )
	{
		const auto low = context.read_operand( operation.low, 32 );
		const auto high = context.read_operand( operation.high, 32 );
		const auto selector = context.read_operand( operation.selector, 32 );
		return lift_context::assign( operation.destination.id,
		    context.append( ir::width::b32,
		        ir::byte_permute{
		            permute_mode_of( operation.mode ), low, high, selector } ) );
	}

	lower_result lower( lift_context& context, const find_nth_set& operation )
	{
		const auto mask = context.read_operand( operation.mask, 32 );
		const auto base = context.read_operand( operation.base, 32 );
		const auto offset = context.read_operand( operation.offset, 32 );
		return lift_context::assign( operation.destination.id,
		    context.append( ir::width::b32, ir::find_nth_set{ mask, base, offset } ) );
	}

	lower_result lower( lift_context& context, const sign_zero_extend& operation )
	{
		const auto source = context.read_operand( operation.source, 32 );
		const auto size = context.read_operand( operation.size, 32 );
		return lift_context::assign( operation.destination.id,
		    context.append( ir::width::b32,
		        ir::sign_zero_extend{ source, size, operation.mode == field_mode::clamp,
		            is_signed( operation.type ) } ) );
	}

	lower_result lower( lift_context& context, const bit_mask& operation )
	{
		const auto start = context.read_operand( operation.start, 32 );
		const auto size = context.read_operand( operation.size, 32 );
		return lift_context::assign( operation.destination.id,
		    context.append( ir::width::b32,
		        ir::bit_mask{ start, size, operation.mode == field_mode::clamp } ) );
	}
}
