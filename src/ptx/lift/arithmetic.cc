#include "families.hh"

#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;
		using type_sets::integers;
		using type_sets::signed_integers;

		constexpr type_set wide_integers{ type_sets::integer_classes, 16, 32 };

		constexpr operand_role binary_roles[]{ exact, exact, exact };
		constexpr operand_role wide_roles[]{ wide, exact, exact };
		constexpr operand_role unary_roles[]{ exact, exact };
		constexpr operand_role mad_roles[]{ exact, exact, exact, exact };
		constexpr operand_role mad_wide_roles[]{ wide, exact, exact, wide };

		// PTX ISA 9.7: these scalar integer forms date to 1.0 on all targets.
		constexpr instruction_rule rules[]{
		    { "add", integers, binary_roles },
		    { "sub", integers, binary_roles },
		    { "mul.lo", integers, binary_roles },
		    { "mul.hi", integers, binary_roles },
		    { "mul.wide", wide_integers, wide_roles },
		    { "min", integers, binary_roles },
		    { "max", integers, binary_roles },
		    { "neg", signed_integers, unary_roles },
		    { "abs", signed_integers, unary_roles },
		    { "mad.lo", integers, mad_roles },
		    { "mad.hi", integers, mad_roles },
		    { "mad.wide", wide_integers, mad_wide_roles },
		};
		constexpr auto binary_rules = std::span( rules ).first<7>();
		constexpr auto unary_rules = std::span( rules ).subspan<7, 2>();
		constexpr auto mad_rules = std::span( rules ).subspan<9>();

		constexpr type_set signed_words{ class_bit( type_class::signed_integer ), 32, 32 };
		constexpr type_set words{ type_sets::integer_classes, 32, 32 };
		constexpr type_set double_words{ type_sets::integer_classes, 64, 64 };
		constexpr type_set unsigned_double_words{
		    class_bit( type_class::unsigned_integer ), 64, 64 };
		constexpr isa_version carry_words_version{ 1, 2 };
		constexpr isa_version multiply_carry_words_version{ 3, 0 };
		constexpr isa_version carry_double_words_version{ 4, 3 };
		constexpr isa_version dot_product_version{ 5, 0 };
		constexpr isa_version carryless_version{ 9, 3 };

		// PTX ISA 9.7.1 and 9.7.2.
		constexpr instruction_rule extra_rules[]{
		    { "div", integers, binary_roles },
		    { "rem", integers, binary_roles },
		    { "add.sat", signed_words, binary_roles },
		    { "sub.sat", signed_words, binary_roles },
		    { "mad.hi.sat", signed_words, mad_roles },
		    { "mul24.lo", words, binary_roles },
		    { "mul24.hi", words, binary_roles },
		    { "mad24.lo", words, mad_roles },
		    { "mad24.hi", words, mad_roles },
		    { "mad24.hi.sat", signed_words, mad_roles },
		    { "sad", integers, mad_roles },
		    { "dp4a", words, mad_roles, dot_product_version, 61 },
		    { "dp2a.lo", words, mad_roles, dot_product_version, 61 },
		    { "dp2a.hi", words, mad_roles, dot_product_version, 61 },
		    { "clmad.lo", unsigned_double_words, mad_roles, carryless_version, 80 },
		    { "clmad.hi", unsigned_double_words, mad_roles, carryless_version, 80 },
		    { "add.cc", words, binary_roles, carry_words_version },
		    { "add.cc", double_words, binary_roles, carry_double_words_version, 20 },
		    { "addc", words, binary_roles, carry_words_version },
		    { "addc", double_words, binary_roles, carry_double_words_version, 20 },
		    { "addc.cc", words, binary_roles, carry_words_version },
		    { "addc.cc", double_words, binary_roles, carry_double_words_version, 20 },
		    { "sub.cc", words, binary_roles, carry_words_version },
		    { "sub.cc", double_words, binary_roles, carry_double_words_version, 20 },
		    { "subc", words, binary_roles, carry_words_version },
		    { "subc", double_words, binary_roles, carry_double_words_version, 20 },
		    { "subc.cc", words, binary_roles, carry_words_version },
		    { "subc.cc", double_words, binary_roles, carry_double_words_version, 20 },
		    { "mad.lo.cc", words, mad_roles, multiply_carry_words_version, 20 },
		    { "mad.lo.cc", double_words, mad_roles, carry_double_words_version, 20 },
		    { "madc.lo", words, mad_roles, multiply_carry_words_version, 20 },
		    { "madc.lo", double_words, mad_roles, carry_double_words_version, 20 },
		    { "madc.lo.cc", words, mad_roles, multiply_carry_words_version, 20 },
		    { "madc.lo.cc", double_words, mad_roles, carry_double_words_version, 20 },
		    { "mad.hi.cc", words, mad_roles, multiply_carry_words_version, 20 },
		    { "mad.hi.cc", double_words, mad_roles, carry_double_words_version, 20 },
		    { "madc.hi", words, mad_roles, multiply_carry_words_version, 20 },
		    { "madc.hi", double_words, mad_roles, carry_double_words_version, 20 },
		    { "madc.hi.cc", words, mad_roles, multiply_carry_words_version, 20 },
		    { "madc.hi.cc", double_words, mad_roles, carry_double_words_version, 20 },
		};
		constexpr auto divide_rules = std::span( extra_rules ).first<2>();
		constexpr auto saturating_rules = std::span( extra_rules ).subspan<2, 3>();
		constexpr auto multiply24_rules = std::span( extra_rules ).subspan<5, 5>();
		constexpr auto& absolute_difference_rule = extra_rules[ 10 ];
		constexpr auto dot_product_rules = std::span( extra_rules ).subspan<11, 3>();
		constexpr auto carryless_rules = std::span( extra_rules ).subspan<14, 2>();
		constexpr auto carry_rules = std::span( extra_rules ).subspan<16>();
		static_assert( carry_rules.size() == 24 );

		ir::expression_id product( lift_context& context, multiply_add_mode mode,
		    scalar_type type, const operand& a, const operand& b )
		{
			const auto bits = type.bits;
			auto left = context.read_operand( a, bits );
			if ( mode == multiply_add_mode::wide )
			{
				left = context.resize( left, 2 * bits, is_signed( type ) );
			}
			auto right = context.read_operand( b, bits );
			if ( mode == multiply_add_mode::wide )
			{
				right = context.resize( right, 2 * bits, is_signed( type ) );
				return context.append(
				    width_of( 2 * bits ), ir::multiply{ left, right } );
			}
			if ( mode == multiply_add_mode::low )
			{
				return context.append(
				    width_of( bits ), ir::multiply{ left, right } );
			}
			auto value
			    = context.append( width_of( bits ), ir::multiply_high{ left, right } );
			if ( is_signed( type ) )
			{
				const auto zero = context.constant( bits, 0 );
				const auto left_negative = context.append(
				    ir::width::b1, ir::compare{ ir::comparison::slt, left, zero } );
				const auto left_correction = context.append(
				    width_of( bits ), ir::select{ left_negative, right, zero } );
				value = context.append(
				    width_of( bits ), ir::subtract{ value, left_correction } );
				const auto right_negative = context.append( ir::width::b1,
				    ir::compare{ ir::comparison::slt, right, zero } );
				const auto right_correction = context.append(
				    width_of( bits ), ir::select{ right_negative, left, zero } );
				value = context.append(
				    width_of( bits ), ir::subtract{ value, right_correction } );
			}
			return value;
		}

		ir::expression_id sign_extend_wide( lift_context& context, ir::expression_id value )
		{
			return context.resize( value, 64, true );
		}

		ir::expression_id saturate_word( lift_context& context, ir::expression_id extended )
		{
			return context.append( ir::width::b32, ir::saturate_signed{ extended } );
		}

		ir::expression_id read_24_bits(
		    lift_context& context, const operand& source, bool signed_type )
		{
			const auto value = context.read_operand( source, 32 );
			const auto low_mask = context.constant( 32, 0xffffff );
			auto result
			    = context.append( ir::width::b32, ir::bitwise_and{ value, low_mask } );
			if ( signed_type )
			{
				const auto sign = context.constant( 32, 0x800000 );
				const auto biased = context.append(
				    ir::width::b32, ir::bitwise_xor{ result, sign } );
				result = context.append(
				    ir::width::b32, ir::subtract{ biased, sign } );
			}
			return result;
		}

		ir::expression_id unsigned_compare( lift_context& context, ir::comparison relation,
		    ir::expression_id left, ir::expression_id right )
		{
			return context.append(
			    ir::width::b1, ir::compare{ relation, left, right } );
		}
	}

	std::span<const instruction_rule> arithmetic_rules()
	{
		return rules;
	}

	instruction_view describe( const binary& value )
	{
		return { &binary_rules[ static_cast<unsigned>( value.operation ) ], { value.type },
		    1, { &value.destination, &value.left, &value.right } };
	}

	instruction_view describe( const unary& value )
	{
		return { &unary_rules[ static_cast<unsigned>( value.operation ) ], { value.type },
		    1, { &value.destination, &value.source } };
	}

	instruction_view describe( const multiply_add& value )
	{
		return { &mad_rules[ static_cast<unsigned>( value.mode ) ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	lower_result lower( lift_context& context, const binary& operation )
	{
		using enum binary_operation;
		if ( operation.operation == multiply_low || operation.operation == multiply_high
		    || operation.operation == multiply_wide )
		{
			const auto mode = operation.operation == multiply_low
			    ? multiply_add_mode::low
			    : operation.operation == multiply_high ? multiply_add_mode::high
			                                           : multiply_add_mode::wide;
			return lift_context::assign( operation.destination.id,
			    product(
			        context, mode, operation.type, operation.left, operation.right ) );
		}
		const auto bits = operation.type.bits;
		const auto type = width_of( bits );
		const auto left = context.read_operand( operation.left, bits );
		const auto right = context.read_operand( operation.right, bits );
		ir::expression_id value;
		switch ( operation.operation )
		{
		case add:
			value = context.append( type, ir::add{ left, right } );
			break;
		case subtract:
			value = context.append( type, ir::subtract{ left, right } );
			break;
		case minimum:
		case maximum:
		{
			const bool signed_type = is_signed( operation.type );
			const auto relation = operation.operation == minimum
			    ? ( signed_type ? ir::comparison::slt : ir::comparison::ult )
			    : ( signed_type ? ir::comparison::sgt : ir::comparison::ugt );
			const auto condition
			    = context.append( ir::width::b1, ir::compare{ relation, left, right } );
			value = context.append( type, ir::select{ condition, left, right } );
			break;
		}
		default:
			std::unreachable();
		}
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const unary& operation )
	{
		const auto type = width_of( operation.type.bits );
		const auto source = context.read_operand( operation.source, operation.type.bits );
		const auto zero = context.constant( operation.type.bits, 0 );
		auto value = context.append( type, ir::subtract{ zero, source } );
		if ( operation.operation == unary_operation::absolute )
		{
			const auto negative = context.append(
			    ir::width::b1, ir::compare{ ir::comparison::slt, source, zero } );
			value = context.append( type, ir::select{ negative, value, source } );
		}
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const multiply_add& operation )
	{
		const auto value = product(
		    context, operation.mode, operation.type, operation.left, operation.right );
		const auto type = context.expression_width( value );
		const auto addend = context.read_operand( operation.addend, ir::bit_count( type ) );
		return lift_context::assign(
		    operation.destination.id, context.append( type, ir::add{ value, addend } ) );
	}

	std::span<const instruction_rule> integer_extra_rules()
	{
		return extra_rules;
	}

	instruction_view describe( const integer_divide& value )
	{
		return { &divide_rules[ value.remainder ? 1 : 0 ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right } };
	}

	instruction_view describe( const saturating_arithmetic& value )
	{
		if ( value.operation == saturating_operation::multiply_add_high )
		{
			return { &saturating_rules[ 2 ], { value.type }, 1,
			    { &value.destination, &value.left, &value.right, &value.addend } };
		}
		return { &saturating_rules[ static_cast<unsigned>( value.operation ) ],
		    { value.type }, 1, { &value.destination, &value.left, &value.right } };
	}

	instruction_view describe( const multiply24& value )
	{
		if ( !value.accumulate )
		{
			return { &multiply24_rules[ value.high ? 1 : 0 ], { value.type }, 1,
			    { &value.destination, &value.left, &value.right } };
		}
		const unsigned index = value.saturate ? 4 : value.high ? 3 : 2;
		return { &multiply24_rules[ index ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	instruction_view describe( const absolute_difference_add& value )
	{
		return { &absolute_difference_rule, { value.type }, 1,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	instruction_view describe( const dot_product& value )
	{
		return { &dot_product_rules[ static_cast<unsigned>( value.mode ) ],
		    { value.left_type, value.right_type }, 2,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	instruction_view describe( const carryless_multiply_add& value )
	{
		return { &carryless_rules[ value.high ? 1 : 0 ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	instruction_view describe( const carry_arithmetic& value )
	{
		const unsigned variant = !value.carry_in ? 0 : value.carry_out ? 2 : 1;
		const unsigned index
		    = ( static_cast<unsigned>( value.operation ) * 3 + variant ) * 2
		    + ( value.type.bits == 64 ? 1 : 0 );
		const bool accumulates = value.operation == carry_operation::multiply_add_low
		    || value.operation == carry_operation::multiply_add_high;
		if ( accumulates )
		{
			return { &carry_rules[ index ], { value.type }, 1,
			    { &value.destination, &value.left, &value.right, &value.addend } };
		}
		return { &carry_rules[ index ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right } };
	}

	lower_result lower( lift_context& context, const integer_divide& operation )
	{
		const auto bits = operation.type.bits;
		const auto type = width_of( bits );
		const bool signed_type = is_signed( operation.type );
		const auto left = context.read_operand( operation.left, bits );
		const auto right = context.read_operand( operation.right, bits );
		const auto value = operation.remainder
		    ? context.append( type, ir::remainder{ left, right, signed_type } )
		    : context.append( type, ir::divide{ left, right, signed_type } );
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const saturating_arithmetic& operation )
	{
		ir::expression_id extended;
		if ( operation.operation == saturating_operation::multiply_add_high )
		{
			const auto high = product( context, multiply_add_mode::high, operation.type,
			    operation.left, operation.right );
			const auto addend = context.read_operand( operation.addend, 32 );
			const auto wide_high = sign_extend_wide( context, high );
			const auto wide_addend = sign_extend_wide( context, addend );
			extended
			    = context.append( ir::width::b64, ir::add{ wide_high, wide_addend } );
		}
		else
		{
			const auto left = context.read_operand( operation.left, 32 );
			const auto right = context.read_operand( operation.right, 32 );
			const auto wide_left = sign_extend_wide( context, left );
			const auto wide_right = sign_extend_wide( context, right );
			extended = operation.operation == saturating_operation::add
			    ? context.append( ir::width::b64, ir::add{ wide_left, wide_right } )
			    : context.append(
			          ir::width::b64, ir::subtract{ wide_left, wide_right } );
		}
		return lift_context::assign(
		    operation.destination.id, saturate_word( context, extended ) );
	}

	lower_result lower( lift_context& context, const multiply24& operation )
	{
		const bool signed_type = is_signed( operation.type );
		const auto left = read_24_bits( context, operation.left, signed_type );
		const auto right = read_24_bits( context, operation.right, signed_type );
		ir::expression_id value;
		if ( operation.high )
		{
			const auto wide_left = context.resize( left, 64, signed_type );
			const auto wide_right = context.resize( right, 64, signed_type );
			const auto extended = context.append(
			    ir::width::b64, ir::multiply{ wide_left, wide_right } );
			const auto amount = context.constant( 32, 16 );
			const auto shifted = context.append(
			    ir::width::b64, ir::shift_right_logical{ extended, amount } );
			value = context.resize( shifted, 32 );
		}
		else
		{
			value = context.append( ir::width::b32, ir::multiply{ left, right } );
		}
		if ( operation.accumulate )
		{
			const auto addend = context.read_operand( operation.addend, 32 );
			if ( operation.saturate )
			{
				const auto wide_value = sign_extend_wide( context, value );
				const auto wide_addend = sign_extend_wide( context, addend );
				const auto extended = context.append(
				    ir::width::b64, ir::add{ wide_value, wide_addend } );
				value = saturate_word( context, extended );
			}
			else
			{
				value = context.append( ir::width::b32, ir::add{ value, addend } );
			}
		}
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const absolute_difference_add& operation )
	{
		const auto bits = operation.type.bits;
		const auto type = width_of( bits );
		const auto left = context.read_operand( operation.left, bits );
		const auto right = context.read_operand( operation.right, bits );
		const auto addend = context.read_operand( operation.addend, bits );
		const auto relation
		    = is_signed( operation.type ) ? ir::comparison::slt : ir::comparison::ult;
		const auto less
		    = context.append( ir::width::b1, ir::compare{ relation, left, right } );
		const auto backward = context.append( type, ir::subtract{ right, left } );
		const auto forward = context.append( type, ir::subtract{ left, right } );
		const auto difference
		    = context.append( type, ir::select{ less, backward, forward } );
		return lift_context::assign( operation.destination.id,
		    context.append( type, ir::add{ addend, difference } ) );
	}

	lower_result lower( lift_context& context, const dot_product& operation )
	{
		const auto left = context.read_operand( operation.left, 32 );
		const auto right = context.read_operand( operation.right, 32 );
		const auto addend = context.read_operand( operation.addend, 32 );
		const auto mode = operation.mode == dot_product_mode::four_way
		    ? ir::dot_product_mode::four_way
		    : operation.mode == dot_product_mode::two_way_low
		    ? ir::dot_product_mode::two_way_low
		    : ir::dot_product_mode::two_way_high;
		return lift_context::assign( operation.destination.id,
		    context.append( ir::width::b32,
		        ir::dot_product{ mode, is_signed( operation.left_type ),
		            is_signed( operation.right_type ), left, right, addend } ) );
	}

	lower_result lower( lift_context& context, const carryless_multiply_add& operation )
	{
		const auto left = context.read_operand( operation.left, 64 );
		const auto right = context.read_operand( operation.right, 64 );
		const auto addend = context.read_operand( operation.addend, 64 );
		return lift_context::assign( operation.destination.id,
		    context.append( ir::width::b64,
		        ir::carryless_multiply_add{ operation.high, left, right, addend } ) );
	}

	lower_result lower( lift_context& context, const carry_arithmetic& operation )
	{
		const auto bits = operation.type.bits;
		const auto type = width_of( bits );
		const bool borrow = operation.operation == carry_operation::subtract;
		ir::expression_id left;
		ir::expression_id right;
		if ( operation.operation == carry_operation::multiply_add_low
		    || operation.operation == carry_operation::multiply_add_high )
		{
			left = product( context,
			    operation.operation == carry_operation::multiply_add_low
			        ? multiply_add_mode::low
			        : multiply_add_mode::high,
			    operation.type, operation.left, operation.right );
			right = context.read_operand( operation.addend, bits );
		}
		else
		{
			left = context.read_operand( operation.left, bits );
			right = context.read_operand( operation.right, bits );
		}
		auto value = borrow ? context.append( type, ir::subtract{ left, right } )
		                    : context.append( type, ir::add{ left, right } );
		// CC.CF holds a carry for both directions: measured on sm_120, sub.cc/subc compute
		// a + ~b + CF (sub.cc with CF = 1) and write that carry-out, i.e. the inverted borrow.
		ir::expression_id carry;
		if ( operation.carry_out )
		{
			carry = borrow
			    ? unsigned_compare( context, ir::comparison::uge, left, right )
			    : unsigned_compare( context, ir::comparison::ult, value, right );
		}
		const auto flag = context.hidden_variable( hidden_kind::carry_flag );
		if ( operation.carry_in )
		{
			auto flag_value
			    = context.append( ir::width::b1, ir::variable_read{ flag } );
			if ( borrow )
			{
				flag_value = context.append(
				    ir::width::b1, ir::bitwise_not{ flag_value } );
			}
			const auto incoming = context.resize( flag_value, bits );
			const auto partial = value;
			value = borrow ? context.append( type, ir::subtract{ partial, incoming } )
			               : context.append( type, ir::add{ partial, incoming } );
			if ( operation.carry_out )
			{
				const auto second = borrow
				    ? unsigned_compare(
				          context, ir::comparison::uge, partial, incoming )
				    : unsigned_compare(
				          context, ir::comparison::ult, value, partial );
				carry = borrow ? context.append( ir::width::b1,
				                     ir::bitwise_and{ carry, second } )
				               : context.append( ir::width::b1,
				                     ir::bitwise_or{ carry, second } );
			}
		}
		if ( !operation.carry_out )
		{
			return lift_context::assign( operation.destination.id, value );
		}
		return ir::assign_with_carry{
		    { operation.destination.id.index }, value, flag, carry };
	}
}
