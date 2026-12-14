#include "families.hh"

#include <array>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool binary_operands(
		    context& input, register_operand& destination, operand& left, operand& right )
		{
			return input.reg( destination ) && input.comma() && input.source( left )
			    && input.comma() && input.source( right );
		}

		bool ternary_operands( context& input, register_operand& destination, operand& left,
		    operand& right, operand& addend )
		{
			return binary_operands( input, destination, left, right ) && input.comma()
			    && input.source( addend );
		}

		bool decode_binary( binary_operation operation, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			binary value{};
			value.operation = operation;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !binary_operands(
			        input, value.destination, value.left, value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_saturating( saturating_operation operation, mnemonic& modifiers,
		    context& input, instruction_operation& result )
		{
			saturating_arithmetic value{};
			value.operation = operation;
			if ( !modifiers.type( value.type ) || !modifiers.finish() )
			{
				return false;
			}
			if ( operation == saturating_operation::multiply_add_high
			        ? !ternary_operands( input, value.destination, value.left,
			              value.right, value.addend )
			        : !binary_operands(
			              input, value.destination, value.left, value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_carry( carry_operation operation, bool carry_in, bool carry_out,
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			carry_arithmetic value{};
			value.operation = operation;
			value.carry_in = carry_in;
			value.carry_out = carry_out;
			if ( !modifiers.type( value.type ) || !modifiers.finish() )
			{
				return false;
			}
			const bool accumulates = operation == carry_operation::multiply_add_low
			    || operation == carry_operation::multiply_add_high;
			if ( accumulates ? !ternary_operands( input, value.destination, value.left,
			                       value.right, value.addend )
			                 : !binary_operands(
			                       input, value.destination, value.left, value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_half( mnemonic& modifiers, bool& high, std::string_view what )
		{
			if ( modifiers.consume( "lo" ) )
			{
				high = false;
				return true;
			}
			if ( modifiers.consume( "hi" ) )
			{
				high = true;
				return true;
			}
			return modifiers.required( what );
		}

		bool decode_multiply( bool addend, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			multiply_add_mode mode;
			binary_operation operation;
			if ( modifiers.consume( "lo" ) )
			{
				mode = multiply_add_mode::low;
				operation = binary_operation::multiply_low;
			}
			else if ( modifiers.consume( "hi" ) )
			{
				mode = multiply_add_mode::high;
				operation = binary_operation::multiply_high;
			}
			else if ( modifiers.consume( "wide" ) )
			{
				mode = multiply_add_mode::wide;
				operation = binary_operation::multiply_wide;
			}
			else
			{
				return modifiers.required( "multiply mode" );
			}
			if ( !addend )
			{
				return decode_binary( operation, modifiers, input, result );
			}
			if ( mode != multiply_add_mode::wide && modifiers.consume( "cc" ) )
			{
				return decode_carry( mode == multiply_add_mode::low
				        ? carry_operation::multiply_add_low
				        : carry_operation::multiply_add_high,
				    false, true, modifiers, input, result );
			}
			if ( mode == multiply_add_mode::high && modifiers.consume( "sat" ) )
			{
				return decode_saturating( saturating_operation::multiply_add_high,
				    modifiers, input, result );
			}
			multiply_add value{};
			value.mode = mode;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !ternary_operands(
			        input, value.destination, value.left, value.right, value.addend ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_multiply_carry(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			bool high{};
			if ( !decode_half( modifiers, high, "multiply mode" ) )
			{
				return false;
			}
			const bool carry_out = modifiers.consume( "cc" );
			return decode_carry( high ? carry_operation::multiply_add_high
			                          : carry_operation::multiply_add_low,
			    true, carry_out, modifiers, input, result );
		}

		bool decode_multiply24( bool accumulate, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			multiply24 value{};
			value.accumulate = accumulate;
			if ( !decode_half( modifiers, value.high, "multiply mode" ) )
			{
				return false;
			}
			value.saturate = accumulate && value.high && modifiers.consume( "sat" );
			if ( !modifiers.type( value.type ) || !modifiers.finish() )
			{
				return false;
			}
			if ( accumulate ? !ternary_operands( input, value.destination, value.left,
			                      value.right, value.addend )
			                : !binary_operands(
			                      input, value.destination, value.left, value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_divide( bool remainder, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			integer_divide value{};
			value.remainder = remainder;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !binary_operands(
			        input, value.destination, value.left, value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_absolute_difference(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			absolute_difference_add value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !ternary_operands(
			        input, value.destination, value.left, value.right, value.addend ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_dot_product( bool two_way, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			dot_product value{};
			if ( two_way )
			{
				bool high{};
				if ( !decode_half( modifiers, high, "dot product mode" ) )
				{
					return false;
				}
				value.mode = high ? dot_product_mode::two_way_high
				                  : dot_product_mode::two_way_low;
			}
			if ( !modifiers.type( value.left_type, "operand type" )
			    || !modifiers.type( value.right_type, "operand type" )
			    || !modifiers.finish()
			    || !ternary_operands(
			        input, value.destination, value.left, value.right, value.addend ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_unary( unary_operation operation, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			unary value{};
			value.operation = operation;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_carryless(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			carryless_multiply_add value{};
			if ( !decode_half( modifiers, value.high, "multiply mode" )
			    || !modifiers.type( value.type ) || !modifiers.finish()
			    || !ternary_operands(
			        input, value.destination, value.left, value.right, value.addend ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_arithmetic( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( is_mixed_arithmetic( modifiers ) )
		{
			return decode_mixed( modifiers, input, result );
		}
		if ( is_half_precision( modifiers ) )
		{
			return decode_half_precision( modifiers, input, result );
		}
		if ( is_float_arithmetic( modifiers ) )
		{
			return decode_float_arithmetic( modifiers, input, result );
		}
		if ( is_packed_integer( modifiers ) )
		{
			return decode_packed_integer( modifiers, input, result );
		}
		const auto base = modifiers.base();
		if ( base == "clmad" )
		{
			return decode_carryless( modifiers, input, result );
		}
		if ( base == "mul" || base == "mad" )
		{
			return decode_multiply( base == "mad", modifiers, input, result );
		}
		if ( base == "neg" || base == "abs" )
		{
			return decode_unary(
			    base == "neg" ? unary_operation::negate : unary_operation::absolute,
			    modifiers, input, result );
		}
		if ( base == "div" || base == "rem" )
		{
			return decode_divide( base == "rem", modifiers, input, result );
		}
		if ( base == "mul24" || base == "mad24" )
		{
			return decode_multiply24( base == "mad24", modifiers, input, result );
		}
		if ( base == "sad" )
		{
			return decode_absolute_difference( modifiers, input, result );
		}
		if ( base == "dp4a" || base == "dp2a" )
		{
			return decode_dot_product( base == "dp2a", modifiers, input, result );
		}
		if ( base == "madc" )
		{
			return decode_multiply_carry( modifiers, input, result );
		}
		if ( base == "addc" || base == "subc" )
		{
			const bool carry_out = modifiers.consume( "cc" );
			return decode_carry(
			    base == "addc" ? carry_operation::add : carry_operation::subtract, true,
			    carry_out, modifiers, input, result );
		}
		if ( base == "add" || base == "sub" )
		{
			const bool add = base == "add";
			if ( modifiers.consume( "cc" ) )
			{
				return decode_carry(
				    add ? carry_operation::add : carry_operation::subtract, false,
				    true, modifiers, input, result );
			}
			if ( modifiers.consume( "sat" ) )
			{
				return decode_saturating( add ? saturating_operation::add
				                              : saturating_operation::subtract,
				    modifiers, input, result );
			}
		}
		constexpr std::array operations{ std::pair{ "add", binary_operation::add },
		    std::pair{ "sub", binary_operation::subtract },
		    std::pair{ "min", binary_operation::minimum },
		    std::pair{ "max", binary_operation::maximum } };
		for ( const auto& [ name, operation ] : operations )
		{
			if ( base == name )
			{
				return decode_binary( operation, modifiers, input, result );
			}
		}
		std::unreachable();
	}
}
