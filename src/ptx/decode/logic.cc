#include "families.hh"

#include <array>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool decode_binary( logic_operation operation, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			logic_binary value{};
			value.operation = operation;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.left ) || !input.comma()
			    || !input.source( value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_not(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			logic_not value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_lookup(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			logic_lookup value{};
			if ( modifiers.consume( "and" ) )
			{
				value.combination.emplace().operation
				    = boolean_operation::conjunction;
			}
			else if ( modifiers.consume( "or" ) )
			{
				value.combination.emplace().operation
				    = boolean_operation::disjunction;
			}
			const bool combined = value.combination.has_value();
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.destination( value.destination, combined ) )
			{
				return false;
			}
			if ( combined )
			{
				if ( input.current().kind != token_kind::pipe )
				{
					return input.fail( input.current().span, "expected '|'" );
				}
				if ( !input.second_destination( value.predicate, false ) )
				{
					return false;
				}
			}
			if ( !input.comma() || !input.source( value.first ) || !input.comma()
			    || !input.source( value.second ) || !input.comma()
			    || !input.source( value.third ) || !input.comma()
			    || !input.source( value.table ) )
			{
				return false;
			}
			if ( combined )
			{
				if ( !input.comma() )
				{
					return false;
				}
				if ( input.current().kind == token_kind::bang )
				{
					value.combination->negated = true;
					if ( !input.advance() )
					{
						return false;
					}
				}
				if ( !input.source( value.combination->predicate ) )
				{
					return false;
				}
			}
			result = value;
			return true;
		}
	}

	bool decode_logic( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "not" )
		{
			return decode_not( modifiers, input, result );
		}
		if ( base == "lop3" )
		{
			return decode_lookup( modifiers, input, result );
		}
		constexpr std::array operations{ std::pair{ "and", logic_operation::bitwise_and },
		    std::pair{ "or", logic_operation::bitwise_or },
		    std::pair{ "xor", logic_operation::bitwise_xor },
		    std::pair{ "shl", logic_operation::shift_left },
		    std::pair{ "shr", logic_operation::shift_right } };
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
