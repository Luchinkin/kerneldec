#include "families.hh"

#include <array>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool decode_unary( bit_unary_operation operation, mnemonic& modifiers,
		    context& input, instruction_operation& result )
		{
			bit_unary value{};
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

		bool decode_extract(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			bit_field_extract value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) || !input.comma()
			    || !input.source( value.position ) || !input.comma()
			    || !input.source( value.length ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_insert(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			bit_field_insert value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.insert ) || !input.comma()
			    || !input.source( value.base ) || !input.comma()
			    || !input.source( value.position ) || !input.comma()
			    || !input.source( value.length ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_permute(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			permute value{};
			if ( !modifiers.type( value.type ) )
			{
				return false;
			}
			constexpr std::array modes{ std::pair{ "f4e", permute_mode::f4e },
			    std::pair{ "b4e", permute_mode::b4e },
			    std::pair{ "rc8", permute_mode::rc8 },
			    std::pair{ "ecl", permute_mode::ecl },
			    std::pair{ "ecr", permute_mode::ecr },
			    std::pair{ "rc16", permute_mode::rc16 } };
			for ( const auto& [ name, mode ] : modes )
			{
				if ( modifiers.consume( name ) )
				{
					value.mode = mode;
					break;
				}
			}
			if ( !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.source( value.low ) || !input.comma()
			    || !input.source( value.high ) || !input.comma()
			    || !input.source( value.selector ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_find_nth(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			find_nth_set value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.mask ) || !input.comma()
			    || !input.source( value.base ) || !input.comma()
			    || !input.source( value.offset ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool field_mode_modifier( mnemonic& modifiers, field_mode& result )
		{
			if ( modifiers.consume( "clamp" ) )
			{
				result = field_mode::clamp;
				return true;
			}
			if ( modifiers.consume( "wrap" ) )
			{
				result = field_mode::wrap;
				return true;
			}
			return modifiers.required( "mode" );
		}

		bool decode_extend(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			sign_zero_extend value{};
			if ( !field_mode_modifier( modifiers, value.mode )
			    || !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) || !input.comma()
			    || !input.source( value.size ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_mask(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			bit_mask value{};
			if ( !field_mode_modifier( modifiers, value.mode )
			    || !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.start ) || !input.comma()
			    || !input.source( value.size ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_bits( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		using enum bit_unary_operation;
		const auto base = modifiers.base();
		if ( base == "bfind" )
		{
			return decode_unary( modifiers.consume( "shiftamt" )
			        ? find_most_significant_shift
			        : find_most_significant,
			    modifiers, input, result );
		}
		constexpr std::array unary{ std::pair{ "popc", population_count },
		    std::pair{ "clz", count_leading_zeros }, std::pair{ "brev", bit_reverse },
		    std::pair{ "cnot", logical_not } };
		for ( const auto& [ name, operation ] : unary )
		{
			if ( base == name )
			{
				return decode_unary( operation, modifiers, input, result );
			}
		}
		if ( base == "bfe" )
		{
			return decode_extract( modifiers, input, result );
		}
		if ( base == "bfi" )
		{
			return decode_insert( modifiers, input, result );
		}
		if ( base == "prmt" )
		{
			return decode_permute( modifiers, input, result );
		}
		if ( base == "fns" )
		{
			return decode_find_nth( modifiers, input, result );
		}
		if ( base == "szext" )
		{
			return decode_extend( modifiers, input, result );
		}
		if ( base == "bmsk" )
		{
			return decode_mask( modifiers, input, result );
		}
		std::unreachable();
	}
}
