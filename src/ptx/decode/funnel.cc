#include "families.hh"

namespace kerneldec::ptx::decode
{
	bool decode_funnel( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		funnel_shift value{};
		if ( !modifiers.consume( "l" ) )
		{
			if ( !modifiers.consume( "r" ) )
			{
				return modifiers.required( "direction" );
			}
			value.direction = funnel_direction::right;
		}
		value.clamp = modifiers.consume( "clamp" );
		if ( !value.clamp && !modifiers.consume( "wrap" ) )
		{
			return modifiers.required( "mode" );
		}
		if ( !modifiers.type( value.type ) || !modifiers.finish()
		    || !input.reg( value.destination ) || !input.comma()
		    || !input.source( value.low ) || !input.comma() || !input.source( value.high )
		    || !input.comma() || !input.source( value.shift ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
