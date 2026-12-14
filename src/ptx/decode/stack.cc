#include "families.hh"

namespace kerneldec::ptx::decode
{
	bool decode_stack( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.base() != "alloca" )
		{
			stack_pointer value{};
			value.restore = modifiers.base() == "stackrestore";
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.value ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		stack_allocation value{};
		if ( !modifiers.type( value.type ) || !modifiers.finish()
		    || !input.reg( value.destination ) || !input.comma()
		    || !input.source( value.size ) )
		{
			return false;
		}
		if ( input.current().kind == token_kind::comma
		    && ( !input.comma() || !input.literal( value.alignment.emplace() ) ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
