#include "families.hh"

namespace kerneldec::ptx::decode
{
	bool decode_control( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.base() == "brx" )
		{
			if ( !modifiers.consume( "idx" ) )
			{
				return modifiers.required( ".idx" );
			}
			indexed_branch value{};
			value.uniform = modifiers.consume( "uni" );
			if ( !modifiers.finish() || !input.reg( value.index ) || !input.comma()
			    || !input.directive_reference( value.table_span ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		const bool uniform = modifiers.consume( "uni" );
		if ( !modifiers.finish() )
		{
			return false;
		}
		if ( modifiers.base() == "ret" )
		{
			result = return_instruction{ uniform };
			return true;
		}
		branch value{ uniform, {} };
		if ( !input.label( value.target,
		         []( instruction_operation& operation ) -> label_operand&
		         { return std::get<branch>( operation ).target; } ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
