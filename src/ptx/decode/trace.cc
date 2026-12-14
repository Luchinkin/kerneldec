// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107f).
#include "families.hh"

namespace kerneldec::ptx::decode
{
	// Event labels require module-level .metadata_section. NVCC drops file-scope
	// device asm, and ptxas rejects the directive inside a function.
	bool decode_trace( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		trace_mark value{};
		if ( !modifiers.consume( "mark" ) )
		{
			return modifiers.required( "'.mark' modifier" );
		}
		value.conditional = modifiers.consume( "cond" );
		if ( !modifiers.empty() && !modifiers.type( value.payload_type.emplace() ) )
		{
			return false;
		}
		if ( !modifiers.finish() || !input.literal( value.event ) )
		{
			return false;
		}
		if ( value.conditional )
		{
			if ( !input.comma() )
			{
				return false;
			}
			if ( input.current().kind == token_kind::bang )
			{
				value.negated = true;
				if ( !input.advance() )
				{
					return false;
				}
			}
			if ( !input.reg( value.predicate ) )
			{
				return false;
			}
		}
		if ( value.payload_type && ( !input.comma() || !input.source( value.payload ) ) )
		{
			return false;
		}
		if ( input.current().kind == token_kind::comma )
		{
			return input.fail( input.current().span,
			    "trace.mark event labels are unsupported (CUDA C++ cannot emit the "
			    ".metadata_section they select)" );
		}
		result = value;
		return true;
	}
}
