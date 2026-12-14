#include "families.hh"

#include <string_view>

namespace kerneldec::ptx::decode
{
	namespace
	{
		// Sub-byte lane types are not scalar types.
		bool convert_type( mnemonic& modifiers, convert_pack& value )
		{
			if ( modifiers.empty() )
			{
				return modifiers.missing( "convert type" );
			}
			const auto text = modifiers.modifier().text;
			if ( text.size() < 2 || ( text.front() != 'u' && text.front() != 's' ) )
			{
				return modifiers.required( "convert type" );
			}
			const auto size = text.substr( 1 );
			if ( size == "2" )
			{
				value.bits = 2;
			}
			else if ( size == "4" )
			{
				value.bits = 4;
			}
			else if ( size == "8" )
			{
				value.bits = 8;
			}
			else if ( size == "16" )
			{
				value.bits = 16;
			}
			else
			{
				return modifiers.required( "convert type" );
			}
			value.is_signed = text.front() == 's';
			modifiers.consume( text );
			return true;
		}
	}

	bool decode_pack( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		convert_pack value;
		modifiers.consume( "pack" );
		if ( !modifiers.consume( "sat" ) )
		{
			return modifiers.required( ".sat" );
		}
		if ( !convert_type( modifiers, value ) || !modifiers.type( value.source_type ) )
		{
			return false;
		}
		if ( !modifiers.empty() )
		{
			value.fill_type.emplace();
			if ( !modifiers.type( *value.fill_type ) )
			{
				return false;
			}
		}
		if ( !modifiers.finish() || !input.reg( value.destination ) || !input.comma()
		    || !input.source( value.first ) || !input.comma()
		    || !input.source( value.second ) )
		{
			return false;
		}
		if ( value.fill_type )
		{
			value.fill.emplace();
			if ( !input.comma() || !input.source( *value.fill ) )
			{
				return false;
			}
		}
		result = value;
		return true;
	}
}
