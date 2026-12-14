#include "families.hh"

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool decode_request(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			launch_cancel_request value{};
			if ( !modifiers.consume( "async" ) )
			{
				return modifiers.required( "'.async' modifier" );
			}
			value.space = modifiers.consume( "shared::cta" ) ? memory_space::shared
			                                                 : memory_space::generic;
			if ( !modifiers.consume( "mbarrier::complete_tx::bytes" ) )
			{
				return modifiers.required( "completion mechanism" );
			}
			value.multicast = modifiers.consume( "multicast::cluster::all" );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.address( value.response, value.space ) || !input.comma()
			    || !input.address( value.barrier, value.space ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_query(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			launch_cancel_query value{};
			if ( modifiers.consume( "is_canceled" ) )
			{
				value.query = cancel_query::is_canceled;
			}
			else if ( modifiers.consume( "get_first_ctaid" ) )
			{
				value.query = cancel_query::first_ctaid;
				if ( !modifiers.consume( "v4" ) )
				{
					return modifiers.required( "'.v4' modifier" );
				}
			}
			else if ( modifiers.consume( "get_first_ctaid::x" ) )
			{
				value.query = cancel_query::first_ctaid_x;
			}
			else if ( modifiers.consume( "get_first_ctaid::y" ) )
			{
				value.query = cancel_query::first_ctaid_y;
			}
			else if ( modifiers.consume( "get_first_ctaid::z" ) )
			{
				value.query = cancel_query::first_ctaid_z;
			}
			else
			{
				return modifiers.required( "query" );
			}
			if ( !modifiers.type( value.result_type ) || !modifiers.type( value.type )
			    || !modifiers.finish() )
			{
				return false;
			}
			bool destination = false;
			switch ( value.query )
			{
			case cancel_query::is_canceled:
				destination = input.reg( value.predicate );
				break;
			case cancel_query::first_ctaid:
				destination = input.vector( value.ctaid, 4, true );
				break;
			default:
				destination = input.reg( value.coordinate );
				break;
			}
			if ( !destination || !input.comma() || !input.reg( value.response ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_launch_control(
	    mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.consume( "try_cancel" ) )
		{
			return decode_request( modifiers, input, result );
		}
		if ( modifiers.consume( "query_cancel" ) )
		{
			return decode_query( modifiers, input, result );
		}
		return modifiers.required( "'.try_cancel' or '.query_cancel'" );
	}
}
