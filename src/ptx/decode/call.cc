#include "families.hh"

#include <utility>
#include <vector>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool punctuation( context& input, token_kind kind, std::string_view description )
		{
			if ( input.current().kind != kind )
			{
				return input.fail( input.current().span,
				    "expected " + std::string( description ) );
			}
			return input.advance();
		}

		bool operand_list( context& input, std::vector<call_operand>& result )
		{
			if ( !punctuation( input, token_kind::left_paren, "'('" ) )
			{
				return false;
			}
			if ( input.current().kind == token_kind::right_paren )
			{
				return input.advance();
			}
			for ( ;; )
			{
				auto& value = result.emplace_back();
				if ( input.vector_ahead() )
				{
					if ( input.current().kind == token_kind::left_brace )
					{
						return input.fail( input.current().span,
						    "call vectors must be named registers" );
					}
					vector_operand vector;
					if ( !input.vector_register( vector ) )
					{
						return false;
					}
					value.value = *vector.elements.front().id;
					value.span = vector.span;
					value.lanes = vector.count;
				}
				else if ( !input.source( value ) )
				{
					return false;
				}
				if ( input.current().kind != token_kind::comma )
				{
					return punctuation( input, token_kind::right_paren, "')'" );
				}
				if ( !input.advance() )
				{
					return false;
				}
			}
		}
	}

	// call{.uni} {(results),} callee{, (arguments)}{, prototype-or-targets}
	bool decode_call( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		call value{};
		value.uniform = modifiers.consume( "uni" );
		if ( !modifiers.finish() )
		{
			return false;
		}
		if ( input.current().kind == token_kind::left_paren )
		{
			if ( !operand_list( input, value.results ) || !input.comma() )
			{
				return false;
			}
		}
		if ( !input.source( value.callee ) )
		{
			return false;
		}
		if ( input.current().kind == token_kind::comma )
		{
			if ( !input.advance() )
			{
				return false;
			}
			bool signature = true;
			if ( input.current().kind == token_kind::left_paren )
			{
				if ( !operand_list( input, value.arguments ) )
				{
					return false;
				}
				signature = input.current().kind == token_kind::comma;
				if ( signature && !input.advance() )
				{
					return false;
				}
			}
			if ( signature
			    && !input.directive_reference( value.signature.emplace().span ) )
			{
				return false;
			}
		}
		result = std::move( value );
		return true;
	}
}
