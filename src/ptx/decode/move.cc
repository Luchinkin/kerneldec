#include "families.hh"

namespace kerneldec::ptx::decode
{
	namespace
	{
		// Packs infer their arity from the braces, copies specify it in the opcode.
		template <typename Vector, typename Read>
		bool braced( context& input, Vector& result, unsigned count, Read read )
		{
			const auto arity_error = [ count ]
			{
				return count == 0 ? "expected 2 or 4 vector elements"
				    : count == 2  ? "expected 2 vector elements"
				                  : "expected 4 vector elements";
			};
			const auto start = input.current().span.offset;
			if ( !input.advance() )
			{
				return false;
			}
			result.count = 0;
			for ( ;; )
			{
				if ( result.count == ( count == 0 ? 4 : count ) )
				{
					return input.fail(
					    { start,
					        input.current().span.offset
					            + input.current().span.length - start },
					    arity_error() );
				}
				if ( !read( result.elements[ result.count ] ) )
				{
					return false;
				}
				++result.count;
				if ( input.current().kind != token_kind::comma )
				{
					break;
				}
				if ( !input.advance() )
				{
					return false;
				}
			}
			const auto& close = input.current();
			result.span = { start, close.span.offset + close.span.length - start };
			if ( close.kind != token_kind::right_brace )
			{
				return input.fail( close.span, "expected '}'" );
			}
			if ( count ? result.count != count
			           : result.count != 2 && result.count != 4 )
			{
				return input.fail( result.span, arity_error() );
			}
			return input.advance();
		}

		bool unpack_destination( context& input, vector_operand& result )
		{
			if ( input.current().kind != token_kind::left_brace )
			{
				return input.vector_register( result );
			}
			return braced( input, result, 0, [ & ]( register_or_sink& element )
			    { return input.destination( element, true ); } );
		}

		// Only the base name identifies a special register: a declared vector's
		// .x/.y/.z/.w lanes are ordinary scalar operands, unlike %tid.x.
		bool special_source( token base )
		{
			base.text = base.text.substr( 0, base.text.find( '.' ) );
			return is_special_register( base );
		}

		bool named_special( context& input, move_vector_source& source,
		    special_register_kind kind, unsigned count )
		{
			if ( count != 4 )
			{
				return input.fail(
				    input.current().span, "expected 2 vector elements" );
			}
			source.span = input.current().span;
			source.count = 4;
			for ( unsigned i = 0; i < source.count; ++i )
			{
				source.elements[ i ] = special_register_operand{ kind,
				    static_cast<special_register_component>( i ), 0, source.span };
			}
			return input.advance();
		}

		bool vector_source(
		    context& input, move_vector_source& source, unsigned count, scalar_type type )
		{
			if ( input.current().kind != token_kind::left_brace )
			{
				if ( !input.vector_ahead() )
				{
					// A scalar leaves the upper lanes undefined.
					return input.fail(
					    input.current().span, "expected a vector source" );
				}
				vector_operand vector;
				if ( !input.vector_register( vector ) )
				{
					return false;
				}
				if ( count && vector.count != count )
				{
					return input.fail( vector.span,
					    count == 2 ? "expected 2 vector elements"
					               : "expected 4 vector elements" );
				}
				if ( vector.count != 2 && vector.count != 4 )
				{
					return input.fail(
					    vector.span, "expected 2 or 4 vector elements" );
				}
				source.span = vector.span;
				for ( const auto& lane : vector.items() )
				{
					source.elements[ source.count++ ]
					    = register_operand{ *lane.id, lane.span };
				}
				return true;
			}
			return braced( input, source, count,
			    [ & ]( move_lane& element )
			    {
				    const auto& token = input.current();
				    if ( token.kind == token_kind::sink )
				    {
					    if ( !count
					        || type != scalar_type{ type_class::bit, 32 } )
					    {
						    return input.fail( token.span,
						        "sink symbol '_' is not allowed here" );
					    }
					    element.emplace<std::monostate>();
					    return input.advance();
				    }
				    if ( token.kind != token_kind::identifier
				        || token.text == "WARP_SZ" )
				    {
					    operand literal;
					    if ( !input.literal( literal ) )
					    {
						    return false;
					    }
					    element = move_literal{
					        std::get<immediate>( literal.value ),
					        literal.span };
					    return true;
				    }
				    if ( special_source( token ) )
				    {
					    return decode_special_source( input,
					        element.emplace<special_register_operand>() );
				    }
				    return input.reg( element.emplace<register_operand>() );
			    } );
		}
	}

	bool decode_move( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const unsigned count = modifiers.consume( "v2" ) ? 2
		    : modifiers.consume( "v4" )                  ? 4
		                                                 : 0;
		scalar_type type;
		if ( !modifiers.type( type ) || !modifiers.finish() )
		{
			return false;
		}
		if ( count )
		{
			if ( !input.vector_ahead() )
			{
				return input.fail(
				    input.current().span, "expected a vector destination" );
			}
			auto& value = result.emplace<move_unpack>();
			value.type = type;
			if ( !input.vector( value.destination, count, true ) || !input.comma() )
			{
				return false;
			}
			auto& source = value.source.emplace<move_vector_source>();
			if ( const auto kind = special_vector( input.current().text ) )
			{
				return named_special( input, source, *kind, count );
			}
			return vector_source( input, source, count, type );
		}
		if ( input.vector_ahead() )
		{
			move_unpack value{ type, {}, {} };
			if ( !unpack_destination( input, value.destination ) || !input.comma()
			    || !input.source( std::get<operand>( value.source ) ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		register_operand destination;
		if ( !input.reg( destination ) || !input.comma() )
		{
			return false;
		}
		if ( special_source( input.current() ) )
		{
			if ( type == scalar_type{ type_class::bit, 128 } )
			{
				if ( const auto kind = special_vector( input.current().text ) )
				{
					auto& value = result.emplace<move_pack>();
					value.type = type;
					value.destination = destination;
					return named_special( input, value.source, *kind, 4 );
				}
			}
			return decode_special_register_move( type, destination, input, result );
		}
		if ( input.vector_ahead() )
		{
			auto& value = result.emplace<move_pack>();
			value.type = type;
			value.destination = destination;
			return vector_source( input, value.source, 0, type );
		}
		move_value value{ type, destination, {} };
		if ( !input.source( value.source ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
