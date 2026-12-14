#include "families.hh"

#include <array>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool invalid_selector( context& input, const token& selector )
		{
			return input.fail( selector.span,
			    "invalid video selector '." + std::string( selector.text ) + "'" );
		}

		bool scalar_part( context& input, const token& selector, video_part& result )
		{
			constexpr std::array<std::string_view, 6> names{
			    "b0", "b1", "b2", "b3", "h0", "h1" };
			if ( selector.text.empty() )
			{
				result = video_part::word;
				return true;
			}
			for ( std::size_t index = 0; index < names.size(); ++index )
			{
				if ( selector.text == names[ index ] )
				{
					result = static_cast<video_part>( index );
					return true;
				}
			}
			return invalid_selector( input, selector );
		}

		bool register_token( const token& value )
		{
			return value.kind == token_kind::identifier && value.text != "WARP_SZ";
		}

		bool source( context& input, video_source& result, source_span* negated = nullptr,
		    bool addend = false )
		{
			// A minus on a literal is part of the value, not a vmad operand negate:
			// ptxas accepts negative literals even in .po mode.
			if ( input.current().kind == token_kind::minus )
			{
				auto next = input.peek();
				if ( !next )
				{
					return input.fail(
					    next.error().span, std::move( next.error().message ) );
				}
				if ( register_token( *next ) )
				{
					if ( !negated )
					{
						return input.fail( input.current().span,
						    "expected a symbol name" );
					}
					result.negated = true;
					*negated = input.current().span;
					if ( !input.advance() )
					{
						return false;
					}
				}
			}
			if ( !register_token( input.current() ) )
			{
				return input.literal( result.value );
			}
			register_operand reg;
			token selector;
			if ( !input.selected_register( reg, selector ) )
			{
				return false;
			}
			result.value = { reg.id, reg.span };
			if ( addend && !selector.text.empty() )
			{
				return input.fail(
				    selector.span, "a video selector is not allowed on operand c" );
			}
			return scalar_part( input, selector, result.part );
		}

		bool unselected( context& input, register_operand& result, std::string_view what )
		{
			token selector;
			if ( !input.selected_register( result, selector ) )
			{
				return false;
			}
			if ( !selector.text.empty() )
			{
				return input.fail( selector.span,
				    "a video selector is not allowed on " + std::string( what ) );
			}
			return true;
		}

		bool relation( mnemonic& modifiers, comparison& result )
		{
			constexpr std::array<std::string_view, 6> names{
			    "eq", "ne", "lt", "le", "gt", "ge" };
			for ( std::size_t index = 0; index < names.size(); ++index )
			{
				if ( modifiers.consume( names[ index ] ) )
				{
					result = static_cast<comparison>( index );
					return true;
				}
			}
			return modifiers.required( "comparison" );
		}

		video_secondary secondary( mnemonic& modifiers )
		{
			if ( modifiers.consume( "add" ) )
			{
				return video_secondary::add;
			}
			if ( modifiers.consume( "min" ) )
			{
				return video_secondary::minimum;
			}
			if ( modifiers.consume( "max" ) )
			{
				return video_secondary::maximum;
			}
			return video_secondary::none;
		}

		bool decode_scalar( video_operation operation, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			video_scalar value{};
			value.operation = operation;
			const bool shift = operation == video_operation::shift_left
			    || operation == video_operation::shift_right;
			if ( operation == video_operation::compare )
			{
				if ( !modifiers.type( value.left_type, "operand type" )
				    || !modifiers.type( value.right_type, "operand type" )
				    || !relation( modifiers, value.relation ) )
				{
					return false;
				}
			}
			else
			{
				if ( !modifiers.type( value.destination_type, "destination type" )
				    || !modifiers.type( value.left_type, "operand type" ) )
				{
					return false;
				}
				// PTX ISA 9.7.20.1.2 spells the shift amount type as a literal `.u32`.
				if ( shift )
				{
					if ( !modifiers.consume( "u32" ) )
					{
						return modifiers.required(
						    "shift amount type '.u32'" );
					}
					value.right_type = { type_class::unsigned_integer, 32 };
				}
				else if ( !modifiers.type( value.right_type, "operand type" ) )
				{
					return false;
				}
				value.saturate = modifiers.consume( "sat" );
				if ( shift )
				{
					value.clamp_shift = modifiers.consume( "clamp" );
					if ( !value.clamp_shift && !modifiers.consume( "wrap" ) )
					{
						return modifiers.required( "shift mode" );
					}
				}
			}
			value.secondary = secondary( modifiers );
			token selector;
			if ( !modifiers.finish()
			    || !input.selected_register( value.destination, selector )
			    || !scalar_part( input, selector, value.destination_part ) )
			{
				return false;
			}
			if ( value.destination_part != video_part::word
			    && value.secondary != video_secondary::none )
			{
				return input.fail( selector.span,
				    "a destination selector cannot be combined with a secondary "
				    "operation" );
			}
			if ( !input.comma() || !source( input, value.left ) || !input.comma()
			    || !source( input, value.right ) )
			{
				return false;
			}
			if ( value.secondary != video_secondary::none
			    || value.destination_part != video_part::word )
			{
				if ( !input.comma()
				    || !source( input, value.addend.emplace(), nullptr, true ) )
				{
					return false;
				}
			}
			result = value;
			return true;
		}

		bool decode_multiply_add(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			video_multiply_add value{};
			if ( !modifiers.type( value.destination_type, "destination type" )
			    || !modifiers.type( value.left_type, "operand type" )
			    || !modifiers.type( value.right_type, "operand type" ) )
			{
				return false;
			}
			value.plus_one = modifiers.consume( "po" );
			value.saturate = modifiers.consume( "sat" );
			if ( modifiers.consume( "shr7" ) )
			{
				value.scale = video_scale::shift7;
			}
			else if ( modifiers.consume( "shr15" ) )
			{
				value.scale = video_scale::shift15;
			}
			std::array<source_span, 3> negations{};
			if ( !modifiers.finish()
			    || !unselected( input, value.destination, "the vmad destination" )
			    || !input.comma() || !source( input, value.left, &negations[ 0 ] )
			    || !input.comma() || !source( input, value.right, &negations[ 1 ] )
			    || !input.comma()
			    || !source( input, value.addend, &negations[ 2 ], true ) )
			{
				return false;
			}
			const std::array negated{
			    value.left.negated, value.right.negated, value.addend.negated };
			for ( std::size_t index = 0; index < negated.size(); ++index )
			{
				if ( value.plus_one && negated[ index ] )
				{
					return input.fail( negations[ index ],
					    "operand negation cannot be combined with '.po'" );
				}
			}
			if ( value.addend.negated && value.left.negated != value.right.negated )
			{
				return input.fail( negations[ 2 ],
				    "vmad negates either the product or operand c, not both" );
			}
			result = value;
			return true;
		}

		bool lane_digits( const token& selector, std::size_t count, unsigned limit,
		    std::array<std::uint8_t, 4>& result )
		{
			const auto digits = selector.text.substr( 1 );
			if ( digits.size() != count )
			{
				return false;
			}
			for ( std::size_t index = 0; index < count; ++index )
			{
				const char digit = digits[ count - 1 - index ];
				if ( digit < '0' || digit >= static_cast<char>( '0' + limit ) )
				{
					return false;
				}
				result[ index ] = static_cast<std::uint8_t>( digit - '0' );
			}
			return true;
		}

		bool lane_selector( context& input, const token& selector, std::uint8_t lanes,
		    std::array<std::uint8_t, 4>& result )
		{
			if ( selector.text.empty() )
			{
				return true;
			}
			// ptxas rejects .b1024 despite ISA 9.7.20.2.
			if ( selector.text == "b1024" )
			{
				return input.fail(
				    selector.span, "unsupported video selector '.b1024'" );
			}
			if ( selector.text.front() != ( lanes == 2 ? 'h' : 'b' )
			    || !lane_digits( selector, lanes, 2u * lanes, result ) )
			{
				return invalid_selector( input, selector );
			}
			return true;
		}

		bool lane_mask( context& input, const token& selector, std::uint8_t lanes,
		    std::uint8_t& result )
		{
			if ( selector.text.empty() )
			{
				return true;
			}
			const auto digits = selector.text.substr( 1 );
			if ( selector.text.front() != ( lanes == 2 ? 'h' : 'b' ) || digits.empty() )
			{
				return invalid_selector( input, selector );
			}
			result = 0;
			int previous = lanes;
			for ( const char digit : digits )
			{
				const int lane = digit - '0';
				if ( lane < 0 || lane >= previous )
				{
					return invalid_selector( input, selector );
				}
				result = static_cast<std::uint8_t>( result | ( 1u << lane ) );
				previous = lane;
			}
			return true;
		}

		bool decode_simd( video_operation operation, std::uint8_t lanes,
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			video_simd value{};
			value.operation = operation;
			value.lanes = lanes;
			value.mask = static_cast<std::uint8_t>( ( 1u << lanes ) - 1u );
			for ( std::uint8_t index = 0; index < lanes; ++index )
			{
				value.left_lanes[ index ] = index;
				value.right_lanes[ index ]
				    = static_cast<std::uint8_t>( index + lanes );
			}
			if ( operation == video_operation::compare )
			{
				if ( !modifiers.type( value.left_type, "operand type" )
				    || !modifiers.type( value.right_type, "operand type" )
				    || !relation( modifiers, value.relation ) )
				{
					return false;
				}
			}
			else
			{
				if ( !modifiers.type( value.destination_type, "destination type" )
				    || !modifiers.type( value.left_type, "operand type" )
				    || !modifiers.type( value.right_type, "operand type" ) )
				{
					return false;
				}
				value.saturate = modifiers.consume( "sat" );
			}
			// Saturation cannot be combined with the accumulate operation.
			value.accumulate = !value.saturate && modifiers.consume( "add" );
			token selector;
			if ( !modifiers.finish()
			    || !input.selected_register( value.destination, selector )
			    || !lane_mask( input, selector, lanes, value.mask ) || !input.comma()
			    || !input.selected_register( value.left, selector )
			    || !lane_selector( input, selector, lanes, value.left_lanes )
			    || !input.comma() || !input.selected_register( value.right, selector )
			    || !lane_selector( input, selector, lanes, value.right_lanes )
			    || !input.comma() || !unselected( input, value.addend, "operand c" ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_video( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		auto base = modifiers.base();
		if ( base == "vmad" )
		{
			return decode_multiply_add( modifiers, input, result );
		}
		std::uint8_t lanes = 0;
		if ( base.ends_with( '2' ) || base.ends_with( '4' ) )
		{
			lanes = static_cast<std::uint8_t>( base.back() - '0' );
			base.remove_suffix( 1 );
		}
		constexpr std::array operations{ std::pair{ "vadd", video_operation::add },
		    std::pair{ "vsub", video_operation::subtract },
		    std::pair{ "vabsdiff", video_operation::absolute_difference },
		    std::pair{ "vmin", video_operation::minimum },
		    std::pair{ "vmax", video_operation::maximum },
		    std::pair{ "vshl", video_operation::shift_left },
		    std::pair{ "vshr", video_operation::shift_right },
		    std::pair{ "vset", video_operation::compare },
		    std::pair{ "vavrg", video_operation::average } };
		for ( const auto& [ name, operation ] : operations )
		{
			if ( base == name )
			{
				return lanes == 0
				    ? decode_scalar( operation, modifiers, input, result )
				    : decode_simd( operation, lanes, modifiers, input, result );
			}
		}
		std::unreachable();
	}
}
