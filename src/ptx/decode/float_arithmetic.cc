#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array<std::string_view, 4> rounding_names{ "rn", "rz", "rm", "rp" };
		constexpr std::array<std::string_view, 6> property_names{
		    "finite", "infinite", "number", "notanumber", "normal", "subnormal" };

		constexpr std::array binary_bases{ std::pair{ "add", float_binary_operation::add },
		    std::pair{ "sub", float_binary_operation::subtract },
		    std::pair{ "mul", float_binary_operation::multiply },
		    std::pair{ "div", float_binary_operation::divide },
		    std::pair{ "min", float_binary_operation::minimum },
		    std::pair{ "max", float_binary_operation::maximum },
		    std::pair{ "copysign", float_binary_operation::copy_sign } };

		constexpr std::array unary_bases{ std::pair{ "neg", float_unary_operation::negate },
		    std::pair{ "abs", float_unary_operation::absolute },
		    std::pair{ "rcp", float_unary_operation::reciprocal },
		    std::pair{ "sqrt", float_unary_operation::square_root },
		    std::pair{ "rsqrt", float_unary_operation::reciprocal_square_root },
		    std::pair{ "sin", float_unary_operation::sine },
		    std::pair{ "cos", float_unary_operation::cosine },
		    std::pair{ "lg2", float_unary_operation::base2_logarithm },
		    std::pair{ "ex2", float_unary_operation::base2_exponential },
		    std::pair{ "tanh", float_unary_operation::hyperbolic_tangent } };

		void optional_rounding( mnemonic& modifiers, float_modifiers& result )
		{
			for ( std::size_t index = 0; index < rounding_names.size(); ++index )
			{
				if ( modifiers.consume( rounding_names[ index ] ) )
				{
					result.mode = static_cast<float_mode>( index + 1 );
					return;
				}
			}
		}

		bool required_rounding( mnemonic& modifiers, float_modifiers& result )
		{
			optional_rounding( modifiers, result );
			return result.mode != float_mode::implicit
			    || modifiers.required( "rounding modifier" );
		}

		bool required_approximation( mnemonic& modifiers, float_modifiers& result )
		{
			if ( !modifiers.consume( "approx" ) )
			{
				return modifiers.required( "approximation modifier" );
			}
			result.mode = float_mode::approximate;
			return true;
		}

		// `.sat` has no `.f32x2` form; peeking ahead reports it at its own span.
		bool saturate_modifier( mnemonic& modifiers, bool& result )
		{
			if ( modifiers.empty() || modifiers.modifier().text != "sat" )
			{
				return true;
			}
			auto next = modifiers;
			next.consume( "sat" );
			if ( !next.empty() && next.modifier().text == "f32x2" )
			{
				return modifiers.unsupported();
			}
			result = modifiers.consume( "sat" );
			return true;
		}

		// `.f32x2` is not a scalar type: it marks `pair` and reads as f32 lanes.
		bool float_type( mnemonic& modifiers, context& input, std::string_view base,
		    bool pair_allowed, scalar_type& type, bool& pair )
		{
			if ( modifiers.empty() || modifiers.modifier().text != "f32x2" )
			{
				return modifiers.type( type );
			}
			if ( !pair_allowed )
			{
				return input.fail( modifiers.modifier().span,
				    "'" + std::string( base ) + "' does not support type .f32x2" );
			}
			modifiers.consume( "f32x2" );
			type = { type_class::floating_point, 32 };
			pair = true;
			return true;
		}

		bool binary_modifiers(
		    float_binary_operation operation, mnemonic& modifiers, float_modifiers& result )
		{
			switch ( operation )
			{
			case float_binary_operation::add:
			case float_binary_operation::subtract:
			case float_binary_operation::multiply:
				optional_rounding( modifiers, result );
				result.flush_subnormals = modifiers.consume( "ftz" );
				return saturate_modifier( modifiers, result.saturate );
			case float_binary_operation::divide:
				if ( modifiers.consume( "approx" ) )
				{
					result.mode = float_mode::approximate;
				}
				else if ( modifiers.consume( "full" ) )
				{
					result.mode = float_mode::full_range;
				}
				else if ( !required_rounding( modifiers, result ) )
				{
					return false;
				}
				result.flush_subnormals = modifiers.consume( "ftz" );
				return true;
			case float_binary_operation::minimum:
			case float_binary_operation::maximum:
				std::unreachable();
			case float_binary_operation::copy_sign:
				return true;
			}
			std::unreachable();
		}

		bool unary_modifiers(
		    float_unary_operation operation, mnemonic& modifiers, float_modifiers& result )
		{
			switch ( operation )
			{
			case float_unary_operation::negate:
			case float_unary_operation::absolute:
				result.flush_subnormals = modifiers.consume( "ftz" );
				return true;
			case float_unary_operation::reciprocal:
				if ( modifiers.consume( "approx" ) )
				{
					result.mode = float_mode::approximate;
				}
				else if ( !required_rounding( modifiers, result ) )
				{
					return false;
				}
				result.flush_subnormals = modifiers.consume( "ftz" );
				return true;
			case float_unary_operation::square_root:
				if ( !required_rounding( modifiers, result ) )
				{
					return false;
				}
				result.flush_subnormals = modifiers.consume( "ftz" );
				return true;
			case float_unary_operation::hyperbolic_tangent:
				return required_approximation( modifiers, result );
			case float_unary_operation::sine:
			case float_unary_operation::cosine:
				if ( !required_approximation( modifiers, result ) )
				{
					return false;
				}
				result.cycles = modifiers.consume( "2pi" );
				result.flush_subnormals = modifiers.consume( "ftz" );
				return !result.cycles || result.flush_subnormals
				    || modifiers.required( "'.ftz' modifier" );
			default:
				if ( !required_approximation( modifiers, result ) )
				{
					return false;
				}
				result.flush_subnormals = modifiers.consume( "ftz" );
				return true;
			}
		}

		bool decode_binary( float_binary_operation operation, mnemonic& modifiers,
		    context& input, instruction_operation& result )
		{
			float_binary value{};
			value.operation = operation;
			const bool pair_allowed = operation == float_binary_operation::add
			    || operation == float_binary_operation::subtract
			    || operation == float_binary_operation::multiply;
			if ( !binary_modifiers( operation, modifiers, value.modifiers )
			    || !float_type( modifiers, input, modifiers.base(), pair_allowed,
			        value.type, value.pair )
			    || !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.source( value.left ) || !input.comma()
			    || !input.source( value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_extremum( float_binary_operation operation, mnemonic& modifiers,
		    context& input, instruction_operation& result )
		{
			float_binary value{};
			value.operation = operation;
			auto& flags = value.modifiers;
			flags.flush_subnormals = modifiers.consume( "ftz" );
			flags.propagate_nan = modifiers.consume( "NaN" );
			std::optional<token> sign_token;
			if ( !modifiers.empty() && modifiers.modifier().text == "xorsign" )
			{
				sign_token = modifiers.modifier();
				modifiers.consume( "xorsign" );
				if ( !modifiers.consume( "abs" ) )
				{
					return modifiers.required( "'.abs' modifier" );
				}
				flags.xor_sign_absolute = true;
			}
			else if ( !modifiers.empty() && modifiers.modifier().text == "abs" )
			{
				sign_token = modifiers.modifier();
				modifiers.consume( "abs" );
				flags.absolute = true;
			}
			if ( !float_type(
			         modifiers, input, modifiers.base(), false, value.type, value.pair )
			    || !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.source( value.left ) || !input.comma()
			    || !input.source( value.right ) )
			{
				return false;
			}
			if ( input.current().kind == token_kind::comma )
			{
				value.third.emplace();
				if ( !input.comma() || !input.source( *value.third ) )
				{
					return false;
				}
			}
			// PTX ISA 9.7.3.11-12: `.xorsign` needs two inputs, `.abs` alone three.
			if ( flags.xor_sign_absolute == value.third.has_value()
			    && ( flags.xor_sign_absolute || flags.absolute ) )
			{
				return input.fail( sign_token->span,
				    "unsupported modifier '." + std::string( sign_token->text )
				        + "'" );
			}
			result = value;
			return true;
		}

		bool decode_unary( float_unary_operation operation, mnemonic& modifiers,
		    context& input, instruction_operation& result )
		{
			float_unary value{};
			value.operation = operation;
			if ( !unary_modifiers( operation, modifiers, value.modifiers )
			    || !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_multiply_add( bool mad_spelling, mnemonic& modifiers, context& input,
		    instruction_operation& result )
		{
			float_multiply_add value{};
			value.mad_spelling = mad_spelling;
			if ( !required_rounding( modifiers, value.modifiers ) )
			{
				return false;
			}
			value.modifiers.flush_subnormals = modifiers.consume( "ftz" );
			if ( !saturate_modifier( modifiers, value.modifiers.saturate )
			    || !float_type( modifiers, input, modifiers.base(), !mad_spelling,
			        value.type, value.pair )
			    || !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.source( value.left ) || !input.comma()
			    || !input.source( value.right ) || !input.comma()
			    || !input.source( value.addend ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_test(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			float_test value{};
			const auto property = std::ranges::find_if( property_names,
			    [ & ]( std::string_view name ) { return modifiers.consume( name ); } );
			if ( property == property_names.end() )
			{
				return modifiers.required( "property" );
			}
			value.property
			    = static_cast<float_property>( property - property_names.begin() );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool is_float_arithmetic( const mnemonic& modifiers )
	{
		constexpr std::array<std::string_view, 4> integer_modes{ "lo", "hi", "wide", "cc" };
		if ( modifiers.empty()
		    || std::ranges::find( integer_modes, modifiers.modifier().text )
		        != integer_modes.end() )
		{
			return false;
		}
		auto cursor = modifiers;
		std::string_view last;
		while ( !cursor.empty() )
		{
			last = cursor.modifier().text;
			cursor.consume( last );
		}
		if ( const auto type = parse_scalar_type( last ) )
		{
			return type->kind == type_class::floating_point;
		}
		return last.starts_with( "bf" )
		    || ( last.size() > 1 && last.front() == 'f' && last[ 1 ] >= '0'
		        && last[ 1 ] <= '9' );
	}

	bool decode_float_arithmetic(
	    mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "fma" && is_mixed_arithmetic( modifiers ) )
		{
			return decode_mixed( modifiers, input, result );
		}
		if ( is_half_precision( modifiers ) )
		{
			return decode_half_precision( modifiers, input, result );
		}
		if ( base == "fma" || base == "mad" )
		{
			return decode_multiply_add( base == "mad", modifiers, input, result );
		}
		if ( base == "testp" )
		{
			return decode_test( modifiers, input, result );
		}
		for ( const auto& [ name, operation ] : binary_bases )
		{
			if ( base == name )
			{
				return operation == float_binary_operation::minimum
				        || operation == float_binary_operation::maximum
				    ? decode_extremum( operation, modifiers, input, result )
				    : decode_binary( operation, modifiers, input, result );
			}
		}
		for ( const auto& [ name, operation ] : unary_bases )
		{
			if ( base == name )
			{
				return decode_unary( operation, modifiers, input, result );
			}
		}
		std::unreachable();
	}
}
