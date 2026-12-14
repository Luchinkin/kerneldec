#include "families.hh"

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array binary_bases{ std::pair{ "add", half_binary_operation::add },
		    std::pair{ "sub", half_binary_operation::subtract },
		    std::pair{ "mul", half_binary_operation::multiply },
		    std::pair{ "min", half_binary_operation::minimum },
		    std::pair{ "max", half_binary_operation::maximum } };

		bool is_half_type( std::string_view name )
		{
			const auto type = parse_scalar_type( name );
			return type
			    && ( *type == scalar_type{ type_class::floating_point, 16 }
			        || type->kind == type_class::brain_float
			        || type->kind == type_class::half_pair
			        || type->kind == type_class::brain_float_pair );
		}

		bool finish_type( mnemonic& modifiers, scalar_type& result )
		{
			return modifiers.type( result ) && modifiers.finish();
		}

		bool binary_operands(
		    context& input, register_operand& destination, operand& left, operand& right )
		{
			return input.reg( destination ) && input.comma() && input.source( left )
			    && input.comma() && input.source( right );
		}

		bool decode_binary( half_binary_operation operation, mnemonic& modifiers,
		    context& input, instruction_operation& result )
		{
			half_binary value{};
			value.operation = operation;
			auto& flags = value.modifiers;
			const bool extremum = operation == half_binary_operation::minimum
			    || operation == half_binary_operation::maximum;
			if ( extremum )
			{
				flags.flush_subnormals = modifiers.consume( "ftz" );
				flags.propagate_nan = modifiers.consume( "NaN" );
				if ( modifiers.consume( "xorsign" ) )
				{
					if ( !modifiers.consume( "abs" ) )
					{
						return modifiers.required( "modifier '.abs'" );
					}
					flags.xor_sign_absolute = true;
				}
				if ( !flags.propagate_nan )
				{
					flags.propagate_nan = modifiers.consume( "NaN" );
				}
			}
			else
			{
				flags.rounding = modifiers.consume( "rn" );
				flags.flush_subnormals = modifiers.consume( "ftz" );
				flags.saturate = modifiers.consume( "sat" );
			}
			if ( !finish_type( modifiers, value.type )
			    || !binary_operands(
			        input, value.destination, value.left, value.right ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_fused(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			half_fused_multiply_add value{};
			auto& flags = value.modifiers;
			if ( !modifiers.consume( "rn" ) )
			{
				return modifiers.required( "rounding modifier" );
			}
			flags.rounding = true;
			flags.flush_subnormals = modifiers.consume( "ftz" );
			flags.saturate = modifiers.consume( "sat" );
			// .sat excludes .relu; .oob excludes .ftz and .sat.
			flags.out_of_bounds = !flags.flush_subnormals && !flags.saturate
			    && modifiers.consume( "oob" );
			flags.relu = !flags.saturate && modifiers.consume( "relu" );
			if ( !finish_type( modifiers, value.type )
			    || !binary_operands( input, value.destination, value.left, value.right )
			    || !input.comma() || !input.source( value.addend ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_unary( half_unary_operation operation, mnemonic& modifiers,
		    context& input, instruction_operation& result )
		{
			half_unary value{};
			value.operation = operation;
			if ( operation == half_unary_operation::hyperbolic_tangent
			    && !modifiers.consume( "approx" ) )
			{
				return modifiers.required( "approximation modifier" );
			}
			value.modifiers.flush_subnormals
			    = operation != half_unary_operation::hyperbolic_tangent
			    && modifiers.consume( "ftz" );
			if ( !finish_type( modifiers, value.type )
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool is_half_precision( const mnemonic& modifiers )
	{
		constexpr std::array<std::string_view, 10> bases{
		    "add", "sub", "mul", "fma", "neg", "abs", "min", "max", "tanh", "ex2" };
		if ( modifiers.empty()
		    || std::ranges::find( bases, modifiers.base() ) == bases.end() )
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
		return is_half_type( last );
	}

	bool decode_half_precision(
	    mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "fma" )
		{
			return decode_fused( modifiers, input, result );
		}
		if ( base == "neg" )
		{
			return decode_unary(
			    half_unary_operation::negate, modifiers, input, result );
		}
		if ( base == "abs" )
		{
			return decode_unary(
			    half_unary_operation::absolute, modifiers, input, result );
		}
		if ( base == "tanh" )
		{
			return decode_unary(
			    half_unary_operation::hyperbolic_tangent, modifiers, input, result );
		}
		if ( base == "ex2" )
		{
			// CUDA half-precision exp2 does not emit ex2.approx.{f16,bf16}.
			modifiers.consume( "approx" );
			modifiers.consume( "ftz" );
			return modifiers.unsupported();
		}
		for ( const auto& [ name, operation ] : binary_bases )
		{
			if ( base == name )
			{
				return decode_binary( operation, modifiers, input, result );
			}
		}
		std::unreachable();
	}
}
