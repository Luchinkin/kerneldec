#include "families.hh"

#include <string_view>

namespace kerneldec::ptx::decode
{
	bool is_hardware_approximation( std::string_view opcode )
	{
		if ( opcode == "rcp.approx.ftz.f64" || opcode == "rsqrt.approx.ftz.f64" )
		{
			return true;
		}
		if ( opcode.starts_with( "sqrt.approx." ) )
		{
			return true;
		}
		return opcode.starts_with( "ex2.approx." )
		    && ( opcode.ends_with( "16" ) || opcode.ends_with( "16x2" ) );
	}

	bool decode_hardware_approximation(
	    mnemonic& modifiers, context& input, instruction_operation& result )
	{
		hardware_approximation value{};
		const auto base = modifiers.base();
		value.function = base == "rcp" ? approximation_function::reciprocal
		    : base == "rsqrt"          ? approximation_function::reciprocal_square_root
		    : base == "sqrt"           ? approximation_function::square_root
		                               : approximation_function::base2_exponential;
		if ( !modifiers.consume( "approx" ) )
		{
			return modifiers.required( "'.approx' modifier" );
		}
		value.flush_subnormals = modifiers.consume( "ftz" );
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
