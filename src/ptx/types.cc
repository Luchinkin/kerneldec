#include <kerneldec/ptx/types.hh>

namespace kerneldec::ptx
{
	std::optional<scalar_type> parse_scalar_type( std::string_view name ) noexcept
	{
		if ( name == "pred" )
		{
			return scalar_type{ type_class::predicate, 1 };
		}
		if ( name == "bf16" )
		{
			return scalar_type{ type_class::brain_float, 16 };
		}
		if ( name == "f16x2" )
		{
			return scalar_type{ type_class::half_pair, 32 };
		}
		if ( name == "bf16x2" )
		{
			return scalar_type{ type_class::brain_float_pair, 32 };
		}
		if ( name.size() < 2 )
		{
			return std::nullopt;
		}
		type_class kind;
		switch ( name.front() )
		{
		case 'b':
			kind = type_class::bit;
			break;
		case 'u':
			kind = type_class::unsigned_integer;
			break;
		case 's':
			kind = type_class::signed_integer;
			break;
		case 'f':
			kind = type_class::floating_point;
			break;
		default:
			return std::nullopt;
		}
		const auto size = name.substr( 1 );
		std::uint8_t bits;
		if ( size == "8" && kind != type_class::floating_point )
		{
			bits = 8;
		}
		else if ( size == "16" )
		{
			bits = 16;
		}
		else if ( size == "32" )
		{
			bits = 32;
		}
		else if ( size == "64" )
		{
			bits = 64;
		}
		else if ( size == "128" && kind == type_class::bit )
		{
			bits = 128;
		}
		else
		{
			return std::nullopt;
		}
		return scalar_type{ kind, bits };
	}
}
