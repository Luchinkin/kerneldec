// Packed forms recreated from the PTX ISA 9.5 documentation; not executed on hardware
// (requires sm_107f for pairs, sm_100a or sm_103a for alternate formats).
#include "families.hh"

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		std::optional<mixed_operation> operation_for( std::string_view base )
		{
			constexpr std::array operations{ std::pair{ "add", mixed_operation::add },
			    std::pair{ "sub", mixed_operation::subtract },
			    std::pair{ "mul", mixed_operation::multiply },
			    std::pair{ "fma", mixed_operation::fused_multiply_add } };
			for ( const auto& [ name, operation ] : operations )
			{
				if ( base == name )
				{
					return operation;
				}
			}
			return std::nullopt;
		}

		std::optional<mixed_format> format_for( std::string_view name )
		{
			constexpr std::array<std::string_view, 13> names{ "f32", "f16", "bf16",
			    "f32x2", "f16x2", "bf16x2", "e5m2x4", "e4m3x4", "e3m2x4", "e2m3x4",
			    "e2m1x4", "e2m1p4x4", "ue8m0x4" };
			const auto found = std::ranges::find( names, name );
			if ( found == names.end() )
			{
				return std::nullopt;
			}
			return static_cast<mixed_format>( found - names.begin() );
		}

		void saturation( mnemonic& modifiers, mixed_arithmetic& value )
		{
			value.saturate = modifiers.consume( "sat" );
			value.saturate_finite = !value.saturate && modifiers.consume( "satfinite" );
		}
	}

	bool is_mixed_arithmetic( const mnemonic& modifiers )
	{
		if ( !operation_for( modifiers.base() ) )
		{
			return false;
		}
		auto cursor = modifiers;
		bool seen_format = false;
		while ( !cursor.empty() )
		{
			const auto name = cursor.modifier().text;
			cursor.consume( name );
			if ( name == "oob" || ( cursor.empty() && !seen_format ) )
			{
				return false;
			}
			if ( format_for( name ) )
			{
				if ( seen_format )
				{
					return true;
				}
				seen_format = true;
			}
		}
		return false;
	}

	bool decode_mixed( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		mixed_arithmetic value{};
		value.operation = *operation_for( modifiers.base() );
		// ISA 9.7.5 lists .ftz.rz for mul and .rz.ftz for add/sub.
		value.flush_subnormals = modifiers.consume( "ftz" );
		constexpr std::array rounding{ std::pair{ "rn", float_mode::nearest_even },
		    std::pair{ "rz", float_mode::toward_zero },
		    std::pair{ "rm", float_mode::toward_negative },
		    std::pair{ "rp", float_mode::toward_positive } };
		for ( const auto& [ name, mode ] : rounding )
		{
			if ( modifiers.consume( name ) )
			{
				value.mode = mode;
				break;
			}
		}
		value.flush_subnormals = value.flush_subnormals || modifiers.consume( "ftz" );
		saturation( modifiers, value );
		while ( !modifiers.empty() && value.format_count < value.formats.size() )
		{
			const auto name = modifiers.modifier().text;
			const auto format = format_for( name );
			if ( !format )
			{
				break;
			}
			modifiers.consume( name );
			value.formats[ value.format_count++ ] = *format;
		}
		// ISA examples put .sat after the type; the grammar puts it before.
		if ( !value.saturate && !value.saturate_finite )
		{
			saturation( modifiers, value );
		}
		if ( !modifiers.finish() || !input.reg( value.destination ) || !input.comma()
		    || !input.source( value.sources[ 0 ] ) || !input.comma()
		    || !input.source( value.sources[ 1 ] ) )
		{
			return false;
		}
		if ( value.operation == mixed_operation::fused_multiply_add
		    && ( !input.comma() || !input.source( value.sources[ 2 ] ) ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
