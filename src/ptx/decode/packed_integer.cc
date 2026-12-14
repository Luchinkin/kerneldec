// Packed set: Recreated from the PTX ISA 9.5 documentation; not executed on hardware
// (requires sm_107f).
#include "families.hh"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace kerneldec::ptx::decode
{
	namespace
	{
		std::optional<packed_format> parse_format( std::string_view name )
		{
			if ( name == "u32" )
			{
				return packed_format::u32;
			}
			if ( name == "s32" )
			{
				return packed_format::s32;
			}
			if ( name == "u16x2" )
			{
				return packed_format::u16x2;
			}
			if ( name == "s16x2" )
			{
				return packed_format::s16x2;
			}
			if ( name == "u8x4" )
			{
				return packed_format::u8x4;
			}
			if ( name == "s8x4" )
			{
				return packed_format::s8x4;
			}
			return std::nullopt;
		}

		bool is_lane_format( packed_format format )
		{
			return format != packed_format::u32 && format != packed_format::s32;
		}

		// PTX ISA 9.7.7.1: packed set has one comparison and one lane format.
		bool decode_set_modifiers(
		    mnemonic& modifiers, context& input, packed_integer& value )
		{
			constexpr std::array<std::string_view, 10> names{
			    "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs" };
			const auto relation = modifiers.modifier();
			std::size_t index = 0;
			while ( index < names.size() && !modifiers.consume( names[ index ] ) )
			{
				++index;
			}
			if ( index == names.size() )
			{
				return modifiers.unsupported();
			}
			value.operation = static_cast<packed_operation>(
			    static_cast<std::size_t>( packed_operation::set_eq ) + index );
			const auto type = modifiers.modifier();
			const auto format = parse_format( type.text );
			if ( !format || !is_lane_format( *format ) )
			{
				return modifiers.unsupported();
			}
			if ( value.operation >= packed_operation::set_lo
			    && ( *format == packed_format::s8x4
			        || *format == packed_format::s16x2 ) )
			{
				return input.fail( relation.span,
				    "unsupported modifier '." + std::string( relation.text )
				        + "'" );
			}
			value.format = *format;
			modifiers.consume( type.text );
			return modifiers.finish();
		}

		bool supports( packed_operation operation, packed_format format, bool qualified )
		{
			using enum packed_format;
			switch ( operation )
			{
			case packed_operation::add:
				return qualified ? format != s32 : is_lane_format( format );
			case packed_operation::subtract:
				return format == u8x4 || format == s8x4;
			case packed_operation::minimum:
			case packed_operation::maximum:
				return qualified
				    ? format == s32 || format == s16x2 || format == s8x4
				    : is_lane_format( format );
			case packed_operation::negate:
				return format == s8x4 && !qualified;
			default:
				return false;
			}
		}
	}

	// Scalar forms belong here only for add.sat.u32 and integer min/max.relu.
	bool is_packed_integer( const mnemonic& modifiers )
	{
		const auto base = modifiers.base();
		if ( base != "add" && base != "sub" && base != "min" && base != "max"
		    && base != "neg" && base != "set" )
		{
			return false;
		}
		bool saturate = false;
		bool relu = false;
		bool word = false;
		bool unsigned_word = false;
		auto cursor = modifiers;
		while ( !cursor.empty() )
		{
			const auto text = cursor.modifier().text;
			if ( const auto format = parse_format( text ) )
			{
				if ( is_lane_format( *format ) )
				{
					return true;
				}
				word = true;
				unsigned_word = *format == packed_format::u32;
			}
			saturate = saturate || text == "sat";
			relu = relu || text == "relu";
			cursor.consume( text );
		}
		return ( ( base == "min" || base == "max" ) && relu && word )
		    || ( base == "add" && saturate && unsigned_word );
	}

	static bool decode_arithmetic_modifiers(
	    mnemonic& modifiers, context& input, packed_integer& value )
	{
		const auto base = modifiers.base();
		value.operation = base == "add" ? packed_operation::add
		    : base == "sub"             ? packed_operation::subtract
		    : base == "min"             ? packed_operation::minimum
		    : base == "max"             ? packed_operation::maximum
		                                : packed_operation::negate;
		const bool extremum = value.operation == packed_operation::minimum
		    || value.operation == packed_operation::maximum;
		const std::string_view qualifier = extremum       ? "relu"
		    : value.operation == packed_operation::negate ? std::string_view{}
		                                                  : "sat";
		// CUDA emits max.s16x2.relu; PTX accepts the qualifier on either side of the type.
		std::optional<token> qualifier_token;
		const auto take_qualifier = [ & ]
		{
			if ( !qualifier_token && !qualifier.empty() && !modifiers.empty()
			    && modifiers.modifier().text == qualifier )
			{
				qualifier_token = modifiers.modifier();
				modifiers.consume( qualifier );
			}
		};
		take_qualifier();
		if ( modifiers.empty() )
		{
			return modifiers.missing( "type" );
		}
		const auto type = modifiers.modifier();
		const auto format = parse_format( type.text );
		if ( !format )
		{
			return modifiers.unsupported();
		}
		modifiers.consume( type.text );
		take_qualifier();
		if ( !modifiers.finish() )
		{
			return false;
		}
		if ( is_lane_format( *format ) && !supports( value.operation, *format, false )
		    && !supports( value.operation, *format, true ) )
		{
			return input.fail( type.span,
			    "'" + std::string( base ) + "' does not support type ."
			        + std::string( type.text ) );
		}
		// Unqualified forms have passed validation, so any error here has a qualifier.
		if ( !supports( value.operation, *format, qualifier_token.has_value() ) )
		{
			return input.fail( qualifier_token->span,
			    "unsupported modifier '." + std::string( qualifier ) + "'" );
		}
		value.format = *format;
		value.saturate = qualifier_token && !extremum;
		value.relu = qualifier_token && extremum;
		return true;
	}

	bool decode_packed_integer(
	    mnemonic& modifiers, context& input, instruction_operation& result )
	{
		packed_integer value{};
		const bool decoded = modifiers.base() == "set"
		    ? decode_set_modifiers( modifiers, input, value )
		    : decode_arithmetic_modifiers( modifiers, input, value );
		if ( !decoded )
		{
			return false;
		}
		if ( !input.reg( value.destination ) || !input.comma()
		    || !input.source( value.left ) )
		{
			return false;
		}
		if ( value.operation != packed_operation::negate
		    && ( !input.comma() || !input.source( value.right ) ) )
		{
			return false;
		}
		result = value;
		return true;
	}
}
