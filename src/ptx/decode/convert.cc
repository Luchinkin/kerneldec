#include "families.hh"

#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		struct rounding_spelling
		{
			std::string_view name;
			convert_rounding mode;
			bool integral;
		};

		constexpr rounding_spelling roundings[]{
		    { "rn", convert_rounding::nearest_even, false },
		    { "rz", convert_rounding::toward_zero, false },
		    { "rm", convert_rounding::toward_negative, false },
		    { "rp", convert_rounding::toward_positive, false },
		    { "rna", convert_rounding::nearest_away, false },
		    { "rs", convert_rounding::stochastic, false },
		    { "rni", convert_rounding::nearest_even, true },
		    { "rzi", convert_rounding::toward_zero, true },
		    { "rmi", convert_rounding::toward_negative, true },
		    { "rpi", convert_rounding::toward_positive, true },
		};

		struct scale_modifier
		{
			convert_scale kind{};
			source_span span;
		};

		// ISA 9.7.10.24 also puts qualifiers after the type pair, e.g. cvt.rn.bf16.f32.pzo.
		// Keep one set of occupied slots so a suffix cannot override a prefix.
		std::optional<token> read_modifiers(
		    mnemonic& modifiers, auto& value, std::optional<scale_modifier>& scale )
		{
			std::optional<token> first;
			if ( !value.rounding && !modifiers.empty() )
			{
				const auto next = modifiers.modifier();
				for ( const auto& spelling : roundings )
				{
					if ( next.text == spelling.name )
					{
						value.rounding = {
						    spelling.mode, spelling.integral, next.span };
						modifiers.consume( next.text );
						first = next;
						break;
					}
				}
			}
			const auto read_flag = [ & ]( std::string_view name, auto& flag )
			{
				if ( !flag && !modifiers.empty() )
				{
					const auto next = modifiers.modifier();
					if ( modifiers.consume( name ) )
					{
						flag = next.span;
						if ( !first )
						{
							first = next;
						}
					}
				}
			};
			read_flag( "ftz", value.flush_subnormal );
			read_flag( "sat", value.saturate );
			while ( !modifiers.empty() )
			{
				const auto next = modifiers.modifier();
				auto* flag = next.text == "relu" ? &value.relu
				    : next.text == "satfinite"   ? &value.saturate_finite
				    : next.text == "pzo"         ? &value.positive_zero
				                                 : nullptr;
				if ( flag && !*flag )
				{
					*flag = next.span;
				}
				else if ( !scale && next.text == "scaled::n1::ue8m0" )
				{
					scale = scale_modifier{ convert_scale::single, next.span };
				}
				else if ( !scale && next.text == "scaled::n2::ue8m0" )
				{
					scale = scale_modifier{ convert_scale::pair, next.span };
				}
				else
				{
					break;
				}
				modifiers.consume( next.text );
				if ( !first )
				{
					first = next;
				}
			}
			return first;
		}

		struct narrow_spelling
		{
			std::string_view name;
			narrow_format format;
			bool narrow;
		};

		constexpr narrow_spelling narrow_spellings[]{
		    { "f32", narrow_format::f32, false },
		    { "f16x2", narrow_format::f16x2, false },
		    { "bf16x2", narrow_format::bf16x2, false },
		    { "tf32", narrow_format::tf32, true },
		    { "e4m3x2", narrow_format::e4m3x2, true },
		    { "e5m2x2", narrow_format::e5m2x2, true },
		    { "e2m3x2", narrow_format::e2m3x2, true },
		    { "e3m2x2", narrow_format::e3m2x2, true },
		    { "e2m1x2", narrow_format::e2m1x2, true },
		    { "ue8m0x2", narrow_format::ue8m0x2, true },
		    { "ue5m3x2", narrow_format::ue5m3x2, true },
		    { "s2f6x2", narrow_format::s2f6x2, true },
		    { "e4m3x4", narrow_format::e4m3x4, true },
		    { "e5m2x4", narrow_format::e5m2x4, true },
		    { "e2m3x4", narrow_format::e2m3x4, true },
		    { "e3m2x4", narrow_format::e3m2x4, true },
		    { "e2m1x4", narrow_format::e2m1x4, true },
		};

		const narrow_spelling* find_narrow( std::string_view name )
		{
			for ( const auto& spelling : narrow_spellings )
			{
				if ( spelling.name == name )
				{
					return &spelling;
				}
			}
			return nullptr;
		}

		bool is_narrow( const mnemonic& modifiers )
		{
			if ( modifiers.empty() )
			{
				return false;
			}
			const auto* found = find_narrow( modifiers.modifier().text );
			return found && found->narrow;
		}

		bool is_quad( narrow_format format )
		{
			return format == narrow_format::e4m3x4 || format == narrow_format::e5m2x4
			    || format == narrow_format::e2m3x4 || format == narrow_format::e3m2x4
			    || format == narrow_format::e2m1x4;
		}

		bool narrow_type( mnemonic& modifiers, context& input, narrow_format& result,
		    std::string_view what )
		{
			if ( modifiers.empty() )
			{
				return modifiers.missing( what );
			}
			const auto value = modifiers.modifier();
			const auto* found = find_narrow( value.text );
			if ( !found )
			{
				return input.fail( value.span,
				    "unsupported type '." + std::string( value.text ) + "'" );
			}
			modifiers.consume( value.text );
			result = found->format;
			return true;
		}

		bool is_stochastic( const std::optional<convert_rounding_modifier>& rounding )
		{
			return rounding && rounding->mode == convert_rounding::stochastic;
		}

		// Two .f32 sources are separate operands; x4 results take a braced tuple.
		// .rs adds rbits before the optional .scaled factor.
		bool decode_narrow( mnemonic& modifiers, context& input,
		    const float_convert& prefix, std::optional<scale_modifier> scale,
		    instruction_operation& result )
		{
			narrow_convert value{};
			value.opcode_span = prefix.opcode_span;
			value.rounding = prefix.rounding;
			value.flush_subnormal = prefix.flush_subnormal;
			value.saturate = prefix.saturate;
			value.relu = prefix.relu;
			value.saturate_finite = prefix.saturate_finite;
			value.positive_zero = prefix.positive_zero;
			if ( !narrow_type(
			         modifiers, input, value.destination_format, "destination type" ) )
			{
				return false;
			}
			if ( !narrow_type( modifiers, input, value.source_format, "source type" ) )
			{
				return false;
			}
			read_modifiers( modifiers, value, scale );
			if ( !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() )
			{
				return false;
			}
			if ( is_quad( value.destination_format ) )
			{
				if ( !input.source_vector( value.lanes.emplace(), 4 ) )
				{
					return false;
				}
			}
			else
			{
				if ( !input.source( value.source ) )
				{
					return false;
				}
				if ( value.source_format == narrow_format::f32
				    && value.destination_format != narrow_format::tf32 )
				{
					if ( !input.comma()
					    || !input.source( value.low_source.emplace() ) )
					{
						return false;
					}
				}
			}
			if ( is_stochastic( value.rounding ) )
			{
				if ( !input.comma()
				    || !input.source( value.random_bits.emplace() ) )
				{
					return false;
				}
			}
			if ( scale )
			{
				auto& factor = value.scale.emplace();
				factor.kind = scale->kind;
				factor.modifier = scale->span;
				if ( !input.comma() || !input.source( factor.value ) )
				{
					return false;
				}
			}
			result = std::move( value );
			return true;
		}
	}

	bool decode_convert( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		float_convert value{};
		std::optional<scale_modifier> scale;
		value.opcode_span = modifiers.span();
		const auto prefix = read_modifiers( modifiers, value, scale );
		if ( !modifiers.empty() )
		{
			auto source = modifiers;
			source.consume( source.modifier().text );
			if ( is_narrow( modifiers ) || is_narrow( source ) )
			{
				return decode_narrow( modifiers, input, value, scale, result );
			}
		}
		if ( !modifiers.type( value.destination_type, "destination type" )
		    || !modifiers.type( value.source_type, "source type" ) )
		{
			return false;
		}
		const auto suffix = read_modifiers( modifiers, value, scale );
		if ( !modifiers.finish() )
		{
			return false;
		}
		if ( scale )
		{
			return input.fail( scale->span,
			    std::string( scale->kind == convert_scale::single
			            ? "unsupported modifier '.scaled::n1::ue8m0'"
			            : "unsupported modifier '.scaled::n2::ue8m0'" ) );
		}
		const auto is_float = []( scalar_type type )
		{
			return type.kind == type_class::floating_point
			    || type.kind == type_class::brain_float
			    || type.kind == type_class::half_pair
			    || type.kind == type_class::brain_float_pair;
		};
		if ( !is_float( value.destination_type ) && !is_float( value.source_type ) )
		{
			if ( const auto& first_modifier = prefix ? prefix : suffix )
			{
				return input.fail( first_modifier->span,
				    "unsupported modifier '." + std::string( first_modifier->text )
				        + "'" );
			}
			convert integer{};
			integer.destination_type = value.destination_type;
			integer.source_type = value.source_type;
			if ( !input.reg( integer.destination ) || !input.comma()
			    || !input.source( integer.source ) )
			{
				return false;
			}
			result = integer;
			return true;
		}
		if ( !input.reg( value.destination ) || !input.comma()
		    || !input.source( value.source ) )
		{
			return false;
		}
		if ( value.destination_type.kind == type_class::half_pair
		    || value.destination_type.kind == type_class::brain_float_pair )
		{
			if ( !input.comma() || !input.source( value.low_source.emplace() ) )
			{
				return false;
			}
			if ( is_stochastic( value.rounding ) )
			{
				if ( !input.comma()
				    || !input.source( value.random_bits.emplace() ) )
				{
					return false;
				}
			}
		}
		result = value;
		return true;
	}
}
