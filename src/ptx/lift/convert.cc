#include "families.hh"

#include "../target.hh"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto floating_class = class_bit( type_class::floating_point );
		constexpr auto brain_class = class_bit( type_class::brain_float );
		constexpr auto pair_classes = class_bit( type_class::half_pair )
		    | class_bit( type_class::brain_float_pair );

		constexpr type_set conversion_types{ type_sets::integer_classes, 8, 64 };
		constexpr type_set float_conversion_types{
		    type_sets::integer_classes | floating_class, 8, 64 };
		constexpr type_set brain_conversion_types{
		    type_sets::integer_classes | floating_class | brain_class, 8, 64 };
		constexpr type_set pair_types{ pair_classes | floating_class, 32, 32 };
		constexpr type_set narrow_types{ floating_class | brain_class, 16, 32 };
		constexpr type_set rounded_types{
		    floating_class | brain_class | pair_classes, 16, 32 };

		constexpr operand_role convert_roles[]{ relaxed_destination, conversion_source };
		// bf16 and packed conversions never use wider registers; lower() checks sources.
		constexpr operand_role exact_roles[]{ exact };

		enum class rule_index : unsigned
		{
			integer,
			floating,
			double_precision,
			brain_from_single,
			single_from_brain,
			single_from_brain_flush,
			brain,
			pair,
			pair_finite,
			relu,
			relu_brain,
			finite,
			finite_brain,
			stochastic_pair,
			positive_zero,
			tf32_away,
			tf32_away_finite,
			tf32,
			tf32_finite,
			narrow_toward_zero,
			narrow_positive_zero,
			narrow_scaled,
			fixed_toward_zero,
			narrow_first,
			invalid_narrow = narrow_first + 41,
		};

		// PTX ISA 9.7.10.24 target notes: the fp6/fp4/ue8m0 conversions from PTX 8.6 run on
		// sm_100a, sm_101a and sm_120a and, from PTX 8.8, on these families; the later bf16x2
		// and f16x2 forms only on the families.
		constexpr std::string_view blackwell_targets[]{ "sm_100f", "sm_101f", "sm_120f" };
		constexpr std::string_view family_targets[]{ "sm_100f", "sm_110f", "sm_120f" };
		// PTX ISA 9.7.10.24 target notes: .rs and the x4 results (PTX 8.7) run on sm_100a,
		// sm_103a and sm_107a; .s2f6x2 (PTX 9.1) also on sm_110a, sm_120a and sm_121a; .rz on
		// fp8/fp6/fp4 results, .pzo, .scaled::n1::ue8m0 and .ue5m3x2 (PTX 9.4) on the sm_107f
		// family. .scaled::n2::ue8m0 has the requirements of its conversion.
		constexpr std::string_view stochastic_targets[]{ "sm_100a", "sm_103a", "sm_107a" };
		constexpr std::string_view fixed_targets[]{
		    "sm_100a", "sm_103a", "sm_107a", "sm_110a", "sm_120a", "sm_121a" };
		constexpr std::string_view sm107_family_targets[]{ "sm_107f" };
		// ptxas 13.5 assembles .rz.s2f6x2 only for sm_107a, although the ISA lists .rz for
		// every .s2f6x2 target.
		constexpr std::string_view sm107_targets[]{ "sm_107a" };

		// PTX ISA 9.7.10.24: fp8 needs PTX 7.8 on sm_90 but 8.1 on sm_89.
		// The latter restriction is checked in lower().
		constexpr instruction_rule rules[]{
		    { "cvt", conversion_types, convert_roles },
		    { "cvt", float_conversion_types, convert_roles },
		    { "cvt", float_conversion_types, convert_roles, { 1, 0 }, 13 },
		    { "cvt", brain_conversion_types, exact_roles, { 7, 0 }, 80 },
		    { "cvt", brain_conversion_types, exact_roles, { 7, 1 }, 80 },
		    { "cvt.ftz", brain_conversion_types, exact_roles, { 7, 8 }, 90 },
		    { "cvt", brain_conversion_types, exact_roles, { 7, 8 }, 90 },
		    { "cvt", pair_types, exact_roles, { 7, 0 }, 80 },
		    { "cvt.satfinite", pair_types, exact_roles, { 8, 1 }, 80 },
		    { "cvt.relu", narrow_types, convert_roles, { 7, 0 }, 80 },
		    { "cvt.relu", narrow_types, exact_roles, { 7, 0 }, 80 },
		    { "cvt.satfinite", narrow_types, convert_roles, { 8, 1 }, 80 },
		    { "cvt.satfinite", narrow_types, exact_roles, { 8, 1 }, 80 },
		    { "cvt.rs", pair_types, exact_roles, { 8, 7 }, 100, stochastic_targets, true },
		    { "cvt.pzo", rounded_types, exact_roles, { 9, 4 }, 107, sm107_family_targets,
		        true },
		    { "cvt.rna.tf32.f32", {}, {}, { 7, 0 }, 80 },
		    { "cvt.rna.satfinite.tf32.f32", {}, {}, { 8, 1 }, 80 },
		    { "cvt.tf32.f32", {}, {}, { 7, 8 }, 90 },
		    { "cvt.satfinite.tf32.f32", {}, {}, { 8, 6 }, 100 },
		    { "cvt.rz", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.pzo", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.scaled::n1::ue8m0", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.rz.s2f6x2", {}, {}, { 9, 1 }, 107, sm107_targets, true },
		    { "cvt.e4m3x2.f32", {}, {}, { 7, 8 }, 89 },
		    { "cvt.e5m2x2.f32", {}, {}, { 7, 8 }, 89 },
		    { "cvt.e4m3x2.f16x2", {}, {}, { 7, 8 }, 89 },
		    { "cvt.e5m2x2.f16x2", {}, {}, { 7, 8 }, 89 },
		    { "cvt.f16x2.e4m3x2", {}, {}, { 7, 8 }, 89 },
		    { "cvt.f16x2.e5m2x2", {}, {}, { 7, 8 }, 89 },
		    { "cvt.e4m3x2.bf16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.e5m2x2.bf16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.bf16x2.e4m3x2", {}, {}, { 9, 2 }, 100, family_targets },
		    { "cvt.bf16x2.e5m2x2", {}, {}, { 9, 2 }, 100, family_targets },
		    { "cvt.e2m3x2.f32", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.e3m2x2.f32", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.e2m1x2.f32", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.e2m3x2.f16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.e3m2x2.f16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.e2m1x2.f16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.e2m3x2.bf16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.e3m2x2.bf16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.e2m1x2.bf16x2", {}, {}, { 9, 1 }, 100, family_targets },
		    { "cvt.f16x2.e2m3x2", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.f16x2.e3m2x2", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.f16x2.e2m1x2", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.bf16x2.e2m3x2", {}, {}, { 9, 2 }, 100, family_targets },
		    { "cvt.bf16x2.e3m2x2", {}, {}, { 9, 2 }, 100, family_targets },
		    { "cvt.bf16x2.e2m1x2", {}, {}, { 9, 2 }, 100, family_targets },
		    { "cvt.ue8m0x2.f32", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.ue8m0x2.bf16x2", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.bf16x2.ue8m0x2", {}, {}, { 8, 6 }, 100, blackwell_targets },
		    { "cvt.e4m3x4.f32", {}, {}, { 8, 7 }, 100, stochastic_targets, true },
		    { "cvt.e5m2x4.f32", {}, {}, { 8, 7 }, 100, stochastic_targets, true },
		    { "cvt.e2m3x4.f32", {}, {}, { 8, 7 }, 100, stochastic_targets, true },
		    { "cvt.e3m2x4.f32", {}, {}, { 8, 7 }, 100, stochastic_targets, true },
		    { "cvt.e2m1x4.f32", {}, {}, { 8, 7 }, 100, stochastic_targets, true },
		    { "cvt.ue5m3x2.f32", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.ue5m3x2.f16x2", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.ue5m3x2.bf16x2", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.f16x2.ue5m3x2", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.bf16x2.ue5m3x2", {}, {}, { 9, 4 }, 107, sm107_family_targets, true },
		    { "cvt.s2f6x2.f32", {}, {}, { 9, 1 }, 100, fixed_targets },
		    { "cvt.s2f6x2.bf16x2", {}, {}, { 9, 1 }, 100, fixed_targets },
		    { "cvt.bf16x2.s2f6x2", {}, {}, { 9, 1 }, 100, fixed_targets },
		    { "cvt", {}, {} },
		};

		struct narrow_pair
		{
			narrow_format destination;
			narrow_format source;
		};

		// The conversions of the rules from narrow_first on, in order.
		constexpr narrow_pair narrow_pairs[]{
		    { narrow_format::e4m3x2, narrow_format::f32 },
		    { narrow_format::e5m2x2, narrow_format::f32 },
		    { narrow_format::e4m3x2, narrow_format::f16x2 },
		    { narrow_format::e5m2x2, narrow_format::f16x2 },
		    { narrow_format::f16x2, narrow_format::e4m3x2 },
		    { narrow_format::f16x2, narrow_format::e5m2x2 },
		    { narrow_format::e4m3x2, narrow_format::bf16x2 },
		    { narrow_format::e5m2x2, narrow_format::bf16x2 },
		    { narrow_format::bf16x2, narrow_format::e4m3x2 },
		    { narrow_format::bf16x2, narrow_format::e5m2x2 },
		    { narrow_format::e2m3x2, narrow_format::f32 },
		    { narrow_format::e3m2x2, narrow_format::f32 },
		    { narrow_format::e2m1x2, narrow_format::f32 },
		    { narrow_format::e2m3x2, narrow_format::f16x2 },
		    { narrow_format::e3m2x2, narrow_format::f16x2 },
		    { narrow_format::e2m1x2, narrow_format::f16x2 },
		    { narrow_format::e2m3x2, narrow_format::bf16x2 },
		    { narrow_format::e3m2x2, narrow_format::bf16x2 },
		    { narrow_format::e2m1x2, narrow_format::bf16x2 },
		    { narrow_format::f16x2, narrow_format::e2m3x2 },
		    { narrow_format::f16x2, narrow_format::e3m2x2 },
		    { narrow_format::f16x2, narrow_format::e2m1x2 },
		    { narrow_format::bf16x2, narrow_format::e2m3x2 },
		    { narrow_format::bf16x2, narrow_format::e3m2x2 },
		    { narrow_format::bf16x2, narrow_format::e2m1x2 },
		    { narrow_format::ue8m0x2, narrow_format::f32 },
		    { narrow_format::ue8m0x2, narrow_format::bf16x2 },
		    { narrow_format::bf16x2, narrow_format::ue8m0x2 },
		    { narrow_format::e4m3x4, narrow_format::f32 },
		    { narrow_format::e5m2x4, narrow_format::f32 },
		    { narrow_format::e2m3x4, narrow_format::f32 },
		    { narrow_format::e3m2x4, narrow_format::f32 },
		    { narrow_format::e2m1x4, narrow_format::f32 },
		    { narrow_format::ue5m3x2, narrow_format::f32 },
		    { narrow_format::ue5m3x2, narrow_format::f16x2 },
		    { narrow_format::ue5m3x2, narrow_format::bf16x2 },
		    { narrow_format::f16x2, narrow_format::ue5m3x2 },
		    { narrow_format::bf16x2, narrow_format::ue5m3x2 },
		    { narrow_format::s2f6x2, narrow_format::f32 },
		    { narrow_format::s2f6x2, narrow_format::bf16x2 },
		    { narrow_format::bf16x2, narrow_format::s2f6x2 },
		};
		static_assert(
		    std::to_underlying( rule_index::narrow_first ) + std::size( narrow_pairs )
		    == std::to_underlying( rule_index::invalid_narrow ) );
		static_assert(
		    std::to_underlying( rule_index::invalid_narrow ) + 1 == std::size( rules ) );

		constexpr scalar_type single{ type_class::floating_point, 32 };
		constexpr scalar_type binary16{ type_class::floating_point, 16 };

		bool is_float( scalar_type type )
		{
			return type.kind == type_class::floating_point;
		}

		bool is_brain( scalar_type type )
		{
			return type.kind == type_class::brain_float;
		}

		bool is_pair( scalar_type type )
		{
			return type.kind == type_class::half_pair
			    || type.kind == type_class::brain_float_pair;
		}

		bool is_floating( scalar_type type )
		{
			return is_float( type ) || is_brain( type );
		}

		ir::conversion_rounding rounding_of( convert_rounding mode )
		{
			switch ( mode )
			{
			case convert_rounding::nearest_even:
				return ir::conversion_rounding::nearest_even;
			case convert_rounding::toward_zero:
				return ir::conversion_rounding::toward_zero;
			case convert_rounding::toward_negative:
				return ir::conversion_rounding::toward_negative;
			case convert_rounding::toward_positive:
				return ir::conversion_rounding::toward_positive;
			case convert_rounding::nearest_away:
			case convert_rounding::stochastic:
				break;
			}
			std::unreachable();
		}

		std::string rounding_name( const convert_rounding_modifier& rounding )
		{
			constexpr std::string_view names[]{ "rn", "rz", "rm", "rp", "rna", "rs" };
			return std::string( names[ std::to_underlying( rounding.mode ) ] )
			    + ( rounding.integral ? "i" : "" );
		}

		check_result disallow( const std::optional<source_span>& modifier,
		    const std::string& name, std::string_view spelling )
		{
			if ( modifier )
			{
				return lift_context::failure( *modifier,
				    name + " does not allow modifier '." + std::string( spelling )
				        + "'" );
			}
			return {};
		}

		// PTX ISA 9.7.10.24: .relu, .satfinite, .pzo and packed results take one .f32 source
		// per half and need .rn or .rz; packed results also allow .rs (without .pzo).
		check_result check_saturating(
		    const float_convert& operation, const std::string& name )
		{
			const auto destination = operation.destination_type;
			const bool narrow = destination == binary16 || is_brain( destination )
			    || is_pair( destination );
			if ( !narrow || operation.source_type != single )
			{
				for ( const auto& [ modifier, spelling ] :
				    { std::pair{ &operation.relu, "relu" },
				        std::pair{ &operation.saturate_finite, "satfinite" },
				        std::pair{ &operation.positive_zero, "pzo" } } )
				{
					if ( auto checked = disallow( *modifier, name, spelling );
					    !checked )
					{
						return checked;
					}
				}
				return lift_context::failure( operation.opcode_span,
				    name + " is not a supported conversion" );
			}
			const auto& rounding = operation.rounding;
			if ( !rounding )
			{
				return lift_context::failure( operation.opcode_span,
				    name + " requires rounding modifier '.rn' or '.rz'" );
			}
			const bool stochastic = rounding->mode == convert_rounding::stochastic
			    && is_pair( destination ) && !operation.positive_zero;
			if ( rounding->integral
			    || ( rounding->mode != convert_rounding::nearest_even
			        && rounding->mode != convert_rounding::toward_zero
			        && !stochastic ) )
			{
				return lift_context::failure( rounding->span,
				    name + " does not allow rounding modifier '."
				        + rounding_name( *rounding ) + "'" );
			}
			if ( auto checked = disallow( operation.flush_subnormal, name, "ftz" );
			    !checked )
			{
				return checked;
			}
			return disallow( operation.saturate, name, "sat" );
		}

		// f16 <-> bf16 defaults to nearest even. bf16 -> bf16 permits only
		// integer rounding; widening permits none. Only f32 <-> bf16 supports .ftz.
		check_result check_brain( const float_convert& operation, const std::string& name )
		{
			const auto destination = operation.destination_type;
			const auto source = operation.source_type;
			if ( auto checked = disallow( operation.saturate, name, "sat" ); !checked )
			{
				return checked;
			}
			if ( operation.flush_subnormal && destination != single
			    && source != single )
			{
				return disallow( operation.flush_subnormal, name, "ftz" );
			}
			const bool integer_result = !is_floating( destination );
			const bool same = destination == source;
			const bool half_swap = ( destination == binary16 && is_brain( source ) )
			    || ( is_brain( destination ) && source == binary16 );
			const bool widening = is_brain( source ) && is_floating( destination )
			    && destination.bits > source.bits;
			const bool integral_allowed = integer_result || same;
			const bool floating_allowed = !integer_result && !same && !widening;
			const bool required = integer_result || ( floating_allowed && !half_swap );
			if ( const auto& rounding = operation.rounding )
			{
				if ( rounding->integral ? !integral_allowed : !floating_allowed )
				{
					return lift_context::failure( rounding->span,
					    name + " does not allow rounding modifier '."
					        + rounding_name( *rounding ) + "'" );
				}
			}
			else if ( required )
			{
				return lift_context::failure( operation.opcode_span,
				    name + " requires "
				        + ( integer_result ? "an integer" : "a floating-point" )
				        + " rounding modifier" );
			}
			return {};
		}

		// PTX ISA 9.7.10.24: float-to-integer requires integer rounding; same-size
		// float conversions also allow it. Integer-to-float and narrowing float
		// conversions require floating-point rounding.
		check_result check_modifiers( const float_convert& operation )
		{
			const auto destination = operation.destination_type;
			const auto source = operation.source_type;
			const auto name
			    = "'cvt." + type_name( destination ) + "." + type_name( source ) + "'";
			if ( operation.rounding
			    && operation.rounding->mode == convert_rounding::nearest_away )
			{
				return lift_context::failure( operation.rounding->span,
				    name + " does not allow rounding modifier '.rna'" );
			}
			if ( operation.rounding
			    && operation.rounding->mode == convert_rounding::stochastic
			    && !is_pair( destination ) )
			{
				return lift_context::failure( operation.rounding->span,
				    name + " does not allow rounding modifier '.rs'" );
			}
			if ( operation.relu || operation.saturate_finite || operation.positive_zero
			    || is_pair( destination ) )
			{
				return check_saturating( operation, name );
			}
			if ( is_brain( destination ) || is_brain( source ) )
			{
				return check_brain( operation, name );
			}
			const bool integer_result = !is_float( destination );
			const bool floating_rounding = !is_float( source )
			    || ( !integer_result && destination.bits < source.bits );
			const bool integral_rounding = is_float( source )
			    && ( integer_result || destination.bits == source.bits );
			if ( const auto& rounding = operation.rounding )
			{
				if ( rounding->integral ? !integral_rounding : !floating_rounding )
				{
					return lift_context::failure( rounding->span,
					    name + " does not allow rounding modifier '."
					        + rounding_name( *rounding ) + "'" );
				}
			}
			else if ( integer_result || floating_rounding )
			{
				return lift_context::failure( operation.opcode_span,
				    name + " requires "
				        + ( integer_result ? "an integer" : "a floating-point" )
				        + " rounding modifier" );
			}
			if ( const auto& flush = operation.flush_subnormal )
			{
				if ( destination != single && source != single )
				{
					return lift_context::failure(
					    *flush, name + " does not allow modifier '.ftz'" );
				}
			}
			return {};
		}

		rule_index rule_of( const float_convert& value )
		{
			const auto destination = value.destination_type;
			const auto source = value.source_type;
			if ( value.rounding && value.rounding->mode == convert_rounding::stochastic
			    && is_pair( destination ) )
			{
				return rule_index::stochastic_pair;
			}
			if ( value.positive_zero
			    && ( destination == binary16 || is_brain( destination )
			        || is_pair( destination ) ) )
			{
				return rule_index::positive_zero;
			}
			if ( is_pair( destination ) )
			{
				return value.saturate_finite ? rule_index::pair_finite
				                             : rule_index::pair;
			}
			if ( value.saturate_finite )
			{
				return is_brain( destination ) ? rule_index::finite_brain
				                               : rule_index::finite;
			}
			if ( value.relu )
			{
				return is_brain( destination ) ? rule_index::relu_brain
				                               : rule_index::relu;
			}
			if ( is_brain( destination ) && source == single )
			{
				return rule_index::brain_from_single;
			}
			if ( destination == single && is_brain( source ) )
			{
				return value.flush_subnormal ? rule_index::single_from_brain_flush
				                             : rule_index::single_from_brain;
			}
			if ( is_brain( destination ) || is_brain( source ) )
			{
				return rule_index::brain;
			}
			const bool wide = ( is_float( destination ) && destination.bits == 64 )
			    || ( is_float( source ) && source.bits == 64 );
			return wide ? rule_index::double_precision : rule_index::floating;
		}

		bool exact_operands( rule_index rule )
		{
			return rules[ std::to_underlying( rule ) ].roles.data() == exact_roles;
		}

		ir::half_format format_of( scalar_type type )
		{
			return type.kind == type_class::brain_float
			        || type.kind == type_class::brain_float_pair
			    ? ir::half_format::bfloat16
			    : ir::half_format::binary16;
		}

		// .satfinite turns infinities into the largest finite value; .relu then clamps
		// negative values to +0 and canonicalizes NaN.
		ir::expression_id saturate_narrow( lift_context& context,
		    const float_convert& operation, ir::expression_id value,
		    ir::half_format format )
		{
			if ( operation.saturate_finite )
			{
				value = context.append(
				    ir::width::b16, ir::float_saturate_finite{ value, format } );
			}
			if ( operation.relu )
			{
				value = context.append(
				    ir::width::b16, ir::float_relu{ value, format } );
			}
			return value;
		}

		ir::expression_id widen_brain( lift_context& context, ir::expression_id value )
		{
			return context.append( ir::width::b32,
			    ir::shift_left{
			        context.resize( value, 32 ), context.constant( 32, 16 ) } );
		}

		std::string_view narrow_name( narrow_format format )
		{
			constexpr std::string_view names[]{ "f32", "f16x2", "bf16x2", "tf32",
			    "e4m3x2", "e5m2x2", "e2m3x2", "e3m2x2", "e2m1x2", "ue8m0x2", "ue5m3x2",
			    "s2f6x2", "e4m3x4", "e5m2x4", "e2m3x4", "e3m2x4", "e2m1x4" };
			return names[ std::to_underlying( format ) ];
		}

		bool is_wide( narrow_format format )
		{
			return format == narrow_format::f32 || format == narrow_format::f16x2
			    || format == narrow_format::bf16x2;
		}

		bool is_float_pack( narrow_format format )
		{
			return format == narrow_format::e4m3x2 || format == narrow_format::e5m2x2
			    || format == narrow_format::e2m3x2 || format == narrow_format::e3m2x2
			    || format == narrow_format::e2m1x2;
		}

		bool is_quad( narrow_format format )
		{
			return format == narrow_format::e4m3x4 || format == narrow_format::e5m2x4
			    || format == narrow_format::e2m3x4 || format == narrow_format::e3m2x4
			    || format == narrow_format::e2m1x4;
		}

		// PTX ISA 9.7.10.24: tf32 and the 8-bit x4 formats live in .b32, e2m1x2 in .b8 and the
		// other packed formats in .b16; ptxas accepts no wider registers.
		scalar_type storage_of( narrow_format format )
		{
			switch ( format )
			{
			case narrow_format::f32:
				return single;
			case narrow_format::f16x2:
				return { type_class::half_pair, 32 };
			case narrow_format::bf16x2:
				return { type_class::brain_float_pair, 32 };
			case narrow_format::tf32:
			case narrow_format::e4m3x4:
			case narrow_format::e5m2x4:
			case narrow_format::e2m3x4:
			case narrow_format::e3m2x4:
				return { type_class::bit, 32 };
			case narrow_format::e2m1x2:
				return { type_class::bit, 8 };
			case narrow_format::e4m3x2:
			case narrow_format::e5m2x2:
			case narrow_format::e2m3x2:
			case narrow_format::e3m2x2:
			case narrow_format::ue8m0x2:
			case narrow_format::ue5m3x2:
			case narrow_format::s2f6x2:
			case narrow_format::e2m1x4:
				break;
			}
			return { type_class::bit, 16 };
		}

		ir::narrow_format ir_format( narrow_format format )
		{
			switch ( format )
			{
			case narrow_format::e4m3x2:
				return ir::narrow_format::e4m3;
			case narrow_format::e5m2x2:
				return ir::narrow_format::e5m2;
			case narrow_format::e2m3x2:
				return ir::narrow_format::e2m3;
			case narrow_format::e3m2x2:
				return ir::narrow_format::e3m2;
			case narrow_format::e2m1x2:
				return ir::narrow_format::e2m1;
			case narrow_format::ue8m0x2:
				return ir::narrow_format::ue8m0;
			case narrow_format::ue5m3x2:
				return ir::narrow_format::ue5m3;
			case narrow_format::f32:
			case narrow_format::f16x2:
			case narrow_format::bf16x2:
			case narrow_format::tf32:
			case narrow_format::s2f6x2:
			case narrow_format::e4m3x4:
			case narrow_format::e5m2x4:
			case narrow_format::e2m3x4:
			case narrow_format::e3m2x4:
			case narrow_format::e2m1x4:
				break;
			}
			std::unreachable();
		}

		unsigned narrow_rule_of( const narrow_convert& value )
		{
			const auto destination = value.destination_format;
			const auto source = value.source_format;
			if ( destination == narrow_format::tf32 && source == narrow_format::f32 )
			{
				const bool away = value.rounding
				    && value.rounding->mode == convert_rounding::nearest_away;
				const bool finite = value.saturate_finite.has_value();
				return std::to_underlying( away
				        ? ( finite ? rule_index::tf32_away_finite
				                   : rule_index::tf32_away )
				        : ( finite ? rule_index::tf32_finite : rule_index::tf32 ) );
			}
			for ( unsigned index = 0; index < std::size( narrow_pairs ); ++index )
			{
				if ( narrow_pairs[ index ].destination == destination
				    && narrow_pairs[ index ].source == source )
				{
					return std::to_underlying( rule_index::narrow_first )
					    + index;
				}
			}
			return std::to_underlying( rule_index::invalid_narrow );
		}

		// sm_107 modifier requirements subsume the conversion pair's requirements.
		unsigned modifier_rule_of( const narrow_convert& value )
		{
			const auto row = narrow_rule_of( value );
			if ( row == std::to_underlying( rule_index::invalid_narrow ) )
			{
				return row;
			}
			if ( value.positive_zero )
			{
				return std::to_underlying( rule_index::narrow_positive_zero );
			}
			if ( value.scale && value.scale->kind == convert_scale::single )
			{
				return std::to_underlying( rule_index::narrow_scaled );
			}
			if ( value.rounding && !value.rounding->integral
			    && value.rounding->mode == convert_rounding::toward_zero )
			{
				if ( is_float_pack( value.destination_format ) )
				{
					return std::to_underlying( rule_index::narrow_toward_zero );
				}
				if ( value.destination_format == narrow_format::s2f6x2 )
				{
					return std::to_underlying( rule_index::fixed_toward_zero );
				}
			}
			return row;
		}

		enum class narrow_kind : std::uint8_t
		{
			tf32,
			float_pack,
			quad_pack,
			exponent_pack,
			unsigned_pack,
			fixed_pack,
			unpack,
		};

		narrow_kind kind_of( narrow_format destination )
		{
			if ( destination == narrow_format::tf32 )
			{
				return narrow_kind::tf32;
			}
			if ( is_float_pack( destination ) )
			{
				return narrow_kind::float_pack;
			}
			if ( is_quad( destination ) )
			{
				return narrow_kind::quad_pack;
			}
			switch ( destination )
			{
			case narrow_format::ue8m0x2:
				return narrow_kind::exponent_pack;
			case narrow_format::ue5m3x2:
				return narrow_kind::unsigned_pack;
			case narrow_format::s2f6x2:
				return narrow_kind::fixed_pack;
			default:
				break;
			}
			return narrow_kind::unpack;
		}

		// PTX ISA 9.7.10.24: narrow conversions always require explicit rounding,
		// even .rn for unpacking. Scaling excludes .rp on ue5m3x2.
		check_result check_narrow(
		    const narrow_convert& operation, const std::string& name )
		{
			if ( auto checked = disallow( operation.flush_subnormal, name, "ftz" );
			    !checked )
			{
				return checked;
			}
			if ( auto checked = disallow( operation.saturate, name, "sat" ); !checked )
			{
				return checked;
			}
			const auto destination = operation.destination_format;
			const auto source = operation.source_format;
			const auto kind = kind_of( destination );
			const bool scaled = operation.scale.has_value();
			std::string_view allowed = "'.rn'";
			switch ( kind )
			{
			case narrow_kind::tf32:
				allowed = "'.rna', '.rn' or '.rz'";
				break;
			case narrow_kind::float_pack:
			case narrow_kind::fixed_pack:
				allowed = "'.rn' or '.rz'";
				break;
			case narrow_kind::quad_pack:
				allowed = "'.rs'";
				break;
			case narrow_kind::exponent_pack:
				allowed = "'.rz' or '.rp'";
				break;
			case narrow_kind::unsigned_pack:
				allowed = scaled ? "'.rn' or '.rz'" : "'.rn', '.rz' or '.rp'";
				break;
			case narrow_kind::unpack:
				break;
			}
			const auto& rounding = operation.rounding;
			if ( !rounding )
			{
				return lift_context::failure( operation.opcode_span,
				    name + " requires rounding modifier "
				        + std::string( allowed ) );
			}
			const auto mode = rounding->mode;
			const bool nearest = mode == convert_rounding::nearest_even;
			const bool zero = mode == convert_rounding::toward_zero;
			const bool up = mode == convert_rounding::toward_positive;
			const bool away = mode == convert_rounding::nearest_away;
			bool valid = nearest;
			switch ( kind )
			{
			case narrow_kind::tf32:
				valid = nearest || zero || away;
				break;
			case narrow_kind::float_pack:
			case narrow_kind::fixed_pack:
				valid = nearest || zero;
				break;
			case narrow_kind::quad_pack:
				valid = mode == convert_rounding::stochastic;
				break;
			case narrow_kind::exponent_pack:
				valid = zero || up;
				break;
			case narrow_kind::unsigned_pack:
				valid = nearest || zero || ( up && !scaled );
				break;
			case narrow_kind::unpack:
				break;
			}
			if ( rounding->integral || !valid )
			{
				return lift_context::failure( rounding->span,
				    name + " does not allow rounding modifier '."
				        + rounding_name( *rounding ) + "'" );
			}
			if ( kind == narrow_kind::exponent_pack
			    || kind == narrow_kind::unsigned_pack
			    || source == narrow_format::ue8m0x2 || source == narrow_format::ue5m3x2
			    || away )
			{
				if ( auto checked = disallow( operation.relu, name, "relu" );
				    !checked )
				{
					return checked;
				}
			}
			if ( destination == narrow_format::f16x2
			    || source == narrow_format::ue8m0x2 )
			{
				if ( auto checked
				    = disallow( operation.saturate_finite, name, "satfinite" );
				    !checked )
				{
					return checked;
				}
			}
			if ( ( kind == narrow_kind::float_pack || kind == narrow_kind::quad_pack
			         || kind == narrow_kind::fixed_pack )
			    && !operation.saturate_finite )
			{
				return lift_context::failure( operation.opcode_span,
				    name + " requires modifier '.satfinite'" );
			}
			if ( !( kind == narrow_kind::float_pack
			         || ( kind == narrow_kind::tf32 && !away ) ) )
			{
				if ( auto checked
				    = disallow( operation.positive_zero, name, "pzo" );
				    !checked )
				{
					return checked;
				}
			}
			if ( const auto& scale = operation.scale )
			{
				const bool single_scale = scale->kind == convert_scale::single;
				const bool supported = single_scale
				    ? kind == narrow_kind::float_pack
				        || kind == narrow_kind::unsigned_pack
				    : kind == narrow_kind::fixed_pack
				        || ( destination == narrow_format::bf16x2
				            && source != narrow_format::ue8m0x2 );
				if ( !supported )
				{
					return lift_context::failure( scale->modifier,
					    name + " does not allow modifier '."
					        + ( single_scale ? "scaled::n1::ue8m0"
					                         : "scaled::n2::ue8m0" )
					        + "'" );
				}
			}
			return {};
		}

		check_result check_register_operand(
		    lift_context& context, const operand& value, scalar_type type )
		{
			if ( !std::holds_alternative<register_id>( value.value ) )
			{
				return lift_context::failure( value.span,
				    "expected a " + std::to_string( type.bits ) + "-bit register" );
			}
			return context.check_operand( value, exact, type );
		}

		check_result check_narrow_operand(
		    lift_context& context, const operand& value, narrow_format format )
		{
			if ( !is_wide( format ) )
			{
				return check_register_operand(
				    context, value, storage_of( format ) );
			}
			return context.check_operand( value, exact, storage_of( format ) );
		}

		ir::instruction_format instruction_format_of( narrow_format format )
		{
			switch ( format )
			{
			case narrow_format::f32:
				return ir::instruction_format::f32;
			case narrow_format::f16x2:
				return ir::instruction_format::f16x2;
			case narrow_format::bf16x2:
				return ir::instruction_format::bf16x2;
			case narrow_format::tf32:
				return ir::instruction_format::tf32;
			case narrow_format::e4m3x2:
				return ir::instruction_format::e4m3x2;
			case narrow_format::e5m2x2:
				return ir::instruction_format::e5m2x2;
			case narrow_format::e2m3x2:
				return ir::instruction_format::e2m3x2;
			case narrow_format::e3m2x2:
				return ir::instruction_format::e3m2x2;
			case narrow_format::e2m1x2:
				return ir::instruction_format::e2m1x2;
			case narrow_format::ue5m3x2:
				return ir::instruction_format::ue5m3x2;
			case narrow_format::s2f6x2:
				return ir::instruction_format::s2f6x2;
			case narrow_format::e4m3x4:
				return ir::instruction_format::e4m3x4;
			case narrow_format::e5m2x4:
				return ir::instruction_format::e5m2x4;
			case narrow_format::e2m3x4:
				return ir::instruction_format::e2m3x4;
			case narrow_format::e3m2x4:
				return ir::instruction_format::e3m2x4;
			case narrow_format::e2m1x4:
				return ir::instruction_format::e2m1x4;
			case narrow_format::ue8m0x2:
				break;
			}
			std::unreachable();
		}

		ir::instruction_rounding instruction_rounding_of( convert_rounding mode )
		{
			switch ( mode )
			{
			case convert_rounding::nearest_even:
				return ir::instruction_rounding::nearest_even;
			case convert_rounding::toward_zero:
				return ir::instruction_rounding::toward_zero;
			case convert_rounding::toward_positive:
				return ir::instruction_rounding::toward_positive;
			case convert_rounding::stochastic:
				return ir::instruction_rounding::stochastic;
			case convert_rounding::toward_negative:
				return ir::instruction_rounding::toward_negative;
			case convert_rounding::nearest_away:
				break;
			}
			std::unreachable();
		}

		check_result append_source( lift_context& context, const operand& value,
		    scalar_type type, std::vector<ir::expression_id>& sources )
		{
			auto read = context.read_operand( value, type );
			if ( !read )
			{
				return std::unexpected( std::move( read.error() ) );
			}
			sources.push_back( *read );
			return {};
		}

		check_result append_random_bits( lift_context& context,
		    const std::optional<operand>& random_bits,
		    std::vector<ir::expression_id>& sources )
		{
			if ( !random_bits )
			{
				return {};
			}
			constexpr scalar_type bits{ type_class::bit, 32 };
			if ( auto checked = check_register_operand( context, *random_bits, bits );
			    !checked )
			{
				return checked;
			}
			return append_source( context, *random_bits, bits, sources );
		}

		// No CUDA API emits .rs, x4 results, .pzo, scale factors, s2f6x2, fp8 or .relu
		// results of .rz, or .satfinite bf16x2 results of ue5m3x2.
		bool needs_instruction( const narrow_convert& operation )
		{
			const auto destination = operation.destination_format;
			const auto source = operation.source_format;
			if ( operation.positive_zero || operation.scale || is_quad( destination )
			    || destination == narrow_format::s2f6x2
			    || source == narrow_format::s2f6x2 )
			{
				return true;
			}
			if ( operation.rounding->mode == convert_rounding::toward_zero
			    && is_float_pack( destination ) )
			{
				return destination == narrow_format::e4m3x2
				    || destination == narrow_format::e5m2x2 || operation.relu;
			}
			return destination == narrow_format::bf16x2
			    && source == narrow_format::ue5m3x2 && operation.saturate_finite;
		}

		lower_result lower_instruction(
		    lift_context& context, const narrow_convert& operation )
		{
			auto scale = ir::conversion_scale::none;
			if ( operation.scale )
			{
				scale = operation.scale->kind == convert_scale::single
				    ? ir::conversion_scale::single
				    : ir::conversion_scale::pair;
			}
			ir::convert_instruction result{
			    instruction_rounding_of( operation.rounding->mode ),
			    operation.saturate_finite.has_value(), operation.relu.has_value(),
			    operation.positive_zero.has_value(), scale,
			    instruction_format_of( operation.destination_format ),
			    instruction_format_of( operation.source_format ),
			    { operation.destination.id.index }, {} };
			const auto format = operation.source_format;
			const auto append = [ & ]( const operand& value ) -> check_result
			{
				if ( auto checked = check_narrow_operand( context, value, format );
				    !checked )
				{
					return checked;
				}
				return append_source(
				    context, value, storage_of( format ), result.sources );
			};
			if ( operation.lanes )
			{
				for ( const auto& lane : operation.lanes->elements )
				{
					if ( auto checked = append( lane ); !checked )
					{
						return std::unexpected(
						    std::move( checked.error() ) );
					}
				}
			}
			else
			{
				if ( auto checked = append( operation.source ); !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				if ( operation.low_source )
				{
					if ( auto checked = append( *operation.low_source );
					    !checked )
					{
						return std::unexpected(
						    std::move( checked.error() ) );
					}
				}
			}
			if ( auto checked
			    = append_random_bits( context, operation.random_bits, result.sources );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( const auto& scale = operation.scale )
			{
				const scalar_type type{ type_class::bit,
				    static_cast<std::uint8_t>(
				        scale->kind == convert_scale::single ? 8 : 16 ) };
				if ( auto checked
				    = check_register_operand( context, scale->value, type );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				if ( auto checked
				    = append_source( context, scale->value, type, result.sources );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			return result;
		}

		lower_result lower_instruction(
		    lift_context& context, const float_convert& operation )
		{
			const auto destination = operation.destination_type;
			const auto format = destination.kind == type_class::half_pair
			    ? ir::instruction_format::f16x2
			    : destination.kind == type_class::brain_float_pair
			    ? ir::instruction_format::bf16x2
			    : is_brain( destination ) ? ir::instruction_format::bf16
			                              : ir::instruction_format::f16;
			ir::convert_instruction result{
			    instruction_rounding_of( operation.rounding->mode ),
			    operation.saturate_finite.has_value(), operation.relu.has_value(),
			    operation.positive_zero.has_value(), ir::conversion_scale::none, format,
			    ir::instruction_format::f32, { operation.destination.id.index }, {},
			    operation.flush_subnormal.has_value(), operation.saturate.has_value() };
			if ( auto checked
			    = append_source( context, operation.source, single, result.sources );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( operation.low_source )
			{
				if ( auto checked = append_source(
				         context, *operation.low_source, single, result.sources );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			if ( auto checked
			    = append_random_bits( context, operation.random_bits, result.sources );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			return result;
		}
	}

	std::span<const instruction_rule> convert_rules()
	{
		return rules;
	}

	instruction_view describe( const convert& value )
	{
		return { &rules[ 0 ], { value.destination_type, value.source_type }, 2,
		    { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const convert& operation )
	{
		const auto source
		    = context.read_operand( operation.source, operation.source_type.bits );
		const auto converted = context.resize(
		    source, operation.destination_type.bits, is_signed( operation.source_type ) );
		return context.assign_relaxed(
		    operation.destination.id, converted, operation.destination_type );
	}

	instruction_view describe( const float_convert& value )
	{
		return { &rules[ std::to_underlying( rule_of( value ) ) ],
		    { value.destination_type, value.source_type }, 2,
		    { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const float_convert& operation )
	{
		if ( auto checked = check_modifiers( operation ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const auto destination = operation.destination_type;
		auto source = operation.source_type;
		if ( exact_operands( rule_of( operation ) ) )
		{
			if ( auto checked
			    = context.check_operand( operation.source, exact, source );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( operation.low_source )
			{
				if ( auto checked
				    = context.check_operand( *operation.low_source, exact, source );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
		}
		// sm_120 ignores .ftz for these directed conversions. Flushing the input
		// in CUDA before rounding would change the result.
		const bool directed_flush = destination == binary16 && source == single
		    && operation.flush_subnormal && operation.rounding
		    && ( operation.rounding->mode == convert_rounding::toward_negative
		        || operation.rounding->mode == convert_rounding::toward_positive );
		if ( directed_flush || operation.positive_zero
		    || ( operation.rounding
		        && operation.rounding->mode == convert_rounding::stochastic ) )
		{
			return lower_instruction( context, operation );
		}
		auto read = context.read_operand( operation.source, source );
		if ( !read )
		{
			return std::unexpected( std::move( read.error() ) );
		}
		auto value = *read;
		const auto rounding = operation.rounding ? rounding_of( operation.rounding->mode )
		                                         : ir::conversion_rounding::nearest_even;
		const bool flush = operation.flush_subnormal.has_value();
		if ( is_pair( destination ) )
		{
			const auto format = format_of( destination );
			const auto low = context.read_operand( *operation.low_source, source );
			if ( !low )
			{
				return std::unexpected( std::move( low.error() ) );
			}
			const auto narrow = [ & ]( ir::expression_id lane )
			{
				return context.resize(
				    saturate_narrow( context, operation,
				        context.append( ir::width::b16,
				            ir::float_convert{ lane, rounding, false, format } ),
				        format ),
				    32 );
			};
			const auto high = context.append( ir::width::b32,
			    ir::shift_left{ narrow( value ), context.constant( 32, 16 ) } );
			return lift_context::assign( operation.destination.id,
			    context.append(
			        ir::width::b32, ir::bitwise_or{ narrow( *low ), high } ) );
		}
		if ( is_brain( source ) )
		{
			if ( is_brain( destination ) )
			{
				if ( operation.rounding )
				{
					value = context.append( ir::width::b16,
					    ir::float_round_integral{
					        value, rounding, ir::half_format::bfloat16 } );
				}
				else
				{
					// cvt.bf16.bf16 canonicalizes NaN like the binary32 view does.
					const auto canonical = context.append( ir::width::b32,
					    ir::float_canonicalize_nan{
					        widen_brain( context, value ) } );
					value = context.resize(
					    context.append( ir::width::b32,
					        ir::shift_right_logical{
					            canonical, context.constant( 32, 16 ) } ),
					    16 );
				}
				return lift_context::assign( operation.destination.id, value );
			}
			// bf16 is the upper half of a binary32 value; hardware keeps NaN payloads.
			value = widen_brain( context, value );
			source = single;
			if ( destination == single )
			{
				if ( flush )
				{
					value = context.append(
					    ir::width::b32, ir::float_flush_subnormal{ value } );
				}
				return lift_context::assign( operation.destination.id, value );
			}
		}
		else if ( is_brain( destination ) )
		{
			if ( source == binary16 )
			{
				value = context.append( ir::width::b32,
				    ir::float_convert{
				        value, ir::conversion_rounding::nearest_even } );
				source = single;
			}
			if ( !is_float( source ) )
			{
				value = context.resize( value,
				    std::max<unsigned>( source.bits, 32 ), is_signed( source ) );
				value = context.append( ir::width::b16,
				    ir::integer_to_float{ value, rounding, is_signed( source ),
				        ir::half_format::bfloat16 } );
			}
			else
			{
				if ( flush )
				{
					value = context.append(
					    ir::width::b32, ir::float_flush_subnormal{ value } );
				}
				value = context.append( ir::width::b16,
				    ir::float_convert{
				        value, rounding, false, ir::half_format::bfloat16 } );
			}
			value = saturate_narrow(
			    context, operation, value, ir::half_format::bfloat16 );
			return lift_context::assign( operation.destination.id, value );
		}
		const auto result = width_of( destination.bits );
		if ( flush && source == single )
		{
			value
			    = context.append( ir::width::b32, ir::float_flush_subnormal{ value } );
		}
		if ( !is_float( source ) )
		{
			value = context.resize(
			    value, std::max<unsigned>( source.bits, 32 ), is_signed( source ) );
			value = context.append(
			    result, ir::integer_to_float{ value, rounding, is_signed( source ) } );
		}
		else if ( !is_float( destination ) )
		{
			value = context.append( result,
			    ir::float_to_integer{ value, rounding, is_signed( destination ) } );
		}
		else if ( operation.rounding && operation.rounding->integral )
		{
			value
			    = context.append( result, ir::float_round_integral{ value, rounding } );
		}
		else if ( destination.bits != source.bits )
		{
			value = context.append( result,
			    ir::float_convert{ value, rounding,
			        flush && destination == single && source.bits == 64 } );
		}
		else if ( destination.bits == 16 && !operation.saturate )
		{
			value = context.append( result, ir::float_canonicalize_nan{ value } );
		}
		if ( operation.saturate && is_float( destination ) )
		{
			value = context.append( result, ir::float_clamp_unit{ value } );
		}
		if ( destination == binary16 )
		{
			value = saturate_narrow(
			    context, operation, value, ir::half_format::binary16 );
		}
		return context.assign_relaxed( operation.destination.id, value, destination );
	}

	instruction_view describe( const narrow_convert& value )
	{
		return { &rules[ modifier_rule_of( value ) ], {}, 0,
		    { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const narrow_convert& operation )
	{
		const auto destination = operation.destination_format;
		const auto source = operation.source_format;
		const auto name = "'cvt." + std::string( narrow_name( destination ) ) + "."
		    + std::string( narrow_name( source ) ) + "'";
		const auto row = narrow_rule_of( operation );
		if ( row == std::to_underlying( rule_index::invalid_narrow ) )
		{
			return lift_context::failure(
			    operation.opcode_span, name + " is not a supported conversion" );
		}
		if ( auto checked = check_narrow( operation, name ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( rules[ row ].architecture == 89 )
		{
			const auto& header = context.program().header;
			if ( find_target( header.target )->architecture < 90
			    && isa_version{ header.version_major, header.version_minor }
			        < isa_version{ 8, 1 } )
			{
				return lift_context::failure( operation.opcode_span,
				    name + " requires PTX 8.1 or newer on sm_89" );
			}
		}
		if ( auto checked = context.check_operand(
		         operation.destination, exact, storage_of( destination ) );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( needs_instruction( operation ) )
		{
			return lower_instruction( context, operation );
		}
		if ( auto checked = check_narrow_operand( context, operation.source, source );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		auto read = context.read_operand( operation.source, storage_of( source ) );
		if ( !read )
		{
			return std::unexpected( std::move( read.error() ) );
		}
		const auto value = *read;
		const auto mode = operation.rounding->mode;
		const bool finite = operation.saturate_finite.has_value();
		const bool relu = operation.relu.has_value();
		ir::expression_id result;
		if ( destination == narrow_format::tf32 )
		{
			const auto rounding = mode == convert_rounding::nearest_away
			    ? ir::tf32_rounding::nearest_away
			    : mode == convert_rounding::toward_zero
			    ? ir::tf32_rounding::toward_zero
			    : ir::tf32_rounding::nearest_even;
			result = context.append(
			    ir::width::b32, ir::tf32_convert{ value, rounding, finite, relu } );
		}
		else if ( is_wide( source ) )
		{
			auto low = value;
			if ( operation.low_source )
			{
				if ( auto checked = check_narrow_operand(
				         context, *operation.low_source, source );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				auto low_read
				    = context.read_operand( *operation.low_source, single );
				if ( !low_read )
				{
					return std::unexpected( std::move( low_read.error() ) );
				}
				low = *low_read;
			}
			const auto packed = source == narrow_format::f32
			    ? ir::narrow_source::binary32
			    : source == narrow_format::f16x2 ? ir::narrow_source::binary16x2
			                                     : ir::narrow_source::bfloat16x2;
			result = context.append(
			    destination == narrow_format::e2m1x2 ? ir::width::b8 : ir::width::b16,
			    ir::narrow_pack{ value, low, packed, ir_format( destination ),
			        rounding_of( mode ), finite, relu } );
		}
		else
		{
			const auto format = destination == narrow_format::bf16x2
			    ? ir::half_format::bfloat16
			    : ir::half_format::binary16;
			result = context.append( ir::width::b32,
			    ir::narrow_unpack{ value, ir_format( source ), format } );
			if ( finite )
			{
				result = context.append(
				    ir::width::b32, ir::float_saturate_finite{ result, format } );
			}
			if ( relu )
			{
				result = context.append(
				    ir::width::b32, ir::float_relu{ result, format } );
			}
		}
		return lift_context::assign( operation.destination.id, result );
	}
}
