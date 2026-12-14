#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		enum class float_base : std::uint8_t
		{
			add,
			sub,
			mul,
			fma,
			mad,
			div,
			rcp,
			sqrt,
			rsqrt,
			sin,
			cos,
			lg2,
			ex2,
			tanh,
			min,
			max,
			neg,
			abs,
			copysign,
			testp,
		};

		constexpr std::array<std::string_view, 20> base_names{ "add", "sub", "mul", "fma",
		    "mad", "div", "rcp", "sqrt", "rsqrt", "sin", "cos", "lg2", "ex2", "tanh", "min",
		    "max", "neg", "abs", "copysign", "testp" };
		constexpr std::array<std::string_view, 7> mode_names{
		    "", "rn", "rz", "rm", "rp", "approx", "full" };
		constexpr std::array<std::string_view, 6> property_names{
		    "finite", "infinite", "number", "notanumber", "normal", "subnormal" };

		constexpr std::array binary_bases{ float_base::add, float_base::sub,
		    float_base::mul, float_base::div, float_base::min, float_base::max,
		    float_base::copysign };
		constexpr std::array unary_bases{ float_base::neg, float_base::abs, float_base::rcp,
		    float_base::sqrt, float_base::rsqrt, float_base::sin, float_base::cos,
		    float_base::lg2, float_base::ex2, float_base::tanh };

		constexpr type_set float32{ class_bit( type_class::floating_point ), 32, 32 };
		constexpr type_set float64{ class_bit( type_class::floating_point ), 64, 64 };

		constexpr operand_role binary_roles[]{ exact, exact, exact };
		constexpr operand_role unary_roles[]{ exact, exact };
		constexpr operand_role fused_roles[]{ exact, exact, exact, exact };
		constexpr operand_role test_roles[]{ predicate, exact };

		// `three` is min/max with a third input, `pair` the `.f32x2` type.
		struct spelling
		{
			float_base base{};
			float_modifiers modifiers;
			float_property property{};
			unsigned bits{};
			bool three{};
			bool pair{};
		};

		constexpr bool same_spelling( const spelling& left, const spelling& right )
		{
			return left.base == right.base
			    && left.modifiers.mode == right.modifiers.mode
			    && left.modifiers.cycles == right.modifiers.cycles
			    && left.modifiers.flush_subnormals == right.modifiers.flush_subnormals
			    && left.modifiers.saturate == right.modifiers.saturate
			    && left.modifiers.propagate_nan == right.modifiers.propagate_nan
			    && left.modifiers.xor_sign_absolute == right.modifiers.xor_sign_absolute
			    && left.modifiers.absolute == right.modifiers.absolute
			    && left.property == right.property && left.bits == right.bits
			    && left.three == right.three && left.pair == right.pair;
		}

		constexpr std::size_t spelling_count = 263;

		constexpr auto spellings = []
		{
			using enum float_mode;
			std::array<spelling, spelling_count> result{};
			std::size_t count = 0;
			const auto push = [ & ]( float_base base, float_mode mode, bool flush,
			                      bool saturate, bool propagate_nan, unsigned bits )
			{
				result[ count++ ] = { base,
				    { .mode = mode,
				        .cycles = false,
				        .flush_subnormals = flush,
				        .saturate = saturate,
				        .propagate_nan = propagate_nan,
				        .xor_sign_absolute = false,
				        .absolute = false },
				    {}, bits };
			};
			constexpr float_mode roundings[]{
			    nearest_even, toward_zero, toward_negative, toward_positive };
			constexpr float_mode optional_roundings[]{
			    implicit, nearest_even, toward_zero, toward_negative, toward_positive };
			for ( const auto base :
			    { float_base::add, float_base::sub, float_base::mul } )
			{
				for ( const auto mode : optional_roundings )
				{
					for ( const bool flush : { false, true } )
					{
						for ( const bool saturate : { false, true } )
						{
							push( base, mode, flush, saturate, false,
							    32 );
						}
					}
				}
				for ( const auto mode : optional_roundings )
				{
					push( base, mode, false, false, false, 64 );
				}
			}
			for ( const auto base : { float_base::fma, float_base::mad } )
			{
				for ( const auto mode : roundings )
				{
					for ( const bool flush : { false, true } )
					{
						for ( const bool saturate : { false, true } )
						{
							push( base, mode, flush, saturate, false,
							    32 );
						}
					}
				}
				for ( const auto mode : roundings )
				{
					push( base, mode, false, false, false, 64 );
				}
			}
			for ( const auto base :
			    { float_base::div, float_base::rcp, float_base::sqrt } )
			{
				for ( const auto mode : roundings )
				{
					for ( const bool flush : { false, true } )
					{
						push( base, mode, flush, false, false, 32 );
					}
				}
				if ( base == float_base::div )
				{
					for ( const auto mode : { approximate, full_range } )
					{
						for ( const bool flush : { false, true } )
						{
							push( base, mode, flush, false, false, 32 );
						}
					}
				}
				if ( base == float_base::rcp )
				{
					push( base, approximate, false, false, false, 32 );
					push( base, approximate, true, false, false, 32 );
				}
				for ( const auto mode : roundings )
				{
					push( base, mode, false, false, false, 64 );
				}
			}
			push( float_base::rsqrt, approximate, false, false, false, 32 );
			push( float_base::rsqrt, approximate, true, false, false, 32 );
			push( float_base::rsqrt, approximate, false, false, false, 64 );
			for ( const auto base :
			    { float_base::sin, float_base::cos, float_base::lg2, float_base::ex2 } )
			{
				push( base, approximate, false, false, false, 32 );
				push( base, approximate, true, false, false, 32 );
			}
			for ( const auto base : { float_base::sin, float_base::cos } )
			{
				push( base, approximate, true, false, false, 32 );
				result[ count - 1 ].modifiers.cycles = true;
			}
			push( float_base::tanh, approximate, false, false, false, 32 );
			for ( const auto base : { float_base::min, float_base::max } )
			{
				for ( const bool flush : { false, true } )
				{
					for ( const bool propagate_nan : { false, true } )
					{
						push( base, implicit, flush, false, propagate_nan,
						    32 );
					}
				}
				push( base, implicit, false, false, false, 64 );
				for ( const bool flush : { false, true } )
				{
					for ( const bool propagate_nan : { false, true } )
					{
						push( base, implicit, flush, false, propagate_nan,
						    32 );
						result[ count - 1 ].modifiers.xor_sign_absolute
						    = true;
					}
				}
			}
			// PTX ISA 9.7.3.11-12: three inputs (PTX 8.8, sm_100).
			for ( const auto base : { float_base::min, float_base::max } )
			{
				for ( const bool flush : { false, true } )
				{
					for ( const bool propagate_nan : { false, true } )
					{
						for ( const bool absolute : { false, true } )
						{
							push( base, implicit, flush, false,
							    propagate_nan, 32 );
							result[ count - 1 ].modifiers.absolute
							    = absolute;
							result[ count - 1 ].three = true;
						}
					}
				}
			}
			// PTX ISA 9.7.3.3-6: .f32x2 (PTX 8.6, sm_100).
			for ( const auto base :
			    { float_base::add, float_base::sub, float_base::mul } )
			{
				for ( const auto mode : optional_roundings )
				{
					for ( const bool flush : { false, true } )
					{
						push( base, mode, flush, false, false, 32 );
						result[ count - 1 ].pair = true;
					}
				}
			}
			for ( const auto mode : roundings )
			{
				for ( const bool flush : { false, true } )
				{
					push( float_base::fma, mode, flush, false, false, 32 );
					result[ count - 1 ].pair = true;
				}
			}
			for ( const auto base : { float_base::neg, float_base::abs } )
			{
				push( base, implicit, false, false, false, 32 );
				push( base, implicit, true, false, false, 32 );
				push( base, implicit, false, false, false, 64 );
			}
			push( float_base::copysign, implicit, false, false, false, 32 );
			push( float_base::copysign, implicit, false, false, false, 64 );
			for ( std::size_t property = 0; property < property_names.size();
			    ++property )
			{
				for ( const unsigned bits : { 32u, 64u } )
				{
					push( float_base::testp, implicit, false, false, false,
					    bits );
					result[ count - 1 ].property
					    = static_cast<float_property>( property );
				}
			}
			if ( count != spelling_count )
			{
				std::unreachable();
			}
			return result;
		}();

		constexpr auto names = []
		{
			std::array<std::array<char, 32>, spelling_count> result{};
			for ( std::size_t index = 0; index < spelling_count; ++index )
			{
				const auto& item = spellings[ index ];
				auto& text = result[ index ];
				std::size_t length = 0;
				const auto append = [ & ]( std::string_view part )
				{
					for ( const char character : part )
					{
						text[ length++ ] = character;
					}
				};
				append( base_names[ std::to_underlying( item.base ) ] );
				if ( item.modifiers.mode != float_mode::implicit )
				{
					append( "." );
					append( mode_names[ std::to_underlying(
					    item.modifiers.mode ) ] );
				}
				if ( item.modifiers.cycles )
				{
					append( ".2pi" );
				}
				if ( item.modifiers.flush_subnormals )
				{
					append( ".ftz" );
				}
				if ( item.modifiers.saturate )
				{
					append( ".sat" );
				}
				if ( item.modifiers.propagate_nan )
				{
					append( ".NaN" );
				}
				if ( item.modifiers.xor_sign_absolute )
				{
					append( ".xorsign.abs" );
				}
				if ( item.modifiers.absolute )
				{
					append( ".abs" );
				}
				if ( item.pair )
				{
					append( ".f32x2" );
				}
				if ( item.base == float_base::testp )
				{
					append( "." );
					append(
					    property_names[ std::to_underlying( item.property ) ] );
				}
			}
			return result;
		}();

		constexpr std::span<const operand_role> roles_of( const spelling& item )
		{
			if ( item.three )
			{
				return fused_roles;
			}
			switch ( item.base )
			{
			case float_base::fma:
			case float_base::mad:
				return fused_roles;
			case float_base::testp:
				return test_roles;
			case float_base::rcp:
			case float_base::sqrt:
			case float_base::rsqrt:
			case float_base::sin:
			case float_base::cos:
			case float_base::lg2:
			case float_base::ex2:
			case float_base::tanh:
			case float_base::neg:
			case float_base::abs:
				return unary_roles;
			default:
				return binary_roles;
			}
		}

		// PTX ISA 9.7.3: f64 forms need sm_13. Without .ftz, sm_1x flushes f32 subnormals, so
		// f32 forms whose meaning differs on sm_1x need sm_20 like their .rm/.rp roundings.
		constexpr isa_version version_of( const spelling& item )
		{
			if ( item.three )
			{
				return { 8, 8 };
			}
			if ( item.pair )
			{
				return { 8, 6 };
			}
			const bool single = item.bits == 32;
			switch ( item.base )
			{
			case float_base::fma:
			case float_base::mad:
				return single ? isa_version{ 2, 0 } : isa_version{ 1, 4 };
			case float_base::rcp:
			case float_base::sqrt:
				return item.modifiers.mode == float_mode::approximate
				        || ( !single
				            && item.modifiers.mode == float_mode::nearest_even )
				    ? isa_version{ 1, 4 }
				    : isa_version{ 2, 0 };
			case float_base::sin:
			case float_base::cos:
				return item.modifiers.cycles ? isa_version{ 9, 5 }
				                             : isa_version{ 1, 4 };
			case float_base::div:
			case float_base::rsqrt:
			case float_base::lg2:
			case float_base::ex2:
				return { 1, 4 };
			case float_base::tanh:
				return { 7, 0 };
			case float_base::min:
			case float_base::max:
				if ( item.modifiers.xor_sign_absolute )
				{
					return { 7, 2 };
				}
				return item.modifiers.propagate_nan ? isa_version{ 7, 0 }
				                                    : isa_version{ 1, 0 };
			case float_base::copysign:
			case float_base::testp:
				return { 2, 0 };
			default:
				return { 1, 0 };
			}
		}

		constexpr unsigned architecture_of( const spelling& item )
		{
			if ( item.three || item.pair )
			{
				return 100;
			}
			const auto mode = item.modifiers.mode;
			const bool directed = mode == float_mode::toward_negative
			    || mode == float_mode::toward_positive;
			switch ( item.base )
			{
			case float_base::add:
			case float_base::sub:
			case float_base::mul:
				if ( item.bits == 64 )
				{
					return 13;
				}
				return directed || !item.modifiers.flush_subnormals ? 20 : 10;
			case float_base::div:
			case float_base::rcp:
			case float_base::sqrt:
				if ( mode == float_mode::approximate
				    || mode == float_mode::full_range )
				{
					return item.modifiers.flush_subnormals ? 10 : 20;
				}
				return item.bits == 64 && mode == float_mode::nearest_even ? 13
				                                                           : 20;
			case float_base::fma:
			case float_base::mad:
				return item.bits == 64 ? 13 : 20;
			case float_base::rsqrt:
				if ( item.bits == 64 )
				{
					return 13;
				}
				return item.modifiers.flush_subnormals ? 10 : 20;
			case float_base::tanh:
				return 75;
			case float_base::min:
			case float_base::max:
				if ( item.modifiers.xor_sign_absolute )
				{
					return 86;
				}
				if ( item.modifiers.propagate_nan )
				{
					return 80;
				}
				[[fallthrough]];
			case float_base::neg:
			case float_base::abs:
				if ( item.bits == 64 )
				{
					return 13;
				}
				[[fallthrough]];
			default:
				return item.modifiers.flush_subnormals ? 10 : 20;
			}
		}

		constexpr auto rules = []
		{
			std::array<instruction_rule, spelling_count> result{};
			for ( std::size_t index = 0; index < spelling_count; ++index )
			{
				const auto& item = spellings[ index ];
				result[ index ] = { std::string_view( names[ index ].data() ),
				    item.bits == 64 ? float64 : float32, roles_of( item ),
				    version_of( item ), architecture_of( item ) };
			}
			return result;
		}();

		const instruction_rule& rule_for( float_base base, const float_modifiers& modifiers,
		    float_property property, scalar_type type, bool three = false,
		    bool pair = false )
		{
			const auto find = [ & ]( unsigned bits )
			{
				const spelling key{ base, modifiers, property, bits, three, pair };
				return std::ranges::find_if( spellings,
				    [ & ]( const spelling& item )
				    { return same_spelling( item, key ); } );
			};
			auto found = find( type.bits );
			if ( found == spellings.end() )
			{
				found = find( 32 );
			}
			return rules[ static_cast<std::size_t>( found - spellings.begin() ) ];
		}

		ir::float_rounding rounding_of( float_mode mode )
		{
			switch ( mode )
			{
			case float_mode::implicit:
			case float_mode::nearest_even:
				return ir::float_rounding::nearest_even;
			case float_mode::toward_zero:
				return ir::float_rounding::toward_zero;
			case float_mode::toward_negative:
				return ir::float_rounding::toward_negative;
			case float_mode::toward_positive:
				return ir::float_rounding::toward_positive;
			case float_mode::approximate:
			case float_mode::full_range:
				break;
			}
			std::unreachable();
		}

		std::uint64_t sign_bit( unsigned bits )
		{
			return std::uint64_t{ 1 } << ( bits - 1 );
		}

		std::uint64_t infinity_bits( unsigned bits )
		{
			return bits == 64 ? 0x7ff0000000000000ull : 0x7f800000ull;
		}

		std::uint64_t smallest_normal_bits( unsigned bits )
		{
			return bits == 64 ? 0x0010000000000000ull : 0x00800000ull;
		}

		ir::expression_id copy_sign( lift_context& context, unsigned bits,
		    ir::expression_id sign_source, ir::expression_id magnitude_source )
		{
			const auto width = width_of( bits );
			const auto magnitude = context.append( width,
			    ir::bitwise_and{
			        magnitude_source, context.constant( bits, ~sign_bit( bits ) ) } );
			const auto sign = context.append( width,
			    ir::bitwise_and{
			        sign_source, context.constant( bits, sign_bit( bits ) ) } );
			return context.append( width, ir::bitwise_or{ magnitude, sign } );
		}

		ir::expression_id test_property( lift_context& context, float_property property,
		    unsigned bits, ir::expression_id value )
		{
			const auto width = width_of( bits );
			const auto infinity = infinity_bits( bits );
			const auto smallest = smallest_normal_bits( bits );
			const auto magnitude = context.append( width,
			    ir::bitwise_and{ value, context.constant( bits, ~sign_bit( bits ) ) } );
			const auto compare = [ & ]( ir::comparison relation, ir::expression_id left,
			                         std::uint64_t right )
			{
				return context.append( ir::width::b1,
				    ir::compare{
				        relation, left, context.constant( bits, right ) } );
			};
			const auto offset = [ & ]( std::uint64_t amount )
			{
				return context.append( width,
				    ir::subtract{ magnitude, context.constant( bits, amount ) } );
			};
			switch ( property )
			{
			case float_property::finite:
				return compare( ir::comparison::ult, magnitude, infinity );
			case float_property::infinite:
				return compare( ir::comparison::eq, magnitude, infinity );
			case float_property::number:
				return compare( ir::comparison::ule, magnitude, infinity );
			case float_property::not_a_number:
				return compare( ir::comparison::ugt, magnitude, infinity );
			case float_property::normal:
			{
				const auto zero = compare( ir::comparison::eq, magnitude, 0 );
				const auto normal = compare(
				    ir::comparison::ult, offset( smallest ), infinity - smallest );
				return context.append(
				    ir::width::b1, ir::bitwise_or{ zero, normal } );
			}
			case float_property::subnormal:
				return compare( ir::comparison::ult, offset( 1 ), smallest - 1 );
			}
			std::unreachable();
		}

		ir::expression_id saturate( lift_context& context, const float_modifiers& modifiers,
		    ir::expression_id value )
		{
			return modifiers.saturate
			    ? context.append( ir::width::b32, ir::float_saturate{ value } )
			    : value;
		}

		// ptxas accepts only `.b64` registers for `.f32x2` operands.
		check_result check_pair_register(
		    const lift_context& context, register_id id, source_span span )
		{
			if ( context.register_type( id ).kind == type_class::bit )
			{
				return {};
			}
			return lift_context::failure( span, "expected a .b64 register" );
		}

		check_result check_pair_operands( const lift_context& context,
		    const register_operand& destination,
		    std::initializer_list<const operand*> sources )
		{
			if ( auto checked
			    = check_pair_register( context, destination.id, destination.span );
			    !checked )
			{
				return checked;
			}
			for ( const auto* source : sources )
			{
				const auto* reg = std::get_if<register_id>( &source->value );
				if ( !reg )
				{
					return lift_context::failure(
					    source->span, "expected a .b64 register" );
				}
				if ( auto checked
				    = check_pair_register( context, *reg, source->span );
				    !checked )
				{
					return checked;
				}
			}
			return {};
		}

		// PTX ISA 9.7.3.11-12: the third input combines with the extremum of the first two;
		// `.abs` applies to every input first.
		lower_result lower_three_inputs(
		    lift_context& context, const float_binary& operation )
		{
			const auto& modifiers = operation.modifiers;
			std::array<ir::expression_id, 3> values{};
			for ( std::size_t index = 0; index < values.size(); ++index )
			{
				const auto& source = index == 0 ? operation.left
				    : index == 1                ? operation.right
				                                : *operation.third;
				const auto value = context.read_operand( source, operation.type );
				if ( !value )
				{
					return std::unexpected( value.error() );
				}
				values[ index ] = modifiers.absolute
				    ? context.append( ir::width::b32,
				          ir::float_absolute{ modifiers.flush_subnormals, *value } )
				    : *value;
			}
			const bool maximum = operation.operation == float_binary_operation::maximum;
			const auto first = context.append( ir::width::b32,
			    ir::float_extremum{ maximum, modifiers.propagate_nan,
			        modifiers.flush_subnormals, false, values[ 0 ], values[ 1 ] } );
			return lift_context::assign( operation.destination.id,
			    context.append( ir::width::b32,
			        ir::float_extremum{ maximum, modifiers.propagate_nan,
			            modifiers.flush_subnormals, false, first, values[ 2 ] } ) );
		}

		ir::float_function approximate_function( const float_unary& operation )
		{
			const bool cycles = operation.modifiers.cycles;
			switch ( operation.operation )
			{
			case float_unary_operation::reciprocal:
				return ir::float_function::reciprocal;
			case float_unary_operation::sine:
				return cycles ? ir::float_function::sine_cycles
				              : ir::float_function::sine;
			case float_unary_operation::cosine:
				return cycles ? ir::float_function::cosine_cycles
				              : ir::float_function::cosine;
			default:
				return static_cast<ir::float_function>(
				    std::to_underlying( operation.operation )
				    - std::to_underlying(
				        float_unary_operation::reciprocal_square_root ) );
			}
		}
	}

	std::span<const instruction_rule> float_arithmetic_rules()
	{
		return rules;
	}

	instruction_view describe( const float_binary& value )
	{
		const auto& rule = rule_for( binary_bases[ std::to_underlying( value.operation ) ],
		    value.modifiers, {}, value.type, value.third.has_value(), value.pair );
		if ( value.pair )
		{
			return { &rule, { scalar_type{ type_class::bit, 64 } }, 0,
			    { &value.destination, &value.left, &value.right } };
		}
		if ( value.third )
		{
			return { &rule, { value.type }, 1,
			    { &value.destination, &value.left, &value.right, &*value.third } };
		}
		return {
		    &rule, { value.type }, 1, { &value.destination, &value.left, &value.right } };
	}

	instruction_view describe( const float_unary& value )
	{
		return { &rule_for( unary_bases[ std::to_underlying( value.operation ) ],
		             value.modifiers, {}, value.type ),
		    { value.type }, 1, { &value.destination, &value.source } };
	}

	instruction_view describe( const float_multiply_add& value )
	{
		const auto& rule = rule_for( value.mad_spelling ? float_base::mad : float_base::fma,
		    value.modifiers, {}, value.type, false, value.pair );
		return { &rule, { value.pair ? scalar_type{ type_class::bit, 64 } : value.type },
		    value.pair ? 0u : 1u,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	instruction_view describe( const float_test& value )
	{
		return { &rule_for( float_base::testp, {}, value.property, value.type ),
		    { value.type }, 1, { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const float_binary& operation )
	{
		if ( operation.third )
		{
			return lower_three_inputs( context, operation );
		}
		if ( operation.pair )
		{
			if ( auto checked = check_pair_operands( context, operation.destination,
			         { &operation.left, &operation.right } );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			const auto left = context.read_operand( operation.left, 64 );
			const auto right = context.read_operand( operation.right, 64 );
			return lift_context::assign( operation.destination.id,
			    context.append( ir::width::b64,
			        ir::float_pair_binary{
			            static_cast<ir::float_binary_operation>( operation.operation ),
			            rounding_of( operation.modifiers.mode ),
			            operation.modifiers.flush_subnormals, left, right } ) );
		}
		const auto bits = operation.type.bits;
		const auto width = width_of( bits );
		const auto left = context.read_operand( operation.left, operation.type );
		if ( !left )
		{
			return std::unexpected( left.error() );
		}
		const auto right = context.read_operand( operation.right, operation.type );
		if ( !right )
		{
			return std::unexpected( right.error() );
		}
		const auto& modifiers = operation.modifiers;
		ir::expression_id value;
		switch ( operation.operation )
		{
		case float_binary_operation::add:
		case float_binary_operation::subtract:
		case float_binary_operation::multiply:
		case float_binary_operation::divide:
			value = modifiers.mode == float_mode::approximate
			        || modifiers.mode == float_mode::full_range
			    ? context.append( width,
			          ir::float_approximate_divide{
			              modifiers.mode == float_mode::full_range,
			              modifiers.flush_subnormals, *left, *right } )
			    : context.append( width,
			          ir::float_binary{ static_cast<ir::float_binary_operation>(
			                                operation.operation ),
			              rounding_of( modifiers.mode ), modifiers.flush_subnormals,
			              *left, *right } );
			break;
		case float_binary_operation::minimum:
		case float_binary_operation::maximum:
			value = context.append( width,
			    ir::float_extremum{
			        operation.operation == float_binary_operation::maximum,
			        modifiers.propagate_nan, modifiers.flush_subnormals,
			        modifiers.xor_sign_absolute, *left, *right } );
			break;
		case float_binary_operation::copy_sign:
			value = copy_sign( context, bits, *left, *right );
			break;
		}
		return lift_context::assign(
		    operation.destination.id, saturate( context, modifiers, value ) );
	}

	lower_result lower( lift_context& context, const float_unary& operation )
	{
		const auto width = width_of( operation.type.bits );
		const auto source = context.read_operand( operation.source, operation.type );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		const auto& modifiers = operation.modifiers;
		ir::expression_id value;
		switch ( operation.operation )
		{
		case float_unary_operation::negate:
			value = context.append(
			    width, ir::float_negate{ modifiers.flush_subnormals, *source } );
			break;
		case float_unary_operation::absolute:
			value = context.append(
			    width, ir::float_absolute{ modifiers.flush_subnormals, *source } );
			break;
		case float_unary_operation::reciprocal:
		case float_unary_operation::square_root:
			if ( modifiers.mode != float_mode::approximate )
			{
				value = context.append( width,
				    ir::float_unary{
				        operation.operation == float_unary_operation::reciprocal
				            ? ir::float_unary_operation::reciprocal
				            : ir::float_unary_operation::square_root,
				        rounding_of( modifiers.mode ), modifiers.flush_subnormals,
				        *source } );
				break;
			}
			[[fallthrough]];
		default:
			value = context.append( width,
			    ir::float_approximate{ approximate_function( operation ),
			        modifiers.flush_subnormals, *source } );
			break;
		}
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const float_multiply_add& operation )
	{
		if ( operation.pair )
		{
			if ( auto checked = check_pair_operands( context, operation.destination,
			         { &operation.left, &operation.right, &operation.addend } );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			const auto left = context.read_operand( operation.left, 64 );
			const auto right = context.read_operand( operation.right, 64 );
			const auto addend = context.read_operand( operation.addend, 64 );
			return lift_context::assign( operation.destination.id,
			    context.append( ir::width::b64,
			        ir::float_pair_fused_multiply_add{
			            rounding_of( operation.modifiers.mode ),
			            operation.modifiers.flush_subnormals, left, right, addend } ) );
		}
		const auto left = context.read_operand( operation.left, operation.type );
		if ( !left )
		{
			return std::unexpected( left.error() );
		}
		const auto right = context.read_operand( operation.right, operation.type );
		if ( !right )
		{
			return std::unexpected( right.error() );
		}
		const auto addend = context.read_operand( operation.addend, operation.type );
		if ( !addend )
		{
			return std::unexpected( addend.error() );
		}
		const auto& modifiers = operation.modifiers;
		const auto value = context.append( width_of( operation.type.bits ),
		    ir::float_fused_multiply_add{ rounding_of( modifiers.mode ),
		        modifiers.flush_subnormals, *left, *right, *addend } );
		return lift_context::assign(
		    operation.destination.id, saturate( context, modifiers, value ) );
	}

	lower_result lower( lift_context& context, const float_test& operation )
	{
		const auto source = context.read_operand( operation.source, operation.type );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		return lift_context::assign( operation.destination.id,
		    test_property( context, operation.property, operation.type.bits, *source ) );
	}
}
