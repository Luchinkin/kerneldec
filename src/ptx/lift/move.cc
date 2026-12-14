#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr type_set move_types{
		    type_sets::data_classes | class_bit( type_class::predicate ), 16, 64 };
		constexpr type_set single{ class_bit( type_class::floating_point ), 32, 32 };
		constexpr type_set double_precision{
		    class_bit( type_class::floating_point ), 64, 64 };
		constexpr type_set wide_bits{ class_bit( type_class::bit ), 128, 128 };

		constexpr operand_role move_roles[]{ exact, exact };
		constexpr operand_role packed_roles[]{ exact };

		// PTX ISA 9.7.10.3 (mov.f64 requires sm_13) and 9.7.10.4 (pack and unpack; .b128
		// requires PTX 8.3 and sm_70).
		constexpr instruction_rule rules[]{
		    { "mov", move_types, move_roles },
		    { "mov", single, move_roles },
		    { "mov", double_precision, move_roles, { 1, 0 }, 13 },
		    { "mov", type_sets::bits, packed_roles },
		    { "mov", wide_bits, packed_roles, { 8, 3 }, 70 },
		    // ISA 6.4.3: vectors are at most 128 bits, with no predicate lanes.
		    { "mov.v2", type_sets::data_types, {} },
		    { "mov.v2", single, {} },
		    { "mov.v2", double_precision, {}, { 1, 0 }, 13 },
		    { "mov.v4", { type_sets::data_classes, 16, 32 }, {} },
		    { "mov.v4", single, {} },
		    { "mov", wide_bits, move_roles, { 8, 3 }, 70 },
		};

		const instruction_rule& packed_rule( scalar_type type )
		{
			return rules[ type.bits == 128 ? 4 : 3 ];
		}

		// A bit-size register makes the vector bit-compatible, but typed lanes in
		// the same braces still cannot mix integers and floating-point values.
		struct copy_types
		{
			std::optional<register_operand> first;
			bool bit_size{};
			bool integer{};
			bool floating{};
			bool special{};
			std::optional<literal_kind> literal;

			check_result add( const lift_context& context, register_id id,
			    source_span span, scalar_type type )
			{
				if ( auto checked = context.check_register(
				         { id, span }, exact, { type_class::bit, type.bits } );
				    !checked )
				{
					return checked;
				}
				if ( !first )
				{
					first = register_operand{ id, span };
				}
				const auto kind = context.register_type( id ).kind;
				bit_size |= kind == type_class::bit;
				integer |= kind == type_class::signed_integer
				    || kind == type_class::unsigned_integer;
				floating |= kind == type_class::floating_point;
				return compatible( span );
			}

			check_result compatible( source_span span ) const
			{
				if ( special && literal )
				{
					return lift_context::failure( span,
					    "cannot mix special registers and literals in a "
					    "vector" );
				}
				if ( integer && floating )
				{
					return lift_context::failure( span,
					    "cannot mix integer and floating-point vector "
					    "elements" );
				}
				return {};
			}

			check_result check(
			    const lift_context& context, scalar_type type, source_span span ) const
			{
				if ( first )
				{
					return bit_size
					    ? check_result{}
					    : context.check_register( *first, exact, type );
				}
				if ( !integer && !floating )
				{
					return lift_context::failure(
					    span, "expected at least one register in the vector" );
				}
				const unsigned width
				    = literal == literal_kind::single_precision_bits ? 32 : 64;
				if ( floating && type.kind != type_class::floating_point
				    && ( type.kind != type_class::bit || type.bits != width ) )
				{
					return lift_context::failure( span,
					    "vector literals do not match the instruction type" );
				}
				return {};
			}
		};

		using lane_values = std::array<ir::expression_id, 4>;

		// Copies use the opcode's lane type; packs infer it from the vector size.
		// Check even the sources discarded by a copy's destination sinks.
		check_result read_lanes( lift_context& context, const move_vector_source& source,
		    scalar_type type, lane_values& values, const vector_operand* destination )
		{
			copy_types inputs;
			for ( unsigned index = 0; index < source.count; ++index )
			{
				const auto& lane = source.elements[ index ];
				const bool discard
				    = destination && destination->elements[ index ].sink();
				if ( const auto* reg = std::get_if<register_operand>( &lane ) )
				{
					if ( auto checked
					    = inputs.add( context, reg->id, reg->span, type );
					    !checked )
					{
						return checked;
					}
					if ( !discard )
					{
						values[ index ] = context.read_register( reg->id );
					}
				}
				else if ( const auto* sreg
				    = std::get_if<special_register_operand>( &lane ) )
				{
					// Legacy 16-bit reads apply to copies, not to the physical
					// element widths of a packed special register.
					if ( !destination && type.bits < 32 )
					{
						return lift_context::failure( sreg->span,
						    "special-register pack elements require at "
						    "least 32 bits" );
					}
					inputs.special = inputs.integer = true;
					if ( auto checked = inputs.compatible( sreg->span );
					    !checked )
					{
						return checked;
					}
					auto value = read_special_source( context, *sreg, type );
					if ( !value )
					{
						return std::unexpected(
						    std::move( value.error() ) );
					}
					values[ index ] = *value;
				}
				else if ( const auto* literal = std::get_if<move_literal>( &lane ) )
				{
					inputs.literal = literal->value.kind;
					const bool integer
					    = inputs.literal == literal_kind::integer;
					if ( integer && type.kind == type_class::floating_point )
					{
						return lift_context::failure( literal->span,
						    "integer literals cannot be used as "
						    "floating-point operands" );
					}
					inputs.integer |= integer;
					inputs.floating |= !integer;
					if ( auto checked = inputs.compatible( literal->span );
					    !checked )
					{
						return checked;
					}
					// Packs need width-matched floating bits. Only .f32 copies
					// round binary64 literals; other copies take the low bits.
					if ( !destination || single.contains( type ) )
					{
						auto value = context.read_operand(
						    { literal->value, literal->span }, type );
						if ( !value )
						{
							return std::unexpected(
							    std::move( value.error() ) );
						}
						values[ index ] = *value;
					}
					else if ( !discard )
					{
						values[ index ] = context.constant(
						    type.bits, literal->value.value );
					}
				}
				else if ( !discard )
				{
					values[ index ] = context.constant( type.bits, 0 );
				}
			}
			// ptxas cannot infer an integer literal's width after a leading sink.
			if ( !inputs.first && !inputs.special && inputs.integer
			    && std::holds_alternative<std::monostate>( source.elements[ 0 ] ) )
			{
				return lift_context::failure( source.span,
				    "cannot infer vector type from a leading sink and integer "
				    "literals" );
			}
			return inputs.check( context, type, source.span );
		}

		lower_result copy_vector( lift_context& context, const vector_operand& destination,
		    const move_vector_source& source, scalar_type type )
		{
			if ( destination.count != 2 && destination.count != 4 )
			{
				return lift_context::failure(
				    destination.span, "expected 2 or 4 vector elements" );
			}
			if ( source.count != destination.count )
			{
				return lift_context::failure(
				    source.span, "vector sizes do not match" );
			}
			copy_types outputs;
			for ( const auto& element : destination.items() )
			{
				if ( element.id )
				{
					if ( auto checked = outputs.add(
					         context, *element.id, element.span, type );
					    !checked )
					{
						return std::unexpected(
						    std::move( checked.error() ) );
					}
				}
			}
			if ( auto checked = outputs.check( context, type, destination.span );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			lane_values values;
			if ( auto checked
			    = read_lanes( context, source, type, values, &destination );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			ir::assign_elements result;
			for ( unsigned index = 0; index < destination.count; ++index )
			{
				const auto& target = destination.elements[ index ];
				if ( !target.sink() )
				{
					result.destinations[ result.count ] = { target.id->index };
					result.values[ result.count++ ] = values[ index ];
				}
			}
			if ( result.count == 1 )
			{
				return ir::assign{ result.destinations[ 0 ], result.values[ 0 ] };
			}
			result.snapshot = true;
			return result;
		}

		// Two or four elements of one size fill the instruction type exactly.
		check_result check_shape( unsigned count, source_span span, scalar_type type )
		{
			if ( ( count != 2 && count != 4 ) || type.bits / count < 8 )
			{
				return lift_context::failure( span,
				    type.bits == 16 ? "expected 2 vector elements"
				                    : "expected 2 or 4 vector elements" );
			}
			return {};
		}

		check_result check_elements(
		    const lift_context& context, const vector_operand& elements, scalar_type type )
		{
			if ( auto checked = check_shape( elements.count, elements.span, type );
			    !checked )
			{
				return checked;
			}
			const unsigned bits = type.bits / elements.count;
			bool any_register = false;
			for ( const auto& element : elements.items() )
			{
				if ( element.sink() )
				{
					continue;
				}
				any_register = true;
				if ( auto checked
				    = context.check_register( { *element.id, element.span }, exact,
				        { type_class::bit, static_cast<std::uint8_t>( bits ) } );
				    !checked )
				{
					return checked;
				}
			}
			if ( !any_register )
			{
				return lift_context::failure(
				    elements.span, "expected at least one register in the vector" );
			}
			return {};
		}

		// The first lane occupies the low bits.
		ir::expression_id pack( lift_context& context, const lane_values& elements,
		    std::size_t first, std::size_t count, unsigned bits )
		{
			const unsigned element_bits = bits / static_cast<unsigned>( count );
			const auto type = width_of( bits );
			auto value = context.resize( elements[ first ], bits );
			for ( std::size_t index = 1; index < count; ++index )
			{
				const auto element
				    = context.resize( elements[ first + index ], bits );
				const auto amount = context.constant( 32, index * element_bits );
				value = context.append( type,
				    ir::bitwise_or{ value,
				        context.append(
				            type, ir::shift_left{ element, amount } ) } );
			}
			return value;
		}
	}

	std::span<const instruction_rule> move_rules()
	{
		return rules;
	}

	instruction_view describe( const move_value& value )
	{
		const std::size_t index = value.type.bits == 128    ? 10
		    : value.type.kind != type_class::floating_point ? 0
		    : value.type.bits == 64                         ? 2
		                                                    : 1;
		return {
		    &rules[ index ], { value.type }, 1, { &value.destination, &value.source } };
	}

	instruction_view describe( const move_pack& value )
	{
		return { &packed_rule( value.type ), { value.type }, 1, { &value.destination } };
	}

	instruction_view describe( const move_unpack& value )
	{
		if ( const auto* source = std::get_if<operand>( &value.source ) )
		{
			return { &packed_rule( value.type ), { value.type }, 1, { source } };
		}
		const bool pair = value.destination.count == 2;
		const auto index = value.type.kind != type_class::floating_point ? 0
		    : pair && value.type.bits == 64                              ? 2
		                                                                 : 1;
		return { &rules[ ( pair ? 5 : 8 ) + index ], { value.type }, 1 };
	}

	lower_result lower( lift_context& context, const move_value& operation )
	{
		const auto value = context.read_operand( operation.source, operation.type );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		return lift_context::assign( operation.destination.id, *value );
	}

	lower_result lower( lift_context& context, const move_pack& operation )
	{
		const auto& elements = operation.source;
		if ( auto checked = check_shape( elements.count, elements.span, operation.type );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const scalar_type lane_type{ type_class::bit,
		    static_cast<std::uint8_t>( operation.type.bits / elements.count ) };
		lane_values values;
		if ( auto checked = read_lanes( context, elements, lane_type, values, nullptr );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( operation.type.bits != 128 )
		{
			return lift_context::assign( operation.destination.id,
			    pack( context, values, 0, elements.count, operation.type.bits ) );
		}
		const std::size_t half = elements.count / 2;
		const auto value = context.append( ir::width::b128,
		    ir::wide_pack{ { pack( context, values, 0, half, 64 ),
		        pack( context, values, half, half, 64 ) } } );
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const move_unpack& operation )
	{
		const auto& elements = operation.destination;
		if ( const auto* copy = std::get_if<move_vector_source>( &operation.source ) )
		{
			return copy_vector( context, elements, *copy, operation.type );
		}
		const auto& scalar = std::get<operand>( operation.source );
		if ( auto checked = check_elements( context, elements, operation.type ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const bool wide_source = operation.type.bits == 128;
		const auto* source_register = std::get_if<register_id>( &scalar.value );
		if ( wide_source && source_register == nullptr )
		{
			return lift_context::failure( scalar.span, "expected a .b128 register" );
		}
		const auto source = wide_source
		    ? read_result( context.read_register( *source_register ) )
		    : context.read_operand( scalar, operation.type );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		const unsigned element_bits = operation.type.bits / elements.count;
		const std::size_t per_word = wide_source ? elements.count / 2 : elements.count;
		const unsigned word_bits = wide_source ? 64 : operation.type.bits;
		std::array<ir::expression_id, 2> words{ *source, *source };
		if ( wide_source )
		{
			words = { context.append( ir::width::b64, ir::wide_half{ *source, false } ),
			    context.append( ir::width::b64, ir::wide_half{ *source, true } ) };
		}
		const auto type = width_of( word_bits );
		ir::assign_elements result;
		for ( std::size_t index = 0; index < elements.count; ++index )
		{
			const auto& element = elements.elements[ index ];
			if ( element.sink() )
			{
				continue;
			}
			auto value = words[ index / per_word ];
			if ( index % per_word != 0 )
			{
				const auto amount
				    = context.constant( 32, ( index % per_word ) * element_bits );
				value = context.append(
				    type, ir::shift_right_logical{ value, amount } );
			}
			result.destinations[ result.count ] = { element.id->index };
			result.values[ result.count ] = context.resize( value, element_bits );
			++result.count;
		}
		if ( result.count == 1 )
		{
			return ir::assign{ result.destinations[ 0 ], result.values[ 0 ] };
		}
		return result;
	}
}
