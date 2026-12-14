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
		using type_sets::data_types;

		constexpr type_set logic_types{
		    class_bit( type_class::bit ) | class_bit( type_class::predicate ), 16, 64 };

		constexpr operand_role binary_roles[]{ exact, exact, exact };
		constexpr operand_role shift_roles[]{ exact, exact, shift_amount };
		constexpr operand_role unary_roles[]{ exact, exact };
		constexpr operand_role lookup_roles[]{ exact, exact, exact, exact };
		constexpr operand_role combined_lookup_roles[]{
		    exact, exact, exact, exact, predicate };

		constexpr type_set bit32{ class_bit( type_class::bit ), 32, 32 };
		constexpr scalar_type predicate_scalar{ type_class::predicate, 1 };

		// PTX ISA 9.7: these scalar forms date to 1.0 on all targets; lop3 (9.7.9.6) to 4.3
		// on sm_50, and its .BoolOp forms to 8.2 on sm_70.
		constexpr instruction_rule rules[]{
		    { "and", logic_types, binary_roles },
		    { "or", logic_types, binary_roles },
		    { "xor", logic_types, binary_roles },
		    { "shl", type_sets::bits, shift_roles },
		    { "shr", data_types, shift_roles },
		    { "not", logic_types, unary_roles },
		    { "lop3", bit32, lookup_roles, { 4, 3 }, 50 },
		    { "lop3.and", bit32, combined_lookup_roles, { 8, 2 }, 70 },
		    { "lop3.or", bit32, combined_lookup_roles, { 8, 2 }, 70 },
		};
		constexpr auto binary_rules = std::span( rules ).first<5>();
		constexpr const instruction_rule& not_rule = rules[ 5 ];
		constexpr const instruction_rule& lookup_rule = rules[ 6 ];
		constexpr const instruction_rule& conjunction_lookup_rule = rules[ 7 ];
		constexpr const instruction_rule& disjunction_lookup_rule = rules[ 8 ];

		// Truth tables index inputs as a * 4 + b * 2 + c, so the tables of a, b and c are:
		constexpr std::uint8_t first_table = 0xf0;
		constexpr std::uint8_t second_table = 0xcc;
		constexpr std::uint8_t third_table = 0xaa;

		enum class lookup_step : std::uint8_t
		{
			input,
			constant,
			invert,
			conjunction,
			disjunction,
			exclusive_disjunction,
		};

		struct lookup_formula
		{
			lookup_step step{};
			std::uint8_t left{};
			std::uint8_t right{};
		};

		// Increasing cost (~ costs 1, binary operators 2) makes the first formula
		// for each truth table minimal. Ties favor the costlier operand on the
		// left, then a before b before c.
		const std::array<lookup_formula, 256>& lookup_formulas()
		{
			static const auto formulas = []
			{
				constexpr unsigned unknown = ~0u;
				std::array<lookup_formula, 256> result{};
				std::array<unsigned, 256> cost{};
				cost.fill( unknown );
				for ( const auto table :
				    { first_table, second_table, third_table } )
				{
					cost[ table ] = 0;
					result[ table ] = { lookup_step::input, table, 0 };
				}
				for ( const unsigned table : { 0x00u, 0xffu } )
				{
					cost[ table ] = 0;
					result[ table ] = { lookup_step::constant, 0, 0 };
				}
				unsigned found = 5;
				for ( unsigned level = 1; found < cost.size(); ++level )
				{
					const auto offer
					    = [ & ]( unsigned table, lookup_formula formula )
					{
						if ( cost[ table ] == unknown )
						{
							cost[ table ] = level;
							result[ table ] = formula;
							++found;
						}
					};
					const auto usable = [ & ]( unsigned table )
					{
						return cost[ table ] < level
						    && result[ table ].step
						    != lookup_step::constant;
					};
					for ( unsigned operand = cost.size(); operand-- > 0; )
					{
						if ( usable( operand )
						    && cost[ operand ] + 1 == level )
						{
							offer( ~operand & 0xffu,
							    { lookup_step::invert,
							        static_cast<std::uint8_t>(
							            operand ),
							        0 } );
						}
					}
					for ( unsigned left_cost = level - 1; left_cost-- > 0; )
					{
						const auto right_cost = level - 2 - left_cost;
						if ( right_cost > left_cost )
						{
							break;
						}
						for ( unsigned left = cost.size(); left-- > 0; )
						{
							if ( !usable( left )
							    || cost[ left ] != left_cost )
							{
								continue;
							}
							for ( unsigned right = cost.size();
							    right-- > 0; )
							{
								if ( !usable( right )
								    || cost[ right ] != right_cost
								    || ( left_cost == right_cost
								        && right >= left ) )
								{
									continue;
								}
								const lookup_formula formula{
								    lookup_step::conjunction,
								    static_cast<std::uint8_t>(
								        left ),
								    static_cast<std::uint8_t>(
								        right ) };
								offer( left & right, formula );
								offer( left | right,
								    { lookup_step::disjunction,
								        formula.left,
								        formula.right } );
								offer( left ^ right,
								    { lookup_step::
								            exclusive_disjunction,
								        formula.left,
								        formula.right } );
							}
						}
					}
				}
				return result;
			}();
			return formulas;
		}

		class lookup_builder
		{
		public:
			lookup_builder( lift_context& context, const logic_lookup& operation )
			    : context_( context )
			    , operands_{ &operation.first, &operation.second, &operation.third }
			{
			}

			ir::expression_id build( std::uint8_t table )
			{
				const auto& formula = lookup_formulas()[ table ];
				switch ( formula.step )
				{
				case lookup_step::input:
					return input( table );
				case lookup_step::constant:
					return context_.constant(
					    32, table == 0 ? 0 : 0xffffffffu );
				case lookup_step::invert:
					return context_.append( ir::width::b32,
					    ir::bitwise_not{ build( formula.left ) } );
				case lookup_step::conjunction:
					return context_.append( ir::width::b32,
					    ir::bitwise_and{
					        build( formula.left ), build( formula.right ) } );
				case lookup_step::disjunction:
					return context_.append( ir::width::b32,
					    ir::bitwise_or{
					        build( formula.left ), build( formula.right ) } );
				case lookup_step::exclusive_disjunction:
					return context_.append( ir::width::b32,
					    ir::bitwise_xor{
					        build( formula.left ), build( formula.right ) } );
				}
				std::unreachable();
			}

		private:
			ir::expression_id input( std::uint8_t table )
			{
				const std::size_t index
				    = table == first_table ? 0 : ( table == second_table ? 1 : 2 );
				auto& value = values_[ index ];
				if ( !value )
				{
					value = context_.read_operand( *operands_[ index ], 32 );
				}
				return *value;
			}

			lift_context& context_;
			std::array<const operand*, 3> operands_;
			std::array<std::optional<ir::expression_id>, 3> values_{};
		};
	}

	std::span<const instruction_rule> logic_rules()
	{
		return rules;
	}

	instruction_view describe( const logic_binary& value )
	{
		return { &binary_rules[ static_cast<unsigned>( value.operation ) ], { value.type },
		    1, { &value.destination, &value.left, &value.right } };
	}

	instruction_view describe( const logic_not& value )
	{
		return { &not_rule, { value.type }, 1, { &value.destination, &value.source } };
	}

	instruction_view describe( const logic_lookup& value )
	{
		if ( !value.combination )
		{
			return { &lookup_rule, { value.type }, 1,
			    { &value.first, &value.second, &value.third, &value.table } };
		}
		return { value.combination->operation == boolean_operation::conjunction
		        ? &conjunction_lookup_rule
		        : &disjunction_lookup_rule,
		    { value.type }, 1,
		    { &value.first, &value.second, &value.third, &value.table,
		        &value.combination->predicate } };
	}

	lower_result lower( lift_context& context, const logic_binary& operation )
	{
		using enum logic_operation;
		const auto bits = operation.type.bits;
		const auto type = width_of( bits );
		const bool shift
		    = operation.operation == shift_left || operation.operation == shift_right;
		const auto left = context.read_operand( operation.left, bits );
		const auto right = context.read_operand( operation.right, shift ? 32 : bits );
		ir::expression_id value;
		switch ( operation.operation )
		{
		case bitwise_and:
			value = context.append( type, ir::bitwise_and{ left, right } );
			break;
		case bitwise_or:
			value = context.append( type, ir::bitwise_or{ left, right } );
			break;
		case bitwise_xor:
			value = context.append( type, ir::bitwise_xor{ left, right } );
			break;
		case shift_left:
			value = context.append( type, ir::shift_left{ left, right } );
			break;
		case shift_right:
			value = is_signed( operation.type )
			    ? context.append( type, ir::shift_right_arithmetic{ left, right } )
			    : context.append( type, ir::shift_right_logical{ left, right } );
			break;
		default:
			std::unreachable();
		}
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const logic_not& operation )
	{
		const auto source = context.read_operand( operation.source, operation.type.bits );
		return lift_context::assign( operation.destination.id,
		    context.append( width_of( operation.type.bits ), ir::bitwise_not{ source } ) );
	}

	lower_result lower( lift_context& context, const logic_lookup& operation )
	{
		const auto& destination = operation.destination;
		if ( !destination.sink() )
		{
			if ( auto checked = context.check_register(
			         { *destination.id, destination.span }, exact, operation.type );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		if ( operation.predicate )
		{
			if ( auto checked = context.check_register(
			         { *operation.predicate->id, operation.predicate->span }, predicate,
			         predicate_scalar );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		const auto* literal = std::get_if<immediate>( &operation.table.value );
		// ptxas keeps only the low 8 bits of larger tables; the ISA range 0..255 is enforced.
		if ( !literal || literal->kind != literal_kind::integer || literal->value > 0xff )
		{
			return lift_context::failure( operation.table.span,
			    "lop3 lookup table must be an integer constant in the range 0..255" );
		}
		const auto value = lookup_builder( context, operation )
		                       .build( static_cast<std::uint8_t>( literal->value ) );
		const auto& combination = operation.combination;
		if ( !combination )
		{
			return lift_context::assign( *destination.id, value );
		}
		auto with = context.read_operand( combination->predicate, 1 );
		if ( combination->negated )
		{
			with = context.append( ir::width::b1, ir::bitwise_not{ with } );
		}
		const auto nonzero = context.append( ir::width::b1,
		    ir::compare{ ir::comparison::ne, value, context.constant( 32, 0 ) } );
		const auto flag = combination->operation == boolean_operation::conjunction
		    ? context.append( ir::width::b1, ir::bitwise_and{ nonzero, with } )
		    : context.append( ir::width::b1, ir::bitwise_or{ nonzero, with } );
		const auto target = *operation.predicate->id;
		if ( destination.sink() )
		{
			return lift_context::assign( target, flag );
		}
		return ir::assign_pair{ { destination.id->index }, value, { target.index }, flag };
	}
}
