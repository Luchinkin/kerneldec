#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;
		using type_sets::data_types;

		constexpr type_set no_types{};
		constexpr type_set float32{ class_bit( type_class::floating_point ), 32, 32 };
		constexpr type_set float64{ class_bit( type_class::floating_point ), 64, 64 };
		constexpr type_set binary16_types{
		    class_bit( type_class::floating_point ), 16, 16 };
		constexpr type_set binary16_pair_types{
		    class_bit( type_class::half_pair ), 32, 32 };
		constexpr type_set bfloat16_types{ class_bit( type_class::brain_float ), 16, 16 };
		constexpr type_set bfloat16_pair_types{
		    class_bit( type_class::brain_float_pair ), 32, 32 };

		constexpr scalar_type predicate_scalar{ type_class::predicate, 1 };
		constexpr scalar_type signed32{ type_class::signed_integer, 32 };
		constexpr scalar_type unsigned32{ type_class::unsigned_integer, 32 };
		constexpr scalar_type single32{ type_class::floating_point, 32 };
		constexpr scalar_type binary16{ type_class::floating_point, 16 };

		constexpr std::array<std::string_view, 18> relation_names{ "eq", "ne", "lt", "le",
		    "gt", "ge", "lo", "ls", "hi", "hs", "equ", "neu", "ltu", "leu", "gtu", "geu",
		    "num", "nan" };
		constexpr std::size_t relation_count = relation_names.size();

		enum class operand_column : std::uint8_t
		{
			integer,
			single,
			single_flush,
			double_precision,
			binary16,
			binary16_flush,
			binary16_pair,
			binary16_pair_flush,
			bfloat16,
			bfloat16_pair,
		};
		constexpr std::size_t operand_column_count = 10;

		// set destination types, PTX ISA 9.7.7.1 and 9.7.8.1.
		constexpr std::array<std::string_view, 9> destination_names{
		    "u32", "s32", "f32", "u16", "s16", "f16", "bf16", "f16x2", "bf16x2" };
		constexpr std::array<scalar_type, 9> destination_types{ unsigned32, signed32,
		    single32, scalar_type{ type_class::unsigned_integer, 16 },
		    scalar_type{ type_class::signed_integer, 16 }, binary16,
		    scalar_type{ type_class::brain_float, 16 },
		    scalar_type{ type_class::half_pair, 32 },
		    scalar_type{ type_class::brain_float_pair, 32 } };
		constexpr std::size_t destination_count = destination_names.size();

		enum class value_column : std::uint8_t
		{
			integer,
			single,
			double_precision,
		};
		constexpr std::size_t value_column_count = 3;
		constexpr std::size_t condition_column_count = 3;

		constexpr operand_role compare_roles[]{ exact, exact };
		constexpr operand_role select_roles[]{ exact, exact, exact, predicate };
		constexpr operand_role sign_select_roles[]{ exact, exact, exact };

		constexpr bool is_half_column( operand_column column )
		{
			return column >= operand_column::binary16;
		}

		constexpr bool is_flush_column( operand_column column )
		{
			return column == operand_column::single_flush
			    || column == operand_column::binary16_flush
			    || column == operand_column::binary16_pair_flush;
		}

		// PTX ISA 9.7.7.1-2: lo/ls/hi/hs are unsigned-only, eq/ne also accept bit types,
		// the u-suffixed relations, num and nan are floating-point only. 9.7.8: the
		// half-precision forms accept the floating-point relations.
		constexpr type_set relation_types( comparison relation, operand_column column )
		{
			const bool unsigned_only
			    = relation >= comparison::lo && relation <= comparison::hs;
			if ( column != operand_column::integer )
			{
				if ( unsigned_only )
				{
					return no_types;
				}
				switch ( column )
				{
				case operand_column::double_precision:
					return float64;
				case operand_column::binary16:
				case operand_column::binary16_flush:
					return binary16_types;
				case operand_column::binary16_pair:
				case operand_column::binary16_pair_flush:
					return binary16_pair_types;
				case operand_column::bfloat16:
					return bfloat16_types;
				case operand_column::bfloat16_pair:
					return bfloat16_pair_types;
				default:
					return float32;
				}
			}
			if ( relation >= comparison::equ )
			{
				return no_types;
			}
			if ( unsigned_only )
			{
				return type_sets::unsigned_integers;
			}
			return relation == comparison::eq || relation == comparison::ne
			    ? data_types
			    : type_sets::integers;
		}

		struct requirement
		{
			isa_version version{ 1, 0 };
			unsigned architecture{ 10 };
		};

		// PTX ISA 9.7.7: .f64 requires sm_13, and sm_1x flushes .f32 subnormal inputs even
		// without .ftz, so only .ftz keeps the sm_1x meaning of .f32 comparisons. 9.7.8:
		// .f16/.f16x2 need PTX 4.2 and sm_53, .bf16/.bf16x2 PTX 7.8 and sm_90.
		constexpr requirement column_requirement( operand_column column )
		{
			switch ( column )
			{
			case operand_column::single:
				return { { 1, 0 }, 20 };
			case operand_column::double_precision:
				return { { 1, 0 }, 13 };
			case operand_column::bfloat16:
			case operand_column::bfloat16_pair:
				return { { 7, 8 }, 90 };
			default:
				return is_half_column( column ) ? requirement{ { 4, 2 }, 53 }
				                                : requirement{};
			}
		}

		constexpr requirement later( requirement left, requirement right )
		{
			return { std::max( left.version, right.version ),
			    std::max( left.architecture, right.architecture ) };
		}

		// Destination requirements supplement the source column. A .bf16 result
		// excludes .ftz even when the source supports it.
		constexpr std::optional<requirement> destination_requirement(
		    operand_column column, std::size_t destination )
		{
			constexpr requirement half{ { 4, 2 }, 53 };
			constexpr requirement half_integer{ { 6, 5 }, 53 };
			constexpr requirement brain{ { 7, 8 }, 90 };
			const auto name = destination_names[ destination ];
			const bool wide_integer = name == "u32" || name == "s32";
			const bool narrow_integer = name == "u16" || name == "s16";
			switch ( column )
			{
			case operand_column::binary16:
			case operand_column::binary16_flush:
				if ( name == "f16" )
				{
					return half;
				}
				if ( wide_integer || narrow_integer )
				{
					return half_integer;
				}
				if ( name == "bf16" && column == operand_column::binary16 )
				{
					return brain;
				}
				return std::nullopt;
			case operand_column::binary16_pair:
			case operand_column::binary16_pair_flush:
				if ( name == "f16x2" )
				{
					return half;
				}
				return wide_integer ? std::optional( half_integer ) : std::nullopt;
			case operand_column::bfloat16:
				return wide_integer || narrow_integer || name == "bf16"
				    ? std::optional( brain )
				    : std::nullopt;
			case operand_column::bfloat16_pair:
				return wide_integer || name == "bf16x2" ? std::optional( brain )
				                                        : std::nullopt;
			default:
				if ( wide_integer || name == "f32" )
				{
					return requirement{};
				}
				if ( name == "f16" )
				{
					return half;
				}
				if ( name == "bf16" && column != operand_column::single_flush )
				{
					return brain;
				}
				return std::nullopt;
			}
		}

		constexpr std::size_t setp_index( comparison relation, operand_column column )
		{
			return static_cast<std::size_t>( relation ) * operand_column_count
			    + static_cast<std::size_t>( column );
		}

		constexpr std::size_t set_offset = relation_count * operand_column_count;

		constexpr std::size_t set_index(
		    comparison relation, operand_column column, std::size_t destination )
		{
			return set_offset + setp_index( relation, column ) * destination_count
			    + destination;
		}

		constexpr std::size_t select_rule_offset
		    = set_offset + relation_count * operand_column_count * destination_count;
		constexpr std::size_t sign_select_rule_offset
		    = select_rule_offset + value_column_count;
		constexpr std::size_t rule_count
		    = sign_select_rule_offset + value_column_count * condition_column_count;

		// "setp.<relation>{.ftz}" per relation and flush, then
		// "set.<relation>{.ftz}.<destination>".
		constexpr std::size_t name_length = 24;
		constexpr std::size_t name_count
		    = relation_count * 2 + relation_count * 2 * destination_count;

		constexpr std::size_t setp_name( comparison relation, bool flush )
		{
			return static_cast<std::size_t>( relation ) * 2 + ( flush ? 1 : 0 );
		}

		constexpr std::size_t set_name(
		    comparison relation, bool flush, std::size_t destination )
		{
			return relation_count * 2 + setp_name( relation, flush ) * destination_count
			    + destination;
		}

		constexpr auto names = []
		{
			std::array<std::array<char, name_length>, name_count> result{};
			const auto write = [ & ]( std::size_t index,
			                       std::initializer_list<std::string_view> parts )
			{
				std::size_t length = 0;
				for ( const auto part : parts )
				{
					for ( const char character : part )
					{
						result[ index ][ length++ ] = character;
					}
				}
			};
			for ( std::size_t relation = 0; relation < relation_count; ++relation )
			{
				const auto kind = static_cast<comparison>( relation );
				for ( const bool flush : { false, true } )
				{
					const std::string_view flushed = flush ? ".ftz" : "";
					write( setp_name( kind, flush ),
					    { "setp.", relation_names[ relation ], flushed } );
					for ( std::size_t destination = 0;
					    destination < destination_count; ++destination )
					{
						write( set_name( kind, flush, destination ),
						    { "set.", relation_names[ relation ], flushed,
						        ".", destination_names[ destination ] } );
					}
				}
			}
			return result;
		}();

		constexpr auto rules = []
		{
			std::array<instruction_rule, rule_count> result{};
			for ( std::size_t relation = 0; relation < relation_count; ++relation )
			{
				const auto kind = static_cast<comparison>( relation );
				for ( std::size_t column = 0; column < operand_column_count;
				    ++column )
				{
					const auto type = static_cast<operand_column>( column );
					const bool flush = is_flush_column( type );
					const auto needs = column_requirement( type );
					auto& rule = result[ setp_index( kind, type ) ];
					rule.mnemonic = std::string_view(
					    names[ setp_name( kind, flush ) ].data() );
					rule.types = relation_types( kind, type );
					rule.roles = compare_roles;
					rule.version = needs.version;
					rule.architecture = needs.architecture;
					for ( std::size_t destination = 0;
					    destination < destination_count; ++destination )
					{
						auto& set_rule = result[ set_index(
						    kind, type, destination ) ];
						const auto extra
						    = destination_requirement( type, destination );
						const auto combined = later(
						    needs, extra.value_or( requirement{} ) );
						set_rule.mnemonic = std::string_view(
						    names[ set_name( kind, flush, destination ) ]
						        .data() );
						set_rule.types = extra
						    ? relation_types( kind, type )
						    : no_types;
						set_rule.roles = compare_roles;
						set_rule.version = combined.version;
						set_rule.architecture = combined.architecture;
					}
				}
			}
			constexpr type_set value_types[]{ data_types, float32, float64 };
			constexpr unsigned value_architectures[]{ 10, 10, 13 };
			constexpr unsigned condition_architectures[]{ 10, 20, 10 };
			for ( std::size_t value = 0; value < value_column_count; ++value )
			{
				result[ select_rule_offset + value ]
				    = { "selp", value_types[ value ], select_roles, { 1, 0 },
				        value_architectures[ value ] };
				for ( std::size_t condition = 0; condition < condition_column_count;
				    ++condition )
				{
					result[ sign_select_rule_offset
					    + value * condition_column_count + condition ]
					    = { condition == 2 ? "slct.ftz" : "slct",
					        value_types[ value ], sign_select_roles, { 1, 0 },
					        std::max( value_architectures[ value ],
					            condition_architectures[ condition ] ) };
				}
			}
			return result;
		}();

		bool is_pair( scalar_type type )
		{
			return type.kind == type_class::half_pair
			    || type.kind == type_class::brain_float_pair;
		}

		bool is_half( scalar_type type )
		{
			return type == binary16 || type.kind == type_class::brain_float
			    || is_pair( type );
		}

		ir::half_format format_of( scalar_type type )
		{
			return type.kind == type_class::brain_float
			        || type.kind == type_class::brain_float_pair
			    ? ir::half_format::bfloat16
			    : ir::half_format::binary16;
		}

		// .ftz is not defined for .bf16; such spellings land in a .f16 column and fail its
		// type check.
		operand_column operand_column_of( scalar_type type, bool flush )
		{
			if ( type == binary16 || type.kind == type_class::brain_float )
			{
				return flush ? operand_column::binary16_flush
				    : type.kind == type_class::brain_float
				    ? operand_column::bfloat16
				    : operand_column::binary16;
			}
			if ( is_pair( type ) )
			{
				return flush ? operand_column::binary16_pair_flush
				    : type.kind == type_class::brain_float_pair
				    ? operand_column::bfloat16_pair
				    : operand_column::binary16_pair;
			}
			if ( flush )
			{
				return operand_column::single_flush;
			}
			if ( type.kind != type_class::floating_point )
			{
				return operand_column::integer;
			}
			return type.bits == 64 ? operand_column::double_precision
			                       : operand_column::single;
		}

		std::size_t destination_index( scalar_type type )
		{
			return static_cast<std::size_t>(
			    std::ranges::find( destination_types, type )
			    - destination_types.begin() );
		}

		std::size_t value_column_of( scalar_type type )
		{
			if ( type.kind != type_class::floating_point )
			{
				return std::to_underlying( value_column::integer );
			}
			return std::to_underlying( type.bits == 64 ? value_column::double_precision
			                                           : value_column::single );
		}

		ir::comparison relation_of( comparison relation, scalar_type type )
		{
			const bool signed_type = is_signed( type );
			switch ( relation )
			{
			case comparison::eq:
				return ir::comparison::eq;
			case comparison::ne:
				return ir::comparison::ne;
			case comparison::lt:
				return signed_type ? ir::comparison::slt : ir::comparison::ult;
			case comparison::le:
				return signed_type ? ir::comparison::sle : ir::comparison::ule;
			case comparison::gt:
				return signed_type ? ir::comparison::sgt : ir::comparison::ugt;
			case comparison::ge:
				return signed_type ? ir::comparison::sge : ir::comparison::uge;
			case comparison::lo:
				return ir::comparison::ult;
			case comparison::ls:
				return ir::comparison::ule;
			case comparison::hi:
				return ir::comparison::ugt;
			case comparison::hs:
				return ir::comparison::uge;
			default:
				std::unreachable();
			}
		}

		ir::float_comparison float_relation_of( comparison relation )
		{
			switch ( relation )
			{
			case comparison::eq:
				return ir::float_comparison::eq;
			case comparison::ne:
				return ir::float_comparison::ne;
			case comparison::lt:
				return ir::float_comparison::lt;
			case comparison::le:
				return ir::float_comparison::le;
			case comparison::gt:
				return ir::float_comparison::gt;
			case comparison::ge:
				return ir::float_comparison::ge;
			case comparison::equ:
				return ir::float_comparison::equ;
			case comparison::neu:
				return ir::float_comparison::neu;
			case comparison::ltu:
				return ir::float_comparison::ltu;
			case comparison::leu:
				return ir::float_comparison::leu;
			case comparison::gtu:
				return ir::float_comparison::gtu;
			case comparison::geu:
				return ir::float_comparison::geu;
			case comparison::num:
				return ir::float_comparison::num;
			case comparison::nan:
				return ir::float_comparison::nan;
			default:
				std::unreachable();
			}
		}

		struct operands
		{
			ir::expression_id left;
			ir::expression_id right;
		};

		std::expected<operands, diagnostic> read_operands( lift_context& context,
		    scalar_type type, const operand& left_operand, const operand& right_operand )
		{
			const auto left = context.read_operand( left_operand, type );
			if ( !left )
			{
				return std::unexpected( left.error() );
			}
			const auto right = context.read_operand( right_operand, type );
			if ( !right )
			{
				return std::unexpected( right.error() );
			}
			return operands{ *left, *right };
		}

		ir::expression_id relation_value( lift_context& context, comparison relation,
		    bool flush, scalar_type type, operands values )
		{
			if ( is_half( type ) )
			{
				return context.append( ir::width::b1,
				    ir::half_compare{ float_relation_of( relation ),
				        format_of( type ), flush, values.left, values.right } );
			}
			if ( type.kind == type_class::floating_point )
			{
				return context.append( ir::width::b1,
				    ir::float_compare{ float_relation_of( relation ), flush,
				        values.left, values.right } );
			}
			return context.append( ir::width::b1,
			    ir::compare{
			        relation_of( relation, type ), values.left, values.right } );
		}

		ir::expression_id lane( lift_context& context, ir::expression_id value, bool high )
		{
			if ( high )
			{
				value = context.append( ir::width::b32,
				    ir::shift_right_logical{ value, context.constant( 32, 16 ) } );
			}
			return context.resize( value, 16 );
		}

		std::array<ir::expression_id, 2> lane_relations( lift_context& context,
		    comparison relation, bool flush, scalar_type type, operands values )
		{
			const scalar_type element{ type.kind == type_class::brain_float_pair
			        ? type_class::brain_float
			        : type_class::floating_point,
			    16 };
			std::array<ir::expression_id, 2> result{};
			for ( const bool high : { false, true } )
			{
				result[ high ? 1 : 0 ]
				    = relation_value( context, relation, flush, element,
				        { lane( context, values.left, high ),
				            lane( context, values.right, high ) } );
			}
			return result;
		}

		struct combiner
		{
			boolean_operation operation{};
			ir::expression_id predicate;
		};

		std::expected<std::optional<combiner>, diagnostic> read_combination(
		    lift_context& context, const std::optional<predicate_combination>& combination )
		{
			if ( !combination )
			{
				return std::optional<combiner>{};
			}
			if ( auto checked = context.check_operand(
			         combination->predicate, predicate, predicate_scalar );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			auto value = context.read_operand( combination->predicate, 1 );
			if ( combination->negated )
			{
				value = context.append( ir::width::b1, ir::bitwise_not{ value } );
			}
			return combiner{ combination->operation, value };
		}

		ir::expression_id combine( lift_context& context,
		    const std::optional<combiner>& with, ir::expression_id value )
		{
			if ( !with )
			{
				return value;
			}
			switch ( with->operation )
			{
			case boolean_operation::conjunction:
				return context.append(
				    ir::width::b1, ir::bitwise_and{ value, with->predicate } );
			case boolean_operation::disjunction:
				return context.append(
				    ir::width::b1, ir::bitwise_or{ value, with->predicate } );
			case boolean_operation::exclusive_disjunction:
				return context.append(
				    ir::width::b1, ir::bitwise_xor{ value, with->predicate } );
			}
			std::unreachable();
		}

		check_result check_destination(
		    const lift_context& context, const register_or_sink& destination )
		{
			if ( destination.sink() )
			{
				return {};
			}
			return context.check_register(
			    { *destination.id, destination.span }, predicate, predicate_scalar );
		}

		// True is an all-ones integer mask or floating-point 1.0.
		std::uint64_t true_value( scalar_type destination )
		{
			switch ( destination.kind )
			{
			case type_class::floating_point:
				return destination.bits == 32 ? 0x3f800000u : 0x3c00u;
			case type_class::brain_float:
				return 0x3f80u;
			case type_class::half_pair:
				return 0x3c00u;
			case type_class::brain_float_pair:
				return 0x3f80u;
			default:
				return destination.bits == 32 ? 0xffffffffu : 0xffffu;
			}
		}
	}

	std::span<const instruction_rule> compare_rules()
	{
		return rules;
	}

	instruction_view describe( const compare& value )
	{
		return { &rules[ setp_index( value.relation,
		             operand_column_of( value.type, value.flush_subnormals ) ) ],
		    { value.type }, 1, { &value.left, &value.right } };
	}

	instruction_view describe( const compare_set& value )
	{
		return { &rules[ set_index( value.relation,
		             operand_column_of( value.type, value.flush_subnormals ),
		             destination_index( value.result_type ) ) ],
		    { value.type }, 1, { &value.left, &value.right } };
	}

	instruction_view describe( const select& value )
	{
		return { &rules[ select_rule_offset + value_column_of( value.type ) ],
		    { value.type }, 1,
		    { &value.destination, &value.when_true, &value.when_false, &value.condition } };
	}

	instruction_view describe( const sign_select& value )
	{
		const std::size_t condition
		    = value.floating_condition ? ( value.flush_subnormals ? 2 : 1 ) : 0;
		return { &rules[ sign_select_rule_offset
		             + value_column_of( value.type ) * condition_column_count + condition ],
		    { value.type }, 1,
		    { &value.destination, &value.when_non_negative, &value.when_negative } };
	}

	lower_result lower( lift_context& context, const compare& operation )
	{
		if ( auto checked = check_destination( context, operation.destination ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( operation.complement )
		{
			// PTX ISA 9.7.8.2: scalar half-precision setp writes a single predicate.
			if ( is_half( operation.type ) && !is_pair( operation.type ) )
			{
				return lift_context::failure( operation.complement->span,
				    "'setp." + type_name( operation.type )
				        + "' does not allow a second destination" );
			}
			if ( auto checked = check_destination( context, *operation.complement );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		const auto values
		    = read_operands( context, operation.type, operation.left, operation.right );
		if ( !values )
		{
			return std::unexpected( values.error() );
		}
		const auto with = read_combination( context, operation.combination );
		if ( !with )
		{
			return std::unexpected( with.error() );
		}
		const auto& first = operation.destination;
		const register_or_sink* second
		    = operation.complement && !operation.complement->sink() ? &*operation.complement
		                                                            : nullptr;
		ir::expression_id first_value;
		ir::expression_id second_value;
		if ( is_pair( operation.type ) )
		{
			// PTX ISA 9.7.8.2: p takes the low lane, q the high lane.
			const auto lanes = lane_relations( context, operation.relation,
			    operation.flush_subnormals, operation.type, *values );
			first_value = combine( context, *with, lanes[ 0 ] );
			second_value = combine( context, *with, lanes[ 1 ] );
		}
		else
		{
			const auto holds = relation_value( context, operation.relation,
			    operation.flush_subnormals, operation.type, *values );
			first_value = combine( context, *with, holds );
			second_value = combine( context, *with,
			    context.append( ir::width::b1, ir::bitwise_not{ holds } ) );
		}
		if ( first.sink() )
		{
			return lift_context::assign( *second->id, second_value );
		}
		// ptxas keeps the first destination's value when both destinations name one register.
		if ( !second || *second->id == *first.id )
		{
			return lift_context::assign( *first.id, first_value );
		}
		return ir::assign_pair{
		    { first.id->index }, first_value, { second->id->index }, second_value };
	}

	lower_result lower( lift_context& context, const compare_set& operation )
	{
		const auto destination = operation.result_type;
		if ( auto checked
		    = context.check_register( operation.destination, exact, destination );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const auto values
		    = read_operands( context, operation.type, operation.left, operation.right );
		if ( !values )
		{
			return std::unexpected( values.error() );
		}
		const auto with = read_combination( context, operation.combination );
		if ( !with )
		{
			return std::unexpected( with.error() );
		}
		if ( is_pair( operation.type ) )
		{
			// Each lane writes 0xffff, or 1.0 in a packed destination format, to its half.
			const auto lanes = lane_relations( context, operation.relation,
			    operation.flush_subnormals, operation.type, *values );
			const auto when_true
			    = context.constant( 32, true_value( destination ) & 0xffffu );
			const auto zero = context.constant( 32, 0 );
			const auto low = context.append( ir::width::b32,
			    ir::select{ combine( context, *with, lanes[ 0 ] ), when_true, zero } );
			const auto high = context.append( ir::width::b32,
			    ir::shift_left{ context.append( ir::width::b32,
			                        ir::select{ combine( context, *with, lanes[ 1 ] ),
			                            when_true, zero } ),
			        context.constant( 32, 16 ) } );
			return lift_context::assign( operation.destination.id,
			    context.append( ir::width::b32, ir::bitwise_or{ low, high } ) );
		}
		const auto holds = relation_value( context, operation.relation,
		    operation.flush_subnormals, operation.type, *values );
		const auto when_true
		    = context.constant( destination.bits, true_value( destination ) );
		const auto when_false = context.constant( destination.bits, 0 );
		return lift_context::assign( operation.destination.id,
		    context.append( width_of( destination.bits ),
		        ir::select{ combine( context, *with, holds ), when_true, when_false } ) );
	}

	lower_result lower( lift_context& context, const select& operation )
	{
		const auto when_true = context.read_operand( operation.when_true, operation.type );
		if ( !when_true )
		{
			return std::unexpected( when_true.error() );
		}
		const auto when_false
		    = context.read_operand( operation.when_false, operation.type );
		if ( !when_false )
		{
			return std::unexpected( when_false.error() );
		}
		const auto condition = context.read_register( operation.condition.id );
		return lift_context::assign( operation.destination.id,
		    context.append( width_of( operation.type.bits ),
		        ir::select{ condition, *when_true, *when_false } ) );
	}

	lower_result lower( lift_context& context, const sign_select& operation )
	{
		const auto condition_type = operation.floating_condition ? single32 : signed32;
		if ( auto checked
		    = context.check_operand( operation.selector, exact, condition_type );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const auto when_non_negative
		    = context.read_operand( operation.when_non_negative, operation.type );
		if ( !when_non_negative )
		{
			return std::unexpected( when_non_negative.error() );
		}
		const auto when_negative
		    = context.read_operand( operation.when_negative, operation.type );
		if ( !when_negative )
		{
			return std::unexpected( when_negative.error() );
		}
		const auto condition = context.read_operand( operation.selector, condition_type );
		if ( !condition )
		{
			return std::unexpected( condition.error() );
		}
		const auto zero = context.constant( 32, 0 );
		const auto non_negative = operation.floating_condition
		    ? context.append( ir::width::b1,
		          ir::float_compare{ ir::float_comparison::ge, operation.flush_subnormals,
		              *condition, zero } )
		    : context.append(
		          ir::width::b1, ir::compare{ ir::comparison::sge, *condition, zero } );
		return lift_context::assign( operation.destination.id,
		    context.append( width_of( operation.type.bits ),
		        ir::select{ non_negative, *when_non_negative, *when_negative } ) );
	}
}
