#include "families.hh"
#include "memory.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		struct requirement
		{
			isa_version version{ 1, 0 };
			unsigned architecture{ 10 };
		};

		struct width_rule
		{
			atomic_operation operation{};
			type_set types;
			requirement atom;
			bool no_flush{};
			std::uint8_t count{ 1 };
		};

		constexpr type_set bit16{ class_bit( type_class::bit ), 16, 16 };
		constexpr type_set bit32{ class_bit( type_class::bit ), 32, 32 };
		constexpr type_set bit64{ class_bit( type_class::bit ), 64, 64 };
		constexpr type_set bit128{ class_bit( type_class::bit ), 128, 128 };
		constexpr type_set integer32{ type_sets::integer_classes, 32, 32 };
		constexpr type_set integer64{ type_sets::integer_classes, 64, 64 };
		constexpr type_set unsigned32{ class_bit( type_class::unsigned_integer ), 32, 32 };
		constexpr type_set unsigned64{ class_bit( type_class::unsigned_integer ), 64, 64 };
		constexpr type_set float16{ class_bit( type_class::floating_point ), 16, 16 };
		constexpr type_set float32{ class_bit( type_class::floating_point ), 32, 32 };
		constexpr type_set float64{ class_bit( type_class::floating_point ), 64, 64 };
		constexpr type_set half_pair{ class_bit( type_class::half_pair ), 32, 32 };
		constexpr type_set brain16{ class_bit( type_class::brain_float ), 16, 16 };
		constexpr type_set brain_pair{ class_bit( type_class::brain_float_pair ), 32, 32 };
		constexpr type_set half_words{
		    class_bit( type_class::floating_point ) | class_bit( type_class::brain_float ),
		    16, 16 };
		constexpr type_set half_pairs{
		    class_bit( type_class::half_pair ) | class_bit( type_class::brain_float_pair ),
		    32, 32 };

		constexpr requirement atom32{ { 1, 1 }, 11 };
		constexpr requirement atom64{ { 1, 2 }, 12 };
		constexpr requirement bitwise64{ { 3, 1 }, 32 };
		constexpr requirement reduction_minimum{ { 1, 2 }, 11 };
		constexpr requirement atom16{ { 6, 3 }, 70 };
		constexpr requirement brain_float{ { 7, 8 }, 90 };
		constexpr requirement atom128{ { 8, 3 }, 90 };
		constexpr isa_version system128{ 8, 4 };
		constexpr requirement vectors{ { 8, 1 }, 90 };
		constexpr requirement unflushed32{ { 9, 4 }, 90 };
		constexpr requirement cache_hint{ { 7, 4 }, 80 };

		using enum atomic_operation;

		// PTX ISA 9.7.15.5-6, Tables 41/42. Vector min/max and half-precision add
		// require .noftz; .v8 holds 16-bit elements only.
		constexpr width_rule width_rules[]{
		    { bitwise_and, bit32, atom32 },
		    { bitwise_and, bit64, bitwise64 },
		    { bitwise_or, bit32, atom32 },
		    { bitwise_or, bit64, bitwise64 },
		    { bitwise_xor, bit32, atom32 },
		    { bitwise_xor, bit64, bitwise64 },
		    { exchange, bit32, atom32 },
		    { exchange, bit64, atom64 },
		    { compare_exchange, bit32, atom32 },
		    { compare_exchange, bit64, atom64 },
		    { compare_exchange, bit16, atom16 },
		    { exchange, bit128, atom128 },
		    { compare_exchange, bit128, atom128 },
		    { add, integer32, atom32 },
		    { add, unsigned64, atom64 },
		    { add, float32, { { 2, 0 }, 20 } },
		    { add, float64, { { 5, 0 }, 60 } },
		    { add, float16, atom16, true },
		    { add, half_pair, { { 6, 2 }, 60 }, true },
		    { add, brain16, brain_float, true },
		    { add, brain_pair, brain_float, true },
		    { add, float32, unflushed32, true },
		    { increment, unsigned32, atom32 },
		    { decrement, unsigned32, atom32 },
		    { minimum, integer32, atom32 },
		    { minimum, integer64, bitwise64 },
		    { maximum, integer32, atom32 },
		    { maximum, integer64, bitwise64 },
		    { add, float32, vectors, false, 2 },
		    { add, float32, vectors, false, 4 },
		    { add, {}, vectors, false, 8 },
		    { add, float32, unflushed32, true, 2 },
		    { add, float32, unflushed32, true, 4 },
		    { add, half_words, vectors, true, 2 },
		    { add, half_words, vectors, true, 4 },
		    { add, half_words, vectors, true, 8 },
		    { add, half_pairs, vectors, true, 2 },
		    { add, half_pairs, vectors, true, 4 },
		    { minimum, half_words, vectors, true, 2 },
		    { minimum, half_words, vectors, true, 4 },
		    { minimum, half_words, vectors, true, 8 },
		    { minimum, half_pairs, vectors, true, 2 },
		    { minimum, half_pairs, vectors, true, 4 },
		    { maximum, half_words, vectors, true, 2 },
		    { maximum, half_words, vectors, true, 4 },
		    { maximum, half_words, vectors, true, 8 },
		    { maximum, half_pairs, vectors, true, 2 },
		    { maximum, half_pairs, vectors, true, 4 },
		};
		constexpr std::size_t width_rule_count = std::size( width_rules );

		constexpr std::array<std::string_view, 13> operation_names{ "and", "or", "xor",
		    "exch", "cas", "add", "inc", "dec", "min", "max", "add.noftz", "min.noftz",
		    "max.noftz" };
		constexpr std::size_t operation_count = operation_names.size();

		constexpr std::size_t name_operation( atomic_operation operation, bool no_flush )
		{
			if ( !no_flush )
			{
				return static_cast<std::size_t>( operation );
			}
			return operation == add ? 10 : operation == minimum ? 11 : 12;
		}

		// Omitted qualifiers mean .relaxed.gpu without the explicit qualifiers' ISA gates.
		constexpr std::array<std::string_view, 5> semantics_names{
		    "", ".relaxed", ".acquire", ".release", ".acq_rel" };
		constexpr std::array<std::string_view, 5> scope_names{
		    "", ".cta", ".cluster", ".gpu", ".sys" };
		constexpr std::array<requirement, 5> scope_requirements{ requirement{},
		    requirement{ { 5, 0 }, 60 }, requirement{ { 7, 8 }, 90 },
		    requirement{ { 5, 0 }, 60 }, requirement{ { 5, 0 }, 60 } };
		constexpr requirement semantics_requirement{ { 6, 0 }, 70 };
		constexpr std::size_t scope_count = scope_names.size();
		constexpr std::size_t qualifier_count = semantics_names.size() * scope_count;
		constexpr std::size_t form_count = 3;

		constexpr std::size_t qualifier_index(
		    atomic_semantics semantics, atomic_scope scope )
		{
			return static_cast<std::size_t>( semantics ) * scope_count
			    + static_cast<std::size_t>( scope );
		}

		struct space_rule
		{
			std::string_view text;
			memory_space space{};
			bool cta_qualifier{};
			requirement atom;
		};

		constexpr space_rule spaces[]{
		    { ".global", memory_space::global, false, {} },
		    { ".shared", memory_space::shared, false, { { 1, 2 }, 12 } },
		    { ".shared::cta", memory_space::shared, true, { { 7, 8 }, 30 } },
		    { "", memory_space::generic, false, { { 2, 0 }, 20 } },
		};
		constexpr std::size_t space_count = std::size( spaces );
		// 64-bit atom.shared.{add,cas,exch} and red.shared.add.u64 need PTX 2.0 and sm_20.
		constexpr requirement shared64{ { 2, 0 }, 20 };

		constexpr std::size_t space_index( memory_space space, bool cta_qualifier )
		{
			for ( std::size_t index = 0; index < space_count; ++index )
			{
				if ( spaces[ index ].space == space
				    && spaces[ index ].cta_qualifier == cta_qualifier )
				{
					return index;
				}
			}
			std::unreachable();
		}

		constexpr requirement combine( requirement left, requirement right )
		{
			return { std::max( left.version, right.version ),
			    std::max( left.architecture, right.architecture ) };
		}

		constexpr operand_role returning_roles[]{ exact, address, exact };
		constexpr operand_role returning_swap_roles[]{ exact, address, exact, exact };
		constexpr operand_role discarding_roles[]{ address, exact };
		constexpr operand_role discarding_swap_roles[]{ address, exact, exact };
		// The .shared address operand is checked by read_memory_address.
		constexpr operand_role window_returning_roles[]{ exact, exact };
		constexpr operand_role window_returning_swap_roles[]{ exact, exact, exact };
		constexpr operand_role window_discarding_roles[]{ exact };
		constexpr operand_role window_discarding_swap_roles[]{ exact, exact };
		constexpr operand_role vector_roles[]{ address };

		constexpr std::span<const operand_role> form_roles(
		    atomic_form form, bool swap, bool window, bool vectored )
		{
			if ( vectored )
			{
				return vector_roles;
			}
			if ( form == atomic_form::returning )
			{
				if ( window )
				{
					return swap ? std::span<const operand_role>(
					                  window_returning_swap_roles )
					            : std::span<const operand_role>(
					                  window_returning_roles );
				}
				return swap ? std::span<const operand_role>( returning_swap_roles )
				            : std::span<const operand_role>( returning_roles );
			}
			if ( window )
			{
				return swap
				    ? std::span<const operand_role>( window_discarding_swap_roles )
				    : std::span<const operand_role>( window_discarding_roles );
			}
			return swap ? std::span<const operand_role>( discarding_swap_roles )
			            : std::span<const operand_role>( discarding_roles );
		}

		constexpr requirement qualifier_requirement( std::size_t qualifier )
		{
			const auto scoped = scope_requirements[ qualifier % scope_count ];
			return qualifier < scope_count ? scoped
			                               : combine( scoped, semantics_requirement );
		}

		// Vectors and cache hints only address .global memory (directly or generically), and
		// cas takes no cache hint; the decoder rejects the other combinations.
		constexpr bool exists( std::size_t space, bool hinted, const width_rule& row )
		{
			if ( spaces[ space ].space == memory_space::shared )
			{
				return !hinted && row.count == 1;
			}
			return !hinted || row.operation != compare_exchange;
		}

		constexpr std::size_t vector_index( std::uint8_t count )
		{
			return count == 8 ? 3 : count / 2u;
		}

		constexpr std::size_t name_key( bool reduction, std::size_t qualifier,
		    std::size_t space, bool hinted, std::size_t operation, std::uint8_t count )
		{
			return ( ( ( ( ( reduction ? qualifier_count : 0 ) + qualifier )
			                   * space_count
			               + space )
			                 * 2
			             + ( hinted ? 1 : 0 ) )
			               * operation_count
			           + operation )
			    * 4
			    + vector_index( count );
		}

		constexpr std::size_t rule_key( atomic_form form, std::size_t qualifier,
		    std::size_t space, bool hinted, std::size_t row )
		{
			return ( ( ( static_cast<std::size_t>( form ) * qualifier_count
			               + qualifier )
			                 * space_count
			             + space )
			               * 2
			           + ( hinted ? 1 : 0 ) )
			    * width_rule_count
			    + row;
		}

		constexpr std::uint16_t absent = std::numeric_limits<std::uint16_t>::max();

		using rule_name = std::array<char, 64>;

		// The roughly 18,000 rules exceed the constexpr step limit.
		struct rule_table
		{
			std::vector<rule_name> names;
			std::vector<instruction_rule> rules;
			std::vector<std::uint16_t> index;
		};

		template <typename Visit> void each_rule( Visit&& visit )
		{
			for ( const auto form : { atomic_form::returning, atomic_form::discarding,
			          atomic_form::reduction } )
			{
				for ( std::size_t qualifier = 0; qualifier < qualifier_count;
				    ++qualifier )
				{
					for ( std::size_t space = 0; space < space_count; ++space )
					{
						for ( const bool hinted : { false, true } )
						{
							for ( std::size_t row = 0;
							    row < width_rule_count; ++row )
							{
								if ( exists( space, hinted,
								         width_rules[ row ] ) )
								{
									visit( form, qualifier,
									    space, hinted, row );
								}
							}
						}
					}
				}
			}
		}

		rule_name spell_name( bool reduction, std::size_t qualifier, std::size_t space,
		    bool hinted, const width_rule& row )
		{
			rule_name text{};
			std::size_t length = 0;
			const auto append = [ & ]( std::string_view part )
			{
				for ( const char character : part )
				{
					text[ length++ ] = character;
				}
			};
			append( reduction ? "red" : "atom" );
			append( semantics_names[ qualifier / scope_count ] );
			append( scope_names[ qualifier % scope_count ] );
			append( spaces[ space ].text );
			append( "." );
			append( operation_names[ name_operation( row.operation, row.no_flush ) ] );
			if ( hinted )
			{
				append( ".L2::cache_hint" );
			}
			if ( row.count > 1 )
			{
				append( ".v" );
				text[ length++ ] = static_cast<char>( '0' + row.count );
			}
			return text;
		}

		const rule_table table = []
		{
			rule_table result;
			std::vector<std::uint16_t> names(
			    2 * qualifier_count * space_count * 2 * operation_count * 4, absent );
			const auto name_of = [ & ]( atomic_form form, std::size_t qualifier,
			                         std::size_t space, bool hinted, std::size_t row )
			{
				const auto& source = width_rules[ row ];
				return name_key( form == atomic_form::reduction, qualifier, space,
				    hinted, name_operation( source.operation, source.no_flush ),
				    source.count );
			};
			each_rule(
			    [ & ]( atomic_form form, std::size_t qualifier, std::size_t space,
			        bool hinted, std::size_t row )
			    {
				    auto& slot
				        = names[ name_of( form, qualifier, space, hinted, row ) ];
				    if ( slot == absent )
				    {
					    slot
					        = static_cast<std::uint16_t>( result.names.size() );
					    result.names.push_back( spell_name(
					        form == atomic_form::reduction, qualifier, space,
					        hinted, width_rules[ row ] ) );
				    }
			    } );
			result.index.assign(
			    form_count * qualifier_count * space_count * 2 * width_rule_count,
			    absent );
			each_rule(
			    [ & ]( atomic_form form, std::size_t qualifier, std::size_t space,
			        bool hinted, std::size_t row )
			    {
				    const bool reduction = form == atomic_form::reduction;
				    const auto& source = width_rules[ row ];
				    const auto& location = spaces[ space ];
				    const bool swap = source.operation == compare_exchange;
				    const bool returns_only = swap || source.operation == exchange;
				    auto required = combine(
				        source.atom, qualifier_requirement( qualifier ) );
				    required = combine( required, location.atom );
				    if ( reduction )
				    {
					    required = combine( required, reduction_minimum );
				    }
				    if ( location.space == memory_space::shared
				        && source.atom.version == atom64.version
				        && source.atom.architecture == atom64.architecture )
				    {
					    required = combine( required, shared64 );
				    }
				    if ( hinted )
				    {
					    required = combine( required, cache_hint );
				    }
				    if ( source.atom.version == atom128.version
				        && qualifier % scope_count == scope_count - 1 )
				    {
					    required.version
					        = std::max( required.version, system128 );
				    }
				    const auto& name = result.names[ names[ name_of(
				        form, qualifier, space, hinted, row ) ] ];
				    result.index[ rule_key( form, qualifier, space, hinted, row ) ]
				        = static_cast<std::uint16_t>( result.rules.size() );
				    result.rules.push_back( { std::string_view( name.data() ),
				        reduction && returns_only ? type_set{} : source.types,
				        form_roles( form, swap,
				            location.space == memory_space::shared,
				            source.count > 1 ),
				        required.version, required.architecture } );
			    } );
			return result;
		}();

		// Fall back to the first matching spelling so the type checker diagnoses bad types.
		std::size_t width_row( const atomic& value )
		{
			std::size_t row = width_rule_count;
			for ( std::size_t index = 0; index < width_rule_count; ++index )
			{
				const auto& candidate = width_rules[ index ];
				if ( candidate.operation != value.operation
				    || candidate.no_flush != value.no_flush
				    || candidate.count != value.count )
				{
					continue;
				}
				if ( row == width_rule_count )
				{
					row = index;
				}
				if ( candidate.types.contains( value.type ) )
				{
					return index;
				}
			}
			return row;
		}

		ir::atomic_operation update_operation( const atomic& value )
		{
			const bool brain = value.type.kind == type_class::brain_float
			    || value.type.kind == type_class::brain_float_pair;
			const bool half = brain || value.type.kind == type_class::half_pair
			    || ( value.type.kind == type_class::floating_point
			        && value.type.bits == 16 );
			switch ( value.operation )
			{
			case bitwise_and:
				return ir::atomic_operation::bitwise_and;
			case bitwise_or:
				return ir::atomic_operation::bitwise_or;
			case bitwise_xor:
				return ir::atomic_operation::bitwise_xor;
			case exchange:
				return ir::atomic_operation::exchange;
			case add:
				if ( half )
				{
					return brain ? ir::atomic_operation::brain_float_add
					             : ir::atomic_operation::half_add;
				}
				if ( value.type.kind == type_class::floating_point )
				{
					return value.no_flush
					    ? ir::atomic_operation::unflushed_float_add
					    : ir::atomic_operation::floating_add;
				}
				return ir::atomic_operation::add;
			case increment:
				return ir::atomic_operation::increment;
			case decrement:
				return ir::atomic_operation::decrement;
			case minimum:
				if ( half )
				{
					return brain ? ir::atomic_operation::brain_float_minimum
					             : ir::atomic_operation::half_minimum;
				}
				return is_signed( value.type )
				    ? ir::atomic_operation::signed_minimum
				    : ir::atomic_operation::unsigned_minimum;
			case maximum:
				if ( half )
				{
					return brain ? ir::atomic_operation::brain_float_maximum
					             : ir::atomic_operation::half_maximum;
				}
				return is_signed( value.type )
				    ? ir::atomic_operation::signed_maximum
				    : ir::atomic_operation::unsigned_maximum;
			case compare_exchange:
				break;
			}
			std::unreachable();
		}

		ir::atomic_order lower_order( atomic_semantics semantics )
		{
			switch ( semantics )
			{
			case atomic_semantics::unspecified:
			case atomic_semantics::relaxed:
				return ir::atomic_order::relaxed;
			case atomic_semantics::acquire:
				return ir::atomic_order::acquire;
			case atomic_semantics::release:
				return ir::atomic_order::release;
			case atomic_semantics::acquire_release:
				return ir::atomic_order::acquire_release;
			}
			std::unreachable();
		}

		ir::atomic_scope lower_scope( atomic_scope scope )
		{
			switch ( scope )
			{
			case atomic_scope::unspecified:
			case atomic_scope::gpu:
				return ir::atomic_scope::device;
			case atomic_scope::cta:
				return ir::atomic_scope::block;
			case atomic_scope::cluster:
				return ir::atomic_scope::cluster;
			case atomic_scope::system:
				return ir::atomic_scope::system;
			}
			std::unreachable();
		}

		read_result read_policy( lift_context& context, const operand& policy )
		{
			constexpr scalar_type policy_type{ type_class::bit, 64 };
			if ( auto checked = context.check_operand( policy, exact, policy_type );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			return context.read_operand( policy, policy_type );
		}

		check_result check_elements( const lift_context& context,
		    const vector_operand& elements, scalar_type type, bool sinks )
		{
			for ( const auto& element : elements.items() )
			{
				if ( element.sink() )
				{
					if ( sinks )
					{
						continue;
					}
					return lift_context::failure(
					    element.span, "sink symbol '_' is not allowed here" );
				}
				if ( auto checked = context.check_register(
				         { *element.id, element.span }, exact, type );
				    !checked )
				{
					return checked;
				}
			}
			return {};
		}

		lower_result lower_vector( lift_context& context, const atomic& operation,
		    ir::expression_id address, std::optional<ir::expression_id> policy )
		{
			if ( auto checked
			    = check_elements( context, operation.values, operation.type, false );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( operation.destination || operation.form == atomic_form::returning )
			{
				if ( auto checked = check_elements(
				         context, operation.destinations, operation.type, true );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			ir::atomic_vector_update result{ update_operation( operation ),
			    width_of( operation.type.bits ), operation.count, {},
			    lower_space( operation.space ), address, {},
			    lower_order( operation.semantics ), lower_scope( operation.scope ),
			    operation.semantics != atomic_semantics::unspecified,
			    operation.scope != atomic_scope::unspecified,
			    operation.form == atomic_form::reduction, policy };
			for ( std::size_t index = 0; index < operation.count; ++index )
			{
				result.values[ index ] = context.read_register(
				    *operation.values.elements[ index ].id );
				if ( operation.form != atomic_form::returning )
				{
					continue;
				}
				if ( const auto& element = operation.destinations.elements[ index ];
				    element.id )
				{
					result.destinations[ index ]
					    = ir::variable_id{ element.id->index };
				}
			}
			return result;
		}
	}

	read_result read_cas_replacement(
	    lift_context& context, const operand& source, scalar_type type )
	{
		// ptxas 13.5 accepts a .b128 literal comparand but reports an internal
		// error for a literal replacement.
		if ( type.bits == 128 && !std::holds_alternative<register_id>( source.value ) )
		{
			return lift_context::failure( source.span, "expected a .b128 register" );
		}
		return context.read_operand( source, type );
	}

	std::span<const instruction_rule> atomic_rules()
	{
		return table.rules;
	}

	instruction_view describe( const atomic& value )
	{
		const auto qualifier = qualifier_index( value.semantics, value.scope );
		instruction_view view{ &table.rules[ table.index[ rule_key( value.form, qualifier,
		                           space_index( value.space, value.cta_qualifier ),
		                           value.cache_hint, width_row( value ) ) ] ],
		    { value.type }, 1, {} };
		std::size_t count = 0;
		if ( value.count > 1 )
		{
			view.operands[ 0 ] = &value.address;
			return view;
		}
		if ( value.destination )
		{
			view.operands[ count++ ] = &*value.destination;
		}
		if ( !window_space( value.space ) )
		{
			view.operands[ count++ ] = &value.address;
		}
		view.operands[ count++ ] = &value.value;
		if ( value.replacement )
		{
			view.operands[ count ] = &*value.replacement;
		}
		return view;
	}

	lower_result lower( lift_context& context, const atomic& operation )
	{
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		std::optional<ir::expression_id> policy;
		if ( operation.cache_policy )
		{
			const auto read = read_policy( context, *operation.cache_policy );
			if ( !read )
			{
				return std::unexpected( read.error() );
			}
			policy = *read;
		}
		if ( operation.count > 1 )
		{
			return lower_vector( context, operation, *address, policy );
		}
		const auto value = context.read_operand( operation.value, operation.type );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		std::optional<ir::variable_id> destination;
		if ( operation.destination )
		{
			destination = ir::variable_id{ operation.destination->id.index };
		}
		const auto order = lower_order( operation.semantics );
		const auto scope = lower_scope( operation.scope );
		const bool order_spelled = operation.semantics != atomic_semantics::unspecified;
		const bool scope_spelled = operation.scope != atomic_scope::unspecified;
		if ( operation.operation == compare_exchange )
		{
			const auto desired = read_cas_replacement(
			    context, *operation.replacement, operation.type );
			if ( !desired )
			{
				return std::unexpected( desired.error() );
			}
			return ir::atomic_compare_exchange{ destination,
			    lower_space( operation.space ), *address, *value, *desired, order,
			    scope, order_spelled, scope_spelled };
		}
		return ir::atomic_update{ update_operation( operation ), destination,
		    lower_space( operation.space ), *address, *value, order, scope, order_spelled,
		    scope_spelled, operation.form == atomic_form::reduction,
		    operation.operation == add && operation.type.kind == type_class::signed_integer,
		    policy };
	}
}
