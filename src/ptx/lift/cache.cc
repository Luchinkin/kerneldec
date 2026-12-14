#include "families.hh"
#include "memory.hh"

#include <array>
#include <cstddef>
#include <span>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role address_roles[]{ address };
		constexpr operand_role fractional_roles[]{ exact };
		constexpr operand_role range_roles[]{ exact, address };
		constexpr operand_role convert_roles[]{ exact, exact };

		constexpr type_set policy_types{ class_bit( type_class::bit ), 64, 64 };

		// PTX ISA 9.7.10.16-17 and 9.7.10.21. Window addresses use
		// read_memory_address instead of the generic address role.
		constexpr instruction_rule prefetch_rules[]{
		    { "prefetch.global.L1", {}, address_roles, { 2, 0 }, 20 },
		    { "prefetch.global.L2", {}, address_roles, { 2, 0 }, 20 },
		    { "prefetch.global.L2::evict_last", {}, address_roles, { 7, 4 }, 80 },
		    { "prefetch.global.L2::evict_normal", {}, address_roles, { 7, 4 }, 80 },
		    { "prefetch.local.L1", {}, {}, { 2, 0 }, 20 },
		    { "prefetch.local.L2", {}, {}, { 2, 0 }, 20 },
		    { "prefetch.L1", {}, address_roles, { 2, 0 }, 20 },
		    { "prefetch.L2", {}, address_roles, { 2, 0 }, 20 },
		    { "prefetchu.L1", {}, address_roles, { 2, 0 }, 20 },
		    { "applypriority.global.L2::evict_normal", {}, address_roles, { 7, 4 }, 80 },
		    { "applypriority.L2::evict_normal", {}, address_roles, { 7, 4 }, 80 },
		    { "prefetch.global.L1::32B.valid_addr", {}, address_roles, { 9, 4 }, 90 },
		    { "prefetch.L1::32B.valid_addr", {}, address_roles, { 9, 4 }, 90 },
		    { "prefetch.tensormap", {}, address_roles, { 8, 0 }, 90 },
		    { "prefetch.const.tensormap", {}, {}, { 8, 0 }, 90 },
		    { "prefetch.param.tensormap", {}, {}, { 8, 0 }, 90 },
		};
		constexpr std::size_t local_prefetch = 4;
		constexpr std::size_t generic_prefetch = 6;
		constexpr std::size_t uniform_prefetch = 8;
		constexpr std::size_t apply_priority_rule = 9;
		constexpr std::size_t sized_prefetch = 11;
		constexpr std::size_t tensormap_prefetch = 13;

		constexpr std::string_view primaries[]{ ".L2::evict_last", ".L2::evict_normal",
		    ".L2::evict_first", ".L2::evict_unchanged" };
		constexpr std::string_view secondaries[]{
		    "", ".L2::evict_first", ".L2::evict_unchanged" };
		// createpolicy.range.fabric needs PTX 9.4 and sm_100 (PTX ISA 9.7.10.21).
		constexpr std::string_view policy_kinds[]{ "createpolicy.fractional",
		    "createpolicy.range.global", "createpolicy.range",
		    "createpolicy.range.fabric" };
		constexpr std::size_t fabric_policy = 3;
		constexpr std::size_t priority_pairs
		    = std::size( primaries ) * std::size( secondaries );
		constexpr std::size_t policy_rule_count
		    = std::size( policy_kinds ) * priority_pairs + 1;

		struct policy_spelling
		{
			char text[ 80 ]{};
			std::size_t size{};
		};

		constexpr policy_spelling spell(
		    std::string_view kind, std::string_view primary, std::string_view secondary )
		{
			policy_spelling result;
			for ( const auto part : { kind, primary, secondary } )
			{
				const char* const characters = part.data();
				for ( std::size_t index = 0; index != part.size(); ++index )
				{
					result.text[ result.size++ ] = characters[ index ];
				}
			}
			return result;
		}

		constexpr auto policy_spellings = []
		{
			std::array<policy_spelling, policy_rule_count - 1> result{};
			for ( std::size_t kind = 0; kind < std::size( policy_kinds ); ++kind )
			{
				for ( std::size_t primary = 0; primary < std::size( primaries );
				    ++primary )
				{
					for ( std::size_t secondary = 0;
					    secondary < std::size( secondaries ); ++secondary )
					{
						result[ ( kind * std::size( primaries ) + primary )
						        * std::size( secondaries )
						    + secondary ] = spell( policy_kinds[ kind ],
						    primaries[ primary ],
						    secondaries[ secondary ] );
					}
				}
			}
			return result;
		}();

		constexpr std::size_t policy_offset = std::size( prefetch_rules );

		constexpr auto rules = []
		{
			std::array<instruction_rule, policy_offset + policy_rule_count> result{};
			for ( std::size_t index = 0; index < policy_offset; ++index )
			{
				result[ index ] = prefetch_rules[ index ];
			}
			for ( std::size_t index = 0; index + 1 < policy_rule_count; ++index )
			{
				const auto& spelling = policy_spellings[ index ];
				const bool fabric = index / priority_pairs == fabric_policy;
				result[ policy_offset + index ]
				    = { { spelling.text, spelling.size }, policy_types,
				        index < priority_pairs || fabric
				            ? std::span<const operand_role>( fractional_roles )
				            : std::span<const operand_role>( range_roles ),
				        fabric ? isa_version{ 9, 4 } : isa_version{ 7, 4 },
				        fabric ? 100u : 80u };
			}
			result.back()
			    = { "createpolicy.cvt.L2", policy_types, convert_roles, { 7, 4 }, 80 };
			return result;
		}();

		std::size_t prefetch_index( const prefetch& value )
		{
			if ( value.uniform )
			{
				return uniform_prefetch;
			}
			if ( value.level == prefetch_level::level1_32_bytes )
			{
				return sized_prefetch
				    + ( value.space == memory_space::global ? 0 : 1 );
			}
			if ( value.level == prefetch_level::tensormap )
			{
				return tensormap_prefetch
				    + ( value.space == memory_space::param          ? 2
				            : value.space == memory_space::constant ? 1
				                                                    : 0 );
			}
			const auto level
			    = static_cast<std::size_t>( std::to_underlying( value.level ) );
			switch ( value.space )
			{
			case memory_space::global:
				return level;
			case memory_space::local:
				return local_prefetch + level;
			default:
				return generic_prefetch + level;
			}
		}

		std::size_t policy_index( const create_policy& value )
		{
			if ( value.kind == policy_kind::convert )
			{
				return policy_rule_count - 1;
			}
			const std::size_t kind = value.kind == policy_kind::fractional ? 0
			    : value.kind == policy_kind::fabric_range ? fabric_policy
			    : value.space == memory_space::global     ? 1
			                                              : 2;
			const std::size_t secondary = !value.secondary           ? 0
			    : *value.secondary == eviction_priority::evict_first ? 1
			                                                         : 2;
			return ( kind * std::size( primaries )
			           + std::to_underlying( value.primary ) )
			    * std::size( secondaries )
			    + secondary;
		}

		ir::eviction_priority lower_priority( eviction_priority priority )
		{
			return static_cast<ir::eviction_priority>( std::to_underlying( priority ) );
		}

		read_result read_checked(
		    lift_context& context, const operand& value, scalar_type type )
		{
			if ( auto checked = context.check_operand( value, exact, type ); !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			return context.read_operand( value, type );
		}
	}

	std::span<const instruction_rule> cache_rules()
	{
		return rules;
	}

	instruction_view describe( const prefetch& value )
	{
		return { &rules[ prefetch_index( value ) ], {}, 0, { &value.address } };
	}

	instruction_view describe( const apply_priority& value )
	{
		return {
		    &rules[ apply_priority_rule + ( value.space == memory_space::global ? 0 : 1 ) ],
		    {}, 0, { &value.address } };
	}

	instruction_view describe( const create_policy& value )
	{
		const auto& rule = rules[ policy_offset + policy_index( value ) ];
		switch ( value.kind )
		{
		case policy_kind::fractional:
			return { &rule, { value.type }, 1, { &value.destination } };
		case policy_kind::range:
			return { &rule, { value.type }, 1, { &value.destination, &value.address } };
		case policy_kind::fabric_range:
			return { &rule, { value.type }, 1, { &value.destination } };
		case policy_kind::convert:
			break;
		}
		return { &rule, { value.type }, 1, { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const prefetch& operation )
	{
		const auto address = operation.space == memory_space::param
		    ? context.read_tensor_map_parameter( operation.address )
		    : read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		return ir::prefetch{ lower_space( operation.space ),
		    static_cast<ir::prefetch_level>( std::to_underlying( operation.level ) ),
		    operation.uniform, *address };
	}

	// PTX ISA 9.7.10.17: the only supported size is 128.
	lower_result lower( lift_context& context, const apply_priority& operation )
	{
		const auto* size = std::get_if<immediate>( &operation.size.value );
		if ( size == nullptr || size->kind != literal_kind::integer || size->value != 128 )
		{
			return lift_context::failure(
			    operation.size.span, "applypriority size must be the integer 128" );
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		return ir::apply_priority{ lower_space( operation.space ), *address };
	}

	lower_result lower( lift_context& context, const create_policy& operation )
	{
		ir::create_policy result{};
		result.destination = { operation.destination.id.index };
		result.kind = static_cast<ir::policy_kind>( std::to_underlying( operation.kind ) );
		result.space = ir::address_space::generic;
		result.primary = lower_priority( operation.primary );
		if ( operation.secondary )
		{
			result.secondary = lower_priority( *operation.secondary );
		}
		switch ( operation.kind )
		{
		case policy_kind::fractional:
			if ( operation.fraction )
			{
				const auto fraction = read_checked( context, *operation.fraction,
				    { type_class::floating_point, 32 } );
				if ( !fraction )
				{
					return std::unexpected( fraction.error() );
				}
				result.fraction = *fraction;
			}
			break;
		case policy_kind::range:
		case policy_kind::fabric_range:
		{
			if ( operation.kind == policy_kind::fabric_range )
			{
				// ptxas takes a 32-bit logical endpoint and a 64-bit offset register.
				if ( auto checked = context.check_operand( operation.endpoint,
				         exact, { type_class::unsigned_integer, 32 } );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				if ( auto checked = context.check_operand( operation.offset, exact,
				         { type_class::unsigned_integer, 64 } );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				result.endpoint = context.read_register( operation.endpoint.id );
				result.address = context.read_register( operation.offset.id );
			}
			else
			{
				const auto address = read_memory_address(
				    context, operation.address, operation.space );
				if ( !address )
				{
					return std::unexpected( address.error() );
				}
				result.space = lower_space( operation.space );
				result.address = *address;
			}
			constexpr scalar_type size_type{ type_class::unsigned_integer, 32 };
			const auto primary
			    = read_checked( context, operation.primary_size, size_type );
			if ( !primary )
			{
				return std::unexpected( primary.error() );
			}
			const auto total = read_checked( context, operation.total_size, size_type );
			if ( !total )
			{
				return std::unexpected( total.error() );
			}
			result.primary_size = *primary;
			result.total_size = *total;
			break;
		}
		case policy_kind::convert:
			result.source = context.read_operand( operation.source, 64u );
			break;
		}
		return result;
	}
}
