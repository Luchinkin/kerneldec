#include "families.hh"
#include "memory.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string_view>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr type_set bit64{ class_bit( type_class::bit ), 64, 64 };
		constexpr scalar_type bit64_type{ type_class::bit, 64 };

		constexpr operand_role copy_roles[]{ address };
		constexpr operand_role generic_arrive_roles[]{ address };

		constexpr std::size_t copy_rules = 32;

		enum rule_index : std::size_t
		{
			copy_first,
			commit_rule = copy_first + copy_rules,
			wait_group_rule,
			wait_all_rule,
			arrive_first,
			rule_count = arrive_first + 6,
		};

		constexpr std::array<std::string_view, 4> prefetch_names{
		    "", ".L2::64B", ".L2::128B", ".L2::256B" };

		// cp.async.{ca,cg}.shared{::cta}.global{.L2::cache_hint}{.L2::<n>B}, indexed by cache
		// operator, ::cta, hint and prefetch size.
		constexpr auto copy_names = []
		{
			std::array<std::array<char, 64>, copy_rules> result{};
			for ( std::size_t index = 0; index < copy_rules; ++index )
			{
				std::size_t length = 0;
				const auto append = [ & ]( std::string_view part )
				{
					for ( const char character : part )
					{
						result[ index ][ length++ ] = character;
					}
				};
				append( index / 16 != 0 ? "cp.async.cg" : "cp.async.ca" );
				append(
				    index / 8 % 2 != 0 ? ".shared::cta.global" : ".shared.global" );
				append( index / 4 % 2 != 0 ? ".L2::cache_hint" : "" );
				append( prefetch_names[ index % 4 ] );
			}
			return result;
		}();

		// PTX ISA 9.7.10.28.3 and 9.7.15.16.18. Shared addresses use
		// read_memory_address rather than the generic address role.
		constexpr auto rules = []
		{
			std::array<instruction_rule, rule_count> result{};
			for ( std::size_t index = 0; index < copy_rules; ++index )
			{
				isa_version version{ 7, 0 };
				if ( index % 8 != 0 )
				{
					version = { 7, 4 };
				}
				if ( index / 8 % 2 != 0 )
				{
					version = { 7, 8 };
				}
				result[ copy_first + index ]
				    = { std::string_view( copy_names[ index ].data() ), {},
				        copy_roles, version, 80 };
			}
			result[ commit_rule ] = { "cp.async.commit_group", {}, {}, { 7, 0 }, 80 };
			result[ wait_group_rule ] = { "cp.async.wait_group", {}, {}, { 7, 0 }, 80 };
			result[ wait_all_rule ] = { "cp.async.wait_all", {}, {}, { 7, 0 }, 80 };
			constexpr std::array<std::string_view, 6> arrives{
			    "cp.async.mbarrier.arrive", "cp.async.mbarrier.arrive.shared",
			    "cp.async.mbarrier.arrive.shared::cta",
			    "cp.async.mbarrier.arrive.noinc",
			    "cp.async.mbarrier.arrive.noinc.shared",
			    "cp.async.mbarrier.arrive.noinc.shared::cta" };
			for ( std::size_t index = 0; index < arrives.size(); ++index )
			{
				result[ arrive_first + index ] = { arrives[ index ], bit64,
				    index % 3 == 0
				        ? std::span<const operand_role>( generic_arrive_roles )
				        : std::span<const operand_role>(),
				    index % 3 == 2 ? isa_version{ 7, 8 } : isa_version{ 7, 0 },
				    80 };
			}
			return result;
		}();

		std::size_t space_offset( memory_space space, bool cta_qualifier )
		{
			if ( space == memory_space::generic )
			{
				return 0;
			}
			return cta_qualifier ? 2 : 1;
		}

		std::optional<std::uint64_t> integer_literal( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			if ( literal == nullptr || literal->kind != literal_kind::integer )
			{
				return std::nullopt;
			}
			return literal->value;
		}
	}

	std::span<const instruction_rule> async_copy_rules()
	{
		return rules;
	}

	instruction_view describe( const async_copy& value )
	{
		const std::size_t prefetch = value.prefetch_size == 0 ? 0
		    : value.prefetch_size == 64                       ? 1
		    : value.prefetch_size == 128                      ? 2
		                                                      : 3;
		const auto row = copy_first + ( value.global_level ? 16 : 0 )
		    + ( value.cta_qualifier ? 8 : 0 ) + ( value.hinted ? 4 : 0 ) + prefetch;
		return { &rules[ row ], {}, 0, { &value.source } };
	}

	lower_result lower( lift_context& context, const async_copy& operation )
	{
		const auto size = integer_literal( operation.copy_size );
		if ( !size || ( *size != 4 && *size != 8 && *size != 16 ) )
		{
			return lift_context::failure( operation.copy_size.span,
			    "cp-size must be the integer constant 4, 8 or 16" );
		}
		if ( operation.global_level && *size != 16 )
		{
			return lift_context::failure(
			    operation.copy_size.span, "'.cg' requires a cp-size of 16" );
		}
		const auto destination
		    = read_memory_address( context, operation.destination, memory_space::shared );
		if ( !destination )
		{
			return std::unexpected( destination.error() );
		}
		const auto source
		    = read_memory_address( context, operation.source, memory_space::global );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		ir::async_copy result{ *destination, *source, static_cast<std::uint8_t>( *size ),
		    operation.global_level, std::nullopt, std::nullopt, operation.cta_qualifier,
		    operation.prefetch_size, std::nullopt };
		if ( operation.policy )
		{
			if ( auto checked
			    = context.check_operand( *operation.policy, exact, bit64_type );
			    !checked )
			{
				return std::unexpected( checked.error() );
			}
			result.policy = context.read_operand( *operation.policy, 64 );
		}
		if ( !operation.extra )
		{
			return result;
		}
		const auto& extra = *operation.extra;
		const auto* reg = std::get_if<register_id>( &extra.value );
		if ( reg != nullptr && context.register_type( *reg ).kind == type_class::predicate )
		{
			const auto& header = context.program().header;
			if ( isa_version{ header.version_major, header.version_minor }
			    < isa_version{ 7, 5 } )
			{
				return lift_context::failure(
				    extra.span, "cp.async ignore-src requires PTX 7.5 or newer" );
			}
			result.ignore_source = context.read_register( *reg );
			return result;
		}
		constexpr scalar_type u32{ type_class::unsigned_integer, 32 };
		if ( auto checked = context.check_operand( extra, shift_amount, u32 ); !checked )
		{
			return std::unexpected( checked.error() );
		}
		// A src-size above cp-size is undefined.
		if ( const auto literal = integer_literal( extra ); literal && *literal > *size )
		{
			return lift_context::failure(
			    extra.span, "src-size must not exceed cp-size" );
		}
		result.source_size = context.read_operand( extra, 32 );
		return result;
	}

	instruction_view describe( const async_copy_commit& )
	{
		return { &rules[ commit_rule ], {}, 0, {} };
	}

	lower_result lower( lift_context&, const async_copy_commit& )
	{
		return ir::async_copy_commit{};
	}

	instruction_view describe( const async_copy_wait& value )
	{
		return { &rules[ value.pending ? wait_group_rule : wait_all_rule ], {}, 0, {} };
	}

	lower_result lower( lift_context&, const async_copy_wait& operation )
	{
		if ( !operation.pending )
		{
			return ir::async_copy_wait{};
		}
		const auto pending = integer_literal( *operation.pending );
		if ( !pending )
		{
			return lift_context::failure( operation.pending->span,
			    "cp.async.wait_group requires an integer constant" );
		}
		return ir::async_copy_wait{ *pending };
	}

	instruction_view describe( const async_copy_arrive& value )
	{
		const auto row = arrive_first + ( value.no_increment ? 3 : 0 )
		    + space_offset( value.space, value.cta_qualifier );
		instruction_view view{ &rules[ row ], { value.type }, 1, {} };
		if ( value.space == memory_space::generic )
		{
			view.operands[ 0 ] = &value.barrier;
		}
		return view;
	}

	lower_result lower( lift_context& context, const async_copy_arrive& operation )
	{
		const auto barrier
		    = read_memory_address( context, operation.barrier, operation.space );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		return ir::async_copy_arrive{
		    lower_space( operation.space ), *barrier, operation.no_increment };
	}
}
