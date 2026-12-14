#include "../target.hh"
#include "families.hh"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto word = shift_amount;

		constexpr operand_role multiply_add_roles[]{ exact, exact, exact, exact };
		constexpr operand_role shuffle_roles[]{ exact, exact, word, word };
		constexpr operand_role shuffle_in_range_roles[]{
		    exact, predicate, exact, word, word };
		constexpr operand_role vote_roles[]{ predicate, predicate };
		constexpr operand_role ballot_roles[]{ exact, predicate };

		constexpr type_set single_type{ class_bit( type_class::floating_point ), 32, 32 };
		constexpr type_set bit32{ class_bit( type_class::bit ), 32, 32 };
		constexpr type_set predicates{ class_bit( type_class::predicate ), 1, 1 };

		// Minimum versions cannot express these upper bounds: unrounded mad.f32
		// requires .target sm_1x; PTX 6.4 removes shfl and vote on sm_70 and newer.
		constexpr instruction_rule rules[]{
		    { "mad", single_type, multiply_add_roles, { 1, 0 }, 10 },
		    { "mad.ftz", single_type, multiply_add_roles, { 1, 0 }, 10 },
		    { "mad.sat", single_type, multiply_add_roles, { 1, 0 }, 10 },
		    { "mad.ftz.sat", single_type, multiply_add_roles, { 1, 0 }, 10 },
		    { "shfl.up", bit32, shuffle_roles, { 3, 0 }, 30 },
		    { "shfl.down", bit32, shuffle_roles, { 3, 0 }, 30 },
		    { "shfl.bfly", bit32, shuffle_roles, { 3, 0 }, 30 },
		    { "shfl.idx", bit32, shuffle_roles, { 3, 0 }, 30 },
		    { "shfl.up", bit32, shuffle_in_range_roles, { 3, 0 }, 30 },
		    { "shfl.down", bit32, shuffle_in_range_roles, { 3, 0 }, 30 },
		    { "shfl.bfly", bit32, shuffle_in_range_roles, { 3, 0 }, 30 },
		    { "shfl.idx", bit32, shuffle_in_range_roles, { 3, 0 }, 30 },
		    { "vote.all", predicates, vote_roles, { 1, 2 }, 12 },
		    { "vote.any", predicates, vote_roles, { 1, 2 }, 12 },
		    { "vote.uni", predicates, vote_roles, { 1, 2 }, 12 },
		    { "vote.ballot", bit32, ballot_roles, { 2, 0 }, 20 },
		};
		constexpr std::size_t shuffle_first = 4;
		constexpr std::size_t vote_first = 12;

		unsigned program_architecture( const lift_context& context )
		{
			return find_target( context.program().header.target )->architecture;
		}

		check_result check_synchronizing_target(
		    const lift_context& context, source_span span, std::string_view name )
		{
			const auto& header = context.program().header;
			if ( program_architecture( context ) >= 70
			    && isa_version{ header.version_major, header.version_minor }
			        >= isa_version{ 6, 4 } )
			{
				return lift_context::failure( span,
				    "'" + std::string( name )
				        + "' without '.sync' is not supported on sm_70 or newer "
				          "from "
				          "PTX 6.4" );
			}
			return {};
		}

		ir::variable_id variable( const register_operand& value )
		{
			return { value.id.index };
		}
	}

	std::span<const instruction_rule> legacy_rules()
	{
		return rules;
	}

	instruction_view describe( const legacy_multiply_add& value )
	{
		const std::size_t index
		    = ( value.flush_subnormals ? 1 : 0 ) + ( value.saturate ? 2 : 0 );
		return { &rules[ index ], { value.type }, 1,
		    { &value.destination, &value.left, &value.right, &value.addend } };
	}

	// PTX ISA 9.7.3.7: JIT-compiled for sm_20 and newer, sm_1x mad.f32 is fma.rn.ftz.f32
	// (measured on sm_120 for every modifier combination, including .sat).
	lower_result lower( lift_context& context, const legacy_multiply_add& operation )
	{
		if ( program_architecture( context ) >= 20 )
		{
			return lift_context::failure( operation.type_span,
			    "'mad.f32' without a rounding modifier requires an sm_1x target" );
		}
		float_multiply_add fused{};
		fused.mad_spelling = true;
		fused.modifiers.mode = float_mode::nearest_even;
		fused.modifiers.flush_subnormals = true;
		fused.modifiers.saturate = operation.saturate;
		fused.type = operation.type;
		fused.destination = operation.destination;
		fused.left = operation.left;
		fused.right = operation.right;
		fused.addend = operation.addend;
		return lower( context, fused );
	}

	instruction_view describe( const legacy_shuffle& value )
	{
		const auto mode = static_cast<std::size_t>( value.mode );
		if ( value.in_range )
		{
			return { &rules[ shuffle_first + 4 + mode ], { value.type }, 1,
			    { &value.destination, &*value.in_range, &value.value, &value.lane,
			        &value.clamp } };
		}
		return { &rules[ shuffle_first + mode ], { value.type }, 1,
		    { &value.destination, &value.value, &value.lane, &value.clamp } };
	}

	lower_result lower( lift_context& context, const legacy_shuffle& operation )
	{
		if ( auto checked
		    = check_synchronizing_target( context, operation.type_span, "shfl" );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		constexpr scalar_type b32{ type_class::bit, 32 };
		const auto value = context.read_operand( operation.value, b32 );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		std::optional<ir::variable_id> in_range;
		if ( operation.in_range )
		{
			in_range = variable( *operation.in_range );
		}
		return ir::legacy_shuffle{ static_cast<ir::legacy_shuffle_mode>( operation.mode ),
		    variable( operation.destination ), in_range, *value,
		    context.read_operand( operation.lane, 32u ),
		    context.read_operand( operation.clamp, 32u ) };
	}

	instruction_view describe( const legacy_vote& value )
	{
		return { &rules[ vote_first + static_cast<std::size_t>( value.mode ) ],
		    { value.type }, 1, { &value.destination, &value.predicate } };
	}

	lower_result lower( lift_context& context, const legacy_vote& operation )
	{
		if ( auto checked
		    = check_synchronizing_target( context, operation.type_span, "vote" );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		return ir::legacy_vote{ static_cast<ir::legacy_vote_mode>( operation.mode ),
		    variable( operation.destination ),
		    context.read_register( operation.predicate.id ), operation.negated };
	}
}
