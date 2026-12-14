// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107f).
#include "families.hh"

#include <cstddef>
#include <optional>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role condition_roles[]{ predicate };
		constexpr operand_role payload_roles[]{ exact };
		constexpr operand_role condition_payload_roles[]{ predicate, exact };

		constexpr type_set payload_types{ class_bit( type_class::bit ), 32, 64 };

		constexpr std::string_view family_targets[]{ "sm_107f" };

		// PTX ISA 9.7.21.6: PTX 9.5 on sm_107f.
		constexpr instruction_rule rules[]{
		    { "trace.mark", {}, {}, { 9, 5 }, 100, family_targets, true },
		    { "trace.mark", payload_types, payload_roles, { 9, 5 }, 100, family_targets,
		        true },
		    { "trace.mark.cond", {}, condition_roles, { 9, 5 }, 100, family_targets, true },
		    { "trace.mark.cond", payload_types, condition_payload_roles, { 9, 5 }, 100,
		        family_targets, true },
		};
	}

	std::span<const instruction_rule> trace_rules()
	{
		return rules;
	}

	instruction_view describe( const trace_mark& value )
	{
		const auto& rule
		    = rules[ ( value.conditional ? 2 : 0 ) + ( value.payload_type ? 1 : 0 ) ];
		if ( !value.payload_type )
		{
			if ( value.conditional )
			{
				return { &rule, {}, 0, { &value.predicate } };
			}
			return { &rule, {}, 0, {} };
		}
		if ( value.conditional )
		{
			return { &rule, { *value.payload_type }, 1,
			    { &value.predicate, &value.payload } };
		}
		return { &rule, { *value.payload_type }, 1, { &value.payload } };
	}

	// The event id is an immediate in 0..4095; performance tools may rewrite it.
	lower_result lower( lift_context& context, const trace_mark& operation )
	{
		const auto* event = std::get_if<immediate>( &operation.event.value );
		if ( event == nullptr || event->kind != literal_kind::integer
		    || event->value > 4095 )
		{
			return lift_context::failure( operation.event.span,
			    "trace.mark event id must be an integer from 0 to 4095" );
		}
		ir::trace_mark result{};
		result.event = static_cast<std::uint32_t>( event->value );
		if ( operation.conditional )
		{
			result.condition = context.read_register( operation.predicate.id );
			result.negated = operation.negated;
		}
		if ( operation.payload_type )
		{
			result.payload = context.read_operand(
			    operation.payload, operation.payload_type->bits );
			result.payload_type = width_of( operation.payload_type->bits );
		}
		return result;
	}
}
