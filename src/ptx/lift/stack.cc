#include "families.hh"

#include <bit>
#include <cstdint>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role allocate_roles[]{ exact, exact };
		constexpr operand_role pointer_roles[]{ exact };
		constexpr type_set address_sizes{
		    class_bit( type_class::unsigned_integer ), 32, 64 };

		// PTX ISA 9.7.19.1-3: stacksave, stackrestore, and alloca need PTX 7.3 and sm_52.
		constexpr instruction_rule rules[]{
		    { "alloca", address_sizes, allocate_roles, { 7, 3 }, 52 },
		    { "stacksave", address_sizes, pointer_roles, { 7, 3 }, 52 },
		    { "stackrestore", address_sizes, pointer_roles, { 7, 3 }, 52 },
		};
	}

	std::span<const instruction_rule> stack_rules()
	{
		return rules;
	}

	instruction_view describe( const stack_allocation& value )
	{
		return { &rules[ 0 ], { value.type }, 1, { &value.destination, &value.size } };
	}

	// immAlign is a power of two up to 2^23 (default 8, the guaranteed frame alignment).
	// CUDA `alloca` always aligns to 16 bytes, which satisfies requests up to 16; larger
	// alignments render the identical instruction.
	lower_result lower( lift_context& context, const stack_allocation& operation )
	{
		std::uint64_t alignment = 0;
		if ( operation.alignment )
		{
			const auto& literal = *operation.alignment;
			const auto [ value, kind ] = std::get<immediate>( literal.value );
			if ( kind != literal_kind::integer || !std::has_single_bit( value )
			    || value > ( std::uint64_t{ 1 } << 23 ) )
			{
				return lift_context::failure( literal.span,
				    "alloca alignment must be a power of two of at most 2^23" );
			}
			alignment = value;
		}
		const auto size = context.read_operand( operation.size, operation.type );
		if ( !size )
		{
			return std::unexpected( size.error() );
		}
		const auto type = width_of( operation.type.bits );
		if ( alignment > 16 )
		{
			return ir::stack_allocate_aligned{ { operation.destination.id.index },
			    *size, type, static_cast<std::uint32_t>( alignment ) };
		}
		return lift_context::assign(
		    operation.destination.id, context.append( type, ir::stack_allocate{ *size } ) );
	}

	instruction_view describe( const stack_pointer& value )
	{
		return { &rules[ value.restore ? 2 : 1 ], { value.type }, 1, { &value.value } };
	}

	// Only stackrestore can use the saved pointer. Neither has a CUDA C++ equivalent.
	lower_result lower( lift_context& context, const stack_pointer& operation )
	{
		const auto type = width_of( operation.type.bits );
		if ( operation.restore )
		{
			return ir::stack_restore{
			    context.read_register( operation.value.id ), type };
		}
		return ir::stack_save{ { operation.value.id.index }, type };
	}
}
