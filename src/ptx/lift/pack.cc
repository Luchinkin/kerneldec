#include "families.hh"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role pair_roles[]{ exact, exact, exact };
		constexpr operand_role fill_roles[]{ exact, exact, exact, exact };
		constexpr type_set word_types{
		    class_bit( type_class::signed_integer ) | class_bit( type_class::bit ), 32,
		    32 };

		constexpr std::string_view names[]{ "cvt.pack.sat.u2", "cvt.pack.sat.s2",
		    "cvt.pack.sat.u4", "cvt.pack.sat.s4", "cvt.pack.sat.u8", "cvt.pack.sat.s8",
		    "cvt.pack.sat.u16", "cvt.pack.sat.s16" };

		// PTX ISA 9.7.10.25: only sub-16-bit results take a .b32 fill operand.
		constexpr auto rules = []
		{
			std::array<instruction_rule, 2 * std::size( names )> result{};
			for ( std::size_t index = 0; index < std::size( names ); ++index )
			{
				const bool wide = index >= 6;
				const unsigned architecture = index < 4 ? 75 : 72;
				result[ 2 * index ]
				    = { names[ index ], wide ? word_types : type_set{}, pair_roles,
				        { 6, 5 }, architecture };
				result[ 2 * index + 1 ]
				    = { names[ index ], wide ? type_set{} : word_types, fill_roles,
				        { 6, 5 }, architecture };
			}
			return result;
		}();

		const instruction_rule& rule_of( const convert_pack& value )
		{
			const auto size
			    = static_cast<std::size_t>( std::countr_zero( value.bits ) ) - 1;
			return rules[ 2 * ( 2 * size + ( value.is_signed ? 1 : 0 ) )
			    + ( value.fill_type ? 1 : 0 ) ];
		}

		ir::expression_id saturate( lift_context& context, ir::expression_id value,
		    std::int32_t minimum, std::int32_t maximum, unsigned bits )
		{
			const auto low
			    = context.constant( 32, static_cast<std::uint32_t>( minimum ) );
			const auto high
			    = context.constant( 32, static_cast<std::uint32_t>( maximum ) );
			const auto below = context.append(
			    ir::width::b1, ir::compare{ ir::comparison::slt, value, low } );
			const auto above = context.append(
			    ir::width::b1, ir::compare{ ir::comparison::sgt, value, high } );
			const auto upper
			    = context.append( ir::width::b32, ir::select{ above, high, value } );
			const auto clamped
			    = context.append( ir::width::b32, ir::select{ below, low, upper } );
			return context.append( ir::width::b32,
			    ir::bitwise_and{ clamped,
			        context.constant( 32, ( std::uint64_t{ 1 } << bits ) - 1 ) } );
		}
	}

	std::span<const instruction_rule> pack_rules()
	{
		return rules;
	}

	instruction_view describe( const convert_pack& value )
	{
		const auto& rule = rule_of( value );
		if ( value.fill_type )
		{
			return { &rule, { value.source_type, *value.fill_type }, 2,
			    { &value.destination, &value.first, &value.second, &*value.fill } };
		}
		return { &rule, { value.source_type }, 1,
		    { &value.destination, &value.first, &value.second } };
	}

	// d = (sat(a) << size) | sat(b), with c's low bits above 2 * size for narrow types.
	lower_result lower( lift_context& context, const convert_pack& operation )
	{
		const unsigned bits = operation.bits;
		const auto maximum = operation.is_signed
		    ? static_cast<std::int32_t>( ( 1u << ( bits - 1 ) ) - 1 )
		    : static_cast<std::int32_t>( ( 1u << bits ) - 1 );
		const auto minimum = operation.is_signed ? -maximum - 1 : 0;
		const auto first = context.read_operand( operation.first, 32u );
		const auto second = context.read_operand( operation.second, 32u );
		const auto high = context.append( ir::width::b32,
		    ir::shift_left{ saturate( context, first, minimum, maximum, bits ),
		        context.constant( 32, bits ) } );
		auto value = context.append( ir::width::b32,
		    ir::bitwise_or{ high, saturate( context, second, minimum, maximum, bits ) } );
		if ( operation.fill )
		{
			const auto fill = context.append( ir::width::b32,
			    ir::shift_left{ context.read_operand( *operation.fill, 32u ),
			        context.constant( 32, 2 * bits ) } );
			value = context.append( ir::width::b32, ir::bitwise_or{ value, fill } );
		}
		return lift_context::assign( operation.destination.id, value );
	}
}
