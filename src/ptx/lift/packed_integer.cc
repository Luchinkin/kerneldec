// Packed set: Recreated from the PTX ISA 9.5 documentation; not executed on hardware
// (requires sm_107f).
#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role binary_roles[]{ exact, exact, exact };
		constexpr operand_role unary_roles[]{ exact, exact };
		constexpr isa_version half_lanes_version{ 8, 0 };
		constexpr isa_version byte_lanes_version{ 9, 2 };
		constexpr std::string_view byte_lanes_targets[]{ "sm_107f", "sm_120f" };

		struct spelling
		{
			packed_operation operation{};
			packed_format format{};
			bool qualified{};
		};

		// PTX ISA 9.7.1.1-9.7.1.14: `.u16x2`/`.s16x2` add/min/max and `{min,max}.relu.s32`
		// need PTX 8.0 and sm_90; the `.u8x4`/`.s8x4` forms, `neg.s8x4`, and the `.sat`
		// forms besides `.s32` need PTX 9.2 on the sm_107f or sm_120f families.
		constexpr spelling spellings[]{
		    { packed_operation::add, packed_format::u16x2, false },
		    { packed_operation::add, packed_format::s16x2, false },
		    { packed_operation::minimum, packed_format::u16x2, false },
		    { packed_operation::minimum, packed_format::s16x2, false },
		    { packed_operation::minimum, packed_format::s16x2, true },
		    { packed_operation::minimum, packed_format::s32, true },
		    { packed_operation::maximum, packed_format::u16x2, false },
		    { packed_operation::maximum, packed_format::s16x2, false },
		    { packed_operation::maximum, packed_format::s16x2, true },
		    { packed_operation::maximum, packed_format::s32, true },
		    { packed_operation::add, packed_format::u8x4, false },
		    { packed_operation::add, packed_format::s8x4, false },
		    { packed_operation::add, packed_format::u8x4, true },
		    { packed_operation::add, packed_format::s8x4, true },
		    { packed_operation::add, packed_format::u16x2, true },
		    { packed_operation::add, packed_format::s16x2, true },
		    { packed_operation::add, packed_format::u32, true },
		    { packed_operation::subtract, packed_format::u8x4, false },
		    { packed_operation::subtract, packed_format::s8x4, false },
		    { packed_operation::subtract, packed_format::u8x4, true },
		    { packed_operation::subtract, packed_format::s8x4, true },
		    { packed_operation::minimum, packed_format::u8x4, false },
		    { packed_operation::minimum, packed_format::s8x4, false },
		    { packed_operation::minimum, packed_format::s8x4, true },
		    { packed_operation::maximum, packed_format::u8x4, false },
		    { packed_operation::maximum, packed_format::s8x4, false },
		    { packed_operation::maximum, packed_format::s8x4, true },
		    { packed_operation::negate, packed_format::s8x4, false },
		};

		constexpr instruction_rule arithmetic_rules[]{
		    { "add.u16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "add.s16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "min.u16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "min.s16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "min.relu.s16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "min.relu.s32", {}, binary_roles, half_lanes_version, 90 },
		    { "max.u16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "max.s16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "max.relu.s16x2", {}, binary_roles, half_lanes_version, 90 },
		    { "max.relu.s32", {}, binary_roles, half_lanes_version, 90 },
		    { "add.u8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "add.s8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "add.sat.u8x4", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "add.sat.s8x4", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "add.sat.u16x2", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "add.sat.s16x2", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "add.sat.u32", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "sub.u8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "sub.s8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "sub.sat.u8x4", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "sub.sat.s8x4", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "min.u8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "min.s8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "min.relu.s8x4", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "max.u8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "max.s8x4", {}, binary_roles, byte_lanes_version, 107, byte_lanes_targets },
		    { "max.relu.s8x4", {}, binary_roles, byte_lanes_version, 107,
		        byte_lanes_targets },
		    { "neg.s8x4", {}, unary_roles, byte_lanes_version, 107, byte_lanes_targets },
		};
		static_assert( std::size( arithmetic_rules ) == std::size( spellings ) );

		// PTX ISA 9.7.7.1: only unsigned lanes allow lo/ls/hi/hs.
		constexpr std::string_view set_targets[]{ "sm_107f" };
		struct set_spelling
		{
			packed_operation operation;
			packed_format format;
			std::string_view name;
		};
		constexpr set_spelling set_spellings[]{
		    { packed_operation::set_eq, packed_format::u16x2, "set.eq.u16x2" },
		    { packed_operation::set_ne, packed_format::u16x2, "set.ne.u16x2" },
		    { packed_operation::set_lt, packed_format::u16x2, "set.lt.u16x2" },
		    { packed_operation::set_le, packed_format::u16x2, "set.le.u16x2" },
		    { packed_operation::set_gt, packed_format::u16x2, "set.gt.u16x2" },
		    { packed_operation::set_ge, packed_format::u16x2, "set.ge.u16x2" },
		    { packed_operation::set_lo, packed_format::u16x2, "set.lo.u16x2" },
		    { packed_operation::set_ls, packed_format::u16x2, "set.ls.u16x2" },
		    { packed_operation::set_hi, packed_format::u16x2, "set.hi.u16x2" },
		    { packed_operation::set_hs, packed_format::u16x2, "set.hs.u16x2" },
		    { packed_operation::set_eq, packed_format::s16x2, "set.eq.s16x2" },
		    { packed_operation::set_ne, packed_format::s16x2, "set.ne.s16x2" },
		    { packed_operation::set_lt, packed_format::s16x2, "set.lt.s16x2" },
		    { packed_operation::set_le, packed_format::s16x2, "set.le.s16x2" },
		    { packed_operation::set_gt, packed_format::s16x2, "set.gt.s16x2" },
		    { packed_operation::set_ge, packed_format::s16x2, "set.ge.s16x2" },
		    { packed_operation::set_eq, packed_format::u8x4, "set.eq.u8x4" },
		    { packed_operation::set_ne, packed_format::u8x4, "set.ne.u8x4" },
		    { packed_operation::set_lt, packed_format::u8x4, "set.lt.u8x4" },
		    { packed_operation::set_le, packed_format::u8x4, "set.le.u8x4" },
		    { packed_operation::set_gt, packed_format::u8x4, "set.gt.u8x4" },
		    { packed_operation::set_ge, packed_format::u8x4, "set.ge.u8x4" },
		    { packed_operation::set_lo, packed_format::u8x4, "set.lo.u8x4" },
		    { packed_operation::set_ls, packed_format::u8x4, "set.ls.u8x4" },
		    { packed_operation::set_hi, packed_format::u8x4, "set.hi.u8x4" },
		    { packed_operation::set_hs, packed_format::u8x4, "set.hs.u8x4" },
		    { packed_operation::set_eq, packed_format::s8x4, "set.eq.s8x4" },
		    { packed_operation::set_ne, packed_format::s8x4, "set.ne.s8x4" },
		    { packed_operation::set_lt, packed_format::s8x4, "set.lt.s8x4" },
		    { packed_operation::set_le, packed_format::s8x4, "set.le.s8x4" },
		    { packed_operation::set_gt, packed_format::s8x4, "set.gt.s8x4" },
		    { packed_operation::set_ge, packed_format::s8x4, "set.ge.s8x4" },
		};

		constexpr auto rules = []
		{
			std::array<instruction_rule,
			    std::size( arithmetic_rules ) + std::size( set_spellings )>
			    result{};
			std::size_t index = 0;
			for ( const auto& rule : arithmetic_rules )
			{
				result[ index++ ] = rule;
			}
			for ( const auto& entry : set_spellings )
			{
				result[ index++ ] = { entry.name, {}, binary_roles, { 9, 4 }, 107,
				    set_targets, true };
			}
			return result;
		}();
		static_assert( static_cast<unsigned>( packed_operation::set_hs )
		    == static_cast<unsigned>( ir::packed_operation::set_hs ) );

		bool is_word( packed_format format )
		{
			return format == packed_format::u32 || format == packed_format::s32;
		}

		bool is_signed_format( packed_format format )
		{
			return format == packed_format::s32 || format == packed_format::s16x2
			    || format == packed_format::s8x4;
		}

		std::uint8_t lane_bits( packed_format format )
		{
			switch ( format )
			{
			case packed_format::u32:
			case packed_format::s32:
				return 32;
			case packed_format::u16x2:
			case packed_format::s16x2:
				return 16;
			case packed_format::u8x4:
			case packed_format::s8x4:
				return 8;
			}
			std::unreachable();
		}

		const instruction_rule& rule_of( const packed_integer& value )
		{
			const bool qualified = value.saturate || value.relu;
			if ( value.operation >= packed_operation::set_eq )
			{
				for ( std::size_t index = 0; index < std::size( set_spellings );
				    ++index )
				{
					const auto& candidate = set_spellings[ index ];
					if ( candidate.operation == value.operation
					    && candidate.format == value.format )
					{
						return rules[ std::size( arithmetic_rules )
						    + index ];
					}
				}
				std::unreachable();
			}
			for ( std::size_t index = 0; index < std::size( spellings ); ++index )
			{
				const auto& candidate = spellings[ index ];
				if ( candidate.operation == value.operation
				    && candidate.format == value.format
				    && candidate.qualified == qualified )
				{
					return rules[ index ];
				}
			}
			std::unreachable();
		}

		// ptxas accepts only `.b32` (or `.f16x2`) registers for the lane formats, no
		// immediates.
		check_result check_lane_register(
		    const lift_context& context, register_id id, source_span span )
		{
			const auto kind = context.register_type( id ).kind;
			if ( kind == type_class::bit || kind == type_class::half_pair )
			{
				return {};
			}
			return lift_context::failure( span, "expected a .b32 or .f16x2 register" );
		}

		check_result check_lane_operand( const lift_context& context, const operand& value )
		{
			const auto* reg = std::get_if<register_id>( &value.value );
			if ( !reg )
			{
				return lift_context::failure(
				    value.span, "expected a .b32 or .f16x2 register" );
			}
			return check_lane_register( context, *reg, value.span );
		}
	}

	std::span<const instruction_rule> packed_integer_rules()
	{
		return rules;
	}

	instruction_view describe( const packed_integer& value )
	{
		const scalar_type type{ !is_word( value.format ) ? type_class::bit
		        : value.format == packed_format::s32     ? type_class::signed_integer
		                                                 : type_class::unsigned_integer,
		    32 };
		if ( value.operation == packed_operation::negate )
		{
			return {
			    &rule_of( value ), { type }, 0, { &value.destination, &value.left } };
		}
		return { &rule_of( value ), { type }, 0,
		    { &value.destination, &value.left, &value.right } };
	}

	lower_result lower( lift_context& context, const packed_integer& operation )
	{
		const bool negate = operation.operation == packed_operation::negate;
		if ( !is_word( operation.format ) )
		{
			if ( auto checked = check_lane_register(
			         context, operation.destination.id, operation.destination.span );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( auto checked = check_lane_operand( context, operation.left );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( !negate )
			{
				if ( auto checked = check_lane_operand( context, operation.right );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
		}
		const auto left = context.read_operand( operation.left, 32 );
		const auto right = negate ? left : context.read_operand( operation.right, 32 );
		const auto value = context.append( ir::width::b32,
		    ir::packed_integer{ static_cast<ir::packed_operation>( operation.operation ),
		        lane_bits( operation.format ), is_signed_format( operation.format ),
		        operation.saturate, operation.relu, left, right } );
		return lift_context::assign( operation.destination.id, value );
	}
}
