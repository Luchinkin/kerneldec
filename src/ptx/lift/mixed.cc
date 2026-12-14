// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires
// sm_107f for mixed pairs or sm_100a/sm_103a for alternate formats). Scalars are sm_100+.
#include "families.hh"

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum mixed_format;
		using enum mixed_operation;
		using enum float_mode;

		struct signature
		{
			mixed_operation operation;
			float_mode mode;
			std::array<mixed_format, 4> formats;
			std::uint8_t count;
			bool flush{};
			bool saturate{};
			bool finite{};

			auto operator<=>( const signature& ) const = default;
		};

		constexpr mixed_format alternate_inputs[]{
		    e5m2x4, e4m3x4, e3m2x4, e2m3x4, e2m1x4, e2m1p4x4, ue8m0x4 };
		constexpr std::string_view pair_targets[]{ "sm_107f" };
		constexpr std::string_view alternate_targets[]{ "sm_100a", "sm_103a" };

		constexpr auto signatures = []
		{
			std::array<signature, 56 + 36 + 896> result{};
			std::size_t next = 0;
			for ( const auto op : { add, subtract, multiply, fused_multiply_add } )
			{
				for ( const auto mode : { implicit, nearest_even, toward_zero,
				          toward_negative, toward_positive } )
				{
					// ISA 9.7.5: ptxas requires explicit rounding for both
					// fma forms, as in the notes despite the optional syntax.
					if ( op != multiply
					    && ( op != fused_multiply_add || mode != implicit ) )
					{
						for ( const auto a : { f16, bf16 } )
						{
							for ( const bool sat : { false, true } )
							{
								result[ next++ ] = { op, mode,
								    { f32, a }, 2, false, sat };
							}
						}
						for ( const auto a : { f16x2, bf16x2 } )
						{
							result[ next++ ] = op == fused_multiply_add
							    ? signature{ op, mode,
							          { f32x2, a, f32x2, f32x2 }, 4 }
							    : signature{ op, mode,
							          { f32x2, a, f32x2 }, 3 };
						}
					}
					if ( op != fused_multiply_add && mode == toward_zero )
					{
						result[ next++ ] = {
						    op, mode, { f16x2, f32x2, f32x2 }, 3, true };
						result[ next++ ]
						    = { op, mode, { bf16x2, f32x2, f32x2 }, 3 };
					}
					if ( op == multiply && mode == implicit )
					{
						result[ next++ ]
						    = { op, mode, { f16x2, f16x2, bf16x2 }, 3 };
						result[ next++ ]
						    = { op, mode, { bf16x2, bf16x2, f16x2 }, 3 };
					}

					// ISA 9.7.6: all four operations allow implicit rounding.
					if ( mode != implicit && mode != nearest_even )
					{
						continue;
					}
					for ( const auto d : { e5m2x4, e4m3x4 } )
					{
						for ( const auto a : alternate_inputs )
						{
							if ( op == add || op == subtract )
							{
								result[ next++ ]
								    = { op, mode, { d, a }, 2 };
								result[ next++ ]
								    = { op, mode, { d, a }, 2,
								        false, false, true };
								continue;
							}
							for ( const auto b : alternate_inputs )
							{
								result[ next++ ]
								    = { op, mode, { d, a, b }, 3 };
								result[ next++ ]
								    = { op, mode, { d, a, b }, 3,
								        false, false, true };
							}
						}
					}
				}
			}
			return result;
		}();
		static_assert( std::ranges::is_sorted( signatures ) );

		struct spelling
		{
			char text[ 48 ]{};
			std::size_t size{};

			constexpr void append( std::string_view part )
			{
				const auto* data = part.data();
				for ( std::size_t remaining = part.size(); remaining != 0;
				    --remaining )
				{
					text[ size++ ] = *data++;
				}
			}
		};

		constexpr auto spellings = []
		{
			constexpr std::string_view operations[]{ "add", "sub", "mul", "fma" };
			constexpr std::string_view rounding[]{ "", ".rn", ".rz", ".rm", ".rp" };
			constexpr std::string_view formats[]{ ".f32", ".f16", ".bf16", ".f32x2",
			    ".f16x2", ".bf16x2", ".e5m2x4", ".e4m3x4", ".e3m2x4", ".e2m3x4",
			    ".e2m1x4", ".e2m1p4x4", ".ue8m0x4" };
			std::array<spelling, signatures.size()> result{};
			for ( std::size_t i = 0; i < signatures.size(); ++i )
			{
				const auto& row = signatures[ i ];
				auto& text = result[ i ];
				text.append( operations[ std::to_underlying( row.operation ) ] );
				if ( row.flush && row.operation == multiply )
				{
					text.append( ".ftz" );
				}
				text.append( rounding[ std::to_underlying( row.mode ) ] );
				if ( row.flush && row.operation != multiply )
				{
					text.append( ".ftz" );
				}
				if ( row.saturate || row.finite )
				{
					text.append( row.finite ? ".satfinite" : ".sat" );
				}
				for ( unsigned j = 0; j < row.count; ++j )
				{
					text.append(
					    formats[ std::to_underlying( row.formats[ j ] ) ] );
				}
			}
			return result;
		}();

		constexpr auto rules = []
		{
			std::array<instruction_rule, signatures.size()> result{};
			for ( std::size_t i = 0; i < signatures.size(); ++i )
			{
				const auto d = signatures[ i ].formats[ 0 ];
				const std::string_view name{
				    spellings[ i ].text, spellings[ i ].size };
				if ( d == f32 )
				{
					result[ i ] = { name, {}, {}, { 8, 6 }, 100 };
				}
				else if ( d == e5m2x4 || d == e4m3x4 )
				{
					result[ i ] = {
					    name, {}, {}, { 9, 4 }, 100, alternate_targets, true };
				}
				else
				{
					result[ i ]
					    = { name, {}, {}, { 9, 4 }, 107, pair_targets, true };
				}
			}
			return result;
		}();

		constexpr instruction_rule invalid{ "mixed arithmetic", {}, {} };

		const instruction_rule& rule_of( const mixed_arithmetic& value )
		{
			const signature key{ value.operation, value.mode, value.formats,
			    value.format_count, value.flush_subnormals, value.saturate,
			    value.saturate_finite };
			const auto it = std::ranges::lower_bound( signatures, key );
			return it != signatures.end() && *it == key
			    ? rules[ static_cast<std::size_t>( it - signatures.begin() ) ]
			    : invalid;
		}

		source_span opcode_span(
		    const lift_context& context, const mixed_arithmetic& value )
		{
			for ( const auto& instruction : context.scope().instructions )
			{
				if ( std::get_if<mixed_arithmetic>( &instruction.operation )
				    == &value )
				{
					return instruction.opcode_span;
				}
			}
			return value.destination.span;
		}

		check_result check_storage(
		    const lift_context& context, register_operand reg, mixed_format format )
		{
			if ( reg.id.index >= context.scope().registers.size() )
			{
				return lift_context::failure(
				    reg.span, "register ID is out of range" );
			}
			const auto actual = context.register_type( reg.id );
			const auto require
			    = [ & ]( scalar_type expected, const char* message ) -> check_result
			{
				if ( actual == expected
				    || actual == scalar_type{ type_class::bit, expected.bits } )
				{
					return {};
				}
				return lift_context::failure( reg.span, message );
			};
			switch ( format )
			{
			case f32:
				return require( { type_class::floating_point, 32 },
				    "expected a .b32 or .f32 register" );
			case f16:
				return require( { type_class::floating_point, 16 },
				    "expected a .b16 or .f16 register" );
			case f16x2:
				return require( { type_class::half_pair, 32 },
				    "expected a .b32 or .f16x2 register" );
			case f32x2:
				return require(
				    { type_class::bit, 64 }, "expected a .b64 register" );
			case bf16:
			case e2m1x4:
				return require(
				    { type_class::bit, 16 }, "expected a .b16 register" );
			default:
				return require(
				    { type_class::bit, 32 }, "expected a .b32 register" );
			}
		}
	}

	std::span<const instruction_rule> mixed_rules()
	{
		return rules;
	}

	instruction_view describe( const mixed_arithmetic& value )
	{
		return { &rule_of( value ) };
	}

	lower_result lower( lift_context& context, const mixed_arithmetic& operation )
	{
		const auto& rule = rule_of( operation );
		const auto& formats = operation.formats;
		const bool fused = operation.operation == fused_multiply_add;
		if ( &rule == &invalid )
		{
			const auto span = opcode_span( context, operation );
			if ( fused && operation.mode == implicit
			    && ( formats[ 0 ] == f32 || formats[ 0 ] == f32x2 ) )
			{
				return lift_context::failure(
				    span, "mixed fma requires an explicit rounding mode" );
			}
			return lift_context::failure( span,
			    "unsupported mixed arithmetic format, rounding or modifier "
			    "combination" );
		}
		if ( auto checked = check_storage( context, operation.destination, formats[ 0 ] );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}

		// A shared .cdtype supplies C; scalar fma also shares .abtype. For
		// pair fma the syntax (and ptxas) requires a full .f32x2 B, not two halves.
		const auto second = operation.format_count > 2 ? formats[ 2 ]
		    : fused                                    ? formats[ 1 ]
		                                               : formats[ 0 ];
		const std::array inputs{ formats[ 1 ], second,
		    operation.format_count == 4 ? formats[ 3 ] : formats[ 0 ] };
		ir::mixed_arithmetic result{ rule.mnemonic, { operation.destination.id.index }, {},
		    static_cast<std::uint8_t>( fused ? 3 : 2 ) };
		for ( unsigned i = 0; i < result.source_count; ++i )
		{
			const auto& source = operation.sources[ i ];
			if ( const auto* id = std::get_if<register_id>( &source.value ) )
			{
				if ( auto checked
				    = check_storage( context, { *id, source.span }, inputs[ i ] );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				result.sources[ i ] = context.read_register( *id );
			}
			else if ( inputs[ i ] == f32
			    && std::holds_alternative<immediate>( source.value ) )
			{
				auto value = context.read_operand(
				    source, { type_class::floating_point, 32 } );
				if ( !value )
				{
					return std::unexpected( std::move( value.error() ) );
				}
				result.sources[ i ] = *value;
			}
			else
			{
				return lift_context::failure( source.span,
				    inputs[ i ] == f32
				        ? "expected a .f32 register or floating-point literal"
				        : "expected a register for mixed arithmetic" );
			}
		}
		return result;
	}
}
