// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90a).
#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		constexpr std::string_view warpgroup_targets[]{ "sm_90a" };

		// PTX ISA 9.7.17.5.1 and 9.7.17.6.2, restricted to ptxas register classes.
		// Packed A data other than .f16x2 and integers requires .b32.
		enum class register_class : std::uint8_t
		{
			half,
			single,
			integer,
			bits,
		};

		struct warpgroup_form
		{
			warpgroup_qualifiers qualifiers;
			std::uint16_t accumulators{};
			register_class accumulator_kind{};
			register_class a_kind{};
			// imm-scale-a and imm-scale-b (floating-point variants).
			bool scaled{};
			// imm-trans-a (descriptor A only) and imm-trans-b (.f16/.bf16 variants).
			bool transposable{};
			// The largest sparsity selector (PTX ISA 9.7.17.6.3 table of sp-sel values).
			std::uint8_t selector_limit{};
		};

		std::string_view type_spelling( matrix_type type )
		{
			switch ( type )
			{
			case matrix_type::f16:
				return ".f16";
			case matrix_type::bf16:
				return ".bf16";
			case matrix_type::tf32:
				return ".tf32";
			case matrix_type::f32:
				return ".f32";
			case matrix_type::e4m3:
				return ".e4m3";
			case matrix_type::e5m2:
				return ".e5m2";
			case matrix_type::s8:
				return ".s8";
			case matrix_type::u8:
				return ".u8";
			case matrix_type::b1:
				return ".b1";
			case matrix_type::s32:
				return ".s32";
			default:
				return ".?";
			}
		}

		std::string spelling( const warpgroup_qualifiers& value )
		{
			std::string result = "wgmma.";
			switch ( value.operation )
			{
			case warpgroup_operation::fence:
				return result + "fence.sync.aligned";
			case warpgroup_operation::commit_group:
				return result + "commit_group.sync.aligned";
			case warpgroup_operation::wait_group:
				return result + "wait_group.sync.aligned";
			case warpgroup_operation::mma_async:
				break;
			}
			result += value.sparse ? "mma_async.sp.sync.aligned.m"
			                       : "mma_async.sync.aligned.m";
			result += std::to_string( value.m );
			result += 'n';
			result += std::to_string( value.n );
			result += 'k';
			result += std::to_string( value.k );
			if ( value.saturation == warpgroup_saturation::after_shape )
			{
				result += ".satfinite";
			}
			for ( std::size_t index = 0; index < value.type_count; ++index )
			{
				result += type_spelling( value.types[ index ] );
			}
			if ( value.saturation == warpgroup_saturation::after_types )
			{
				result += ".satfinite";
			}
			if ( value.and_popc )
			{
				result += ".and.popc";
			}
			return result;
		}

		class catalog
		{
		public:
			catalog()
			{
				for ( const auto operation :
				    { warpgroup_operation::fence, warpgroup_operation::commit_group,
				        warpgroup_operation::wait_group } )
				{
					add( { { operation } }, { 8, 0 } );
				}
				for ( const bool sparse : { false, true } )
				{
					add_floating( sparse );
					add_integer( sparse );
				}
				add_single_bit();
				rules_.reserve( names_.size() );
				for ( std::size_t index = 0; index < names_.size(); ++index )
				{
					rules_.push_back( { names_[ index ], {}, {},
					    versions_[ index ], 90, warpgroup_targets, true } );
					index_.emplace( names_[ index ], index );
				}
			}

			[[nodiscard]] std::optional<std::size_t> find( std::string_view name ) const
			{
				const auto found = index_.find( name );
				if ( found == index_.end() )
				{
					return std::nullopt;
				}
				return found->second;
			}

			[[nodiscard]] const warpgroup_form& form( std::size_t index ) const
			{
				return forms_[ index ];
			}

			[[nodiscard]] const instruction_rule& rule( std::size_t index ) const
			{
				return rules_[ index ];
			}

			[[nodiscard]] std::span<const instruction_rule> rules() const noexcept
			{
				return rules_;
			}

		private:
			void add( const warpgroup_form& value, isa_version version )
			{
				forms_.push_back( value );
				names_.push_back( spelling( value.qualifiers ) );
				versions_.push_back( version );
			}

			static warpgroup_qualifiers mma( bool sparse, std::uint16_t n,
			    std::uint16_t k, std::array<matrix_type, 3> types )
			{
				warpgroup_qualifiers result{};
				result.operation = warpgroup_operation::mma_async;
				result.sparse = sparse;
				result.m = 64;
				result.n = n;
				result.k = k;
				result.types = types;
				result.type_count = 3;
				return result;
			}

			// N = 8 * i, i = 1..32 (PTX ISA 9.7.17.5.1 "Matrix Shape").
			static std::vector<std::uint16_t> floating_widths()
			{
				std::vector<std::uint16_t> result;
				for ( std::uint16_t n = 8; n <= 256; n += 8 )
				{
					result.push_back( n );
				}
				return result;
			}

			// N = 8 * i, i = 1..4, and 16 * i, i = 3..16 (the .s32 and .b1 fragment tables;
			// the dense integer syntax list stops at n224, but its fragment table, the sparse
			// list and ptxas include n240 and n256).
			static std::vector<std::uint16_t> integer_widths()
			{
				std::vector<std::uint16_t> result{ 8, 16, 24 };
				for ( std::uint16_t n = 32; n <= 256; n += 16 )
				{
					result.push_back( n );
				}
				return result;
			}

			static isa_version introduced( bool sparse )
			{
				return sparse ? isa_version{ 8, 2 } : isa_version{ 8, 0 };
			}

			void add_floating( bool sparse )
			{
				using enum matrix_type;
				const auto scale = sparse ? 2 : 1;
				const std::uint8_t pair_selector = sparse ? 1 : 0;
				for ( const auto n : floating_widths() )
				{
					const auto half_count = static_cast<std::uint16_t>( n / 4 );
					const auto single_count
					    = static_cast<std::uint16_t>( n / 2 );
					for ( const auto d : { f16, f32 } )
					{
						add( { mma( sparse, n,
						           static_cast<std::uint16_t>( 16 * scale ),
						           { d, f16, f16 } ),
						         d == f16 ? half_count : single_count,
						         d == f16 ? register_class::half
						                  : register_class::single,
						         register_class::half, true, true,
						         pair_selector },
						    introduced( sparse ) );
					}
					add( { mma( sparse, n,
					           static_cast<std::uint16_t>( 16 * scale ),
					           { f32, bf16, bf16 } ),
					         single_count, register_class::single,
					         register_class::half, true, true, pair_selector },
					    introduced( sparse ) );
					add( { mma( sparse, n,
					           static_cast<std::uint16_t>( 8 * scale ),
					           { f32, tf32, tf32 } ),
					         single_count, register_class::single,
					         register_class::bits, true, false, pair_selector },
					    introduced( sparse ) );
					for ( const auto d : { f16, f32 } )
					{
						for ( const auto a : { e4m3, e5m2 } )
						{
							for ( const auto b : { e4m3, e5m2 } )
							{
								add( { mma( sparse, n,
								           static_cast<
								               std::uint16_t>(
								               32 * scale ),
								           { d, a, b } ),
								         d == f16 ? half_count
								                  : single_count,
								         d == f16
								             ? register_class::half
								             : register_class::
								                   single,
								         register_class::bits, true,
								         false, 0 },
								    introduced( sparse ) );
							}
						}
					}
				}
			}

			void add_integer( bool sparse )
			{
				using enum matrix_type;
				for ( const auto n : integer_widths() )
				{
					for ( const auto a : { s8, u8 } )
					{
						for ( const auto b : { s8, u8 } )
						{
							// .u8.s8 and .s8.u8: PTX ISA 8.4.
							const auto version = a != b
							    ? isa_version{ 8, 4 }
							    : introduced( sparse );
							for ( const auto saturation :
							    { warpgroup_saturation::none,
							        warpgroup_saturation::after_shape,
							        warpgroup_saturation::
							            after_types } )
							{
								auto qualifiers = mma( sparse, n,
								    static_cast<std::uint16_t>(
								        sparse ? 64 : 32 ),
								    { s32, a, b } );
								qualifiers.saturation = saturation;
								add( { qualifiers,
								         static_cast<std::uint16_t>(
								             n / 2 ),
								         register_class::integer,
								         register_class::integer,
								         false, false, 0 },
								    version );
							}
						}
					}
				}
			}

			void add_single_bit()
			{
				using enum matrix_type;
				for ( const auto n : integer_widths() )
				{
					auto qualifiers = mma( false, n, 256, { s32, b1, b1 } );
					qualifiers.and_popc = true;
					add( { qualifiers, static_cast<std::uint16_t>( n / 2 ),
					         register_class::integer, register_class::bits,
					         false, false, 0 },
					    { 8, 0 } );
				}
			}

			std::vector<warpgroup_form> forms_;
			std::vector<std::string> names_;
			std::vector<isa_version> versions_;
			std::vector<instruction_rule> rules_;
			std::unordered_map<std::string_view, std::size_t> index_;
		};

		const catalog& warpgroup_catalog()
		{
			static const catalog value;
			return value;
		}

		constexpr instruction_rule unknown_rule{ "wgmma instruction", {}, {} };

		bool accepts( register_class kind, scalar_type type )
		{
			if ( type.bits != 32 )
			{
				return false;
			}
			switch ( kind )
			{
			case register_class::half:
				return type.kind == type_class::half_pair
				    || type.kind == type_class::bit;
			case register_class::single:
				return type.kind == type_class::floating_point
				    || type.kind == type_class::bit;
			case register_class::integer:
				return type.kind == type_class::bit
				    || type.kind == type_class::unsigned_integer
				    || type.kind == type_class::signed_integer;
			case register_class::bits:
				return type.kind == type_class::bit;
			}
			return false;
		}

		std::string_view requirement( register_class kind )
		{
			switch ( kind )
			{
			case register_class::half:
				return "expected a .f16x2 or .b32 register";
			case register_class::single:
				return "expected a .f32 or .b32 register";
			case register_class::integer:
				return "expected a 32-bit integer or bit-size register";
			case register_class::bits:
				return "expected a .b32 register";
			}
			return {};
		}

		const immediate* integer_literal( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			return literal != nullptr && literal->kind == literal_kind::integer
			    ? literal
			    : nullptr;
		}

		class warpgroup_lowering
		{
		public:
			warpgroup_lowering( lift_context& context, std::string name )
			    : context_( context )
			{
				result_.opcode = std::move( name );
			}

			check_result fragment( std::span<const register_operand> registers,
			    source_span span, std::size_t count, register_class kind,
			    bool accumulator )
			{
				if ( registers.size() != count )
				{
					return lift_context::failure( span,
					    "'" + result_.opcode + "' expects "
					        + std::to_string( count )
					        + " registers in this fragment" );
				}
				for ( const auto& reg : registers )
				{
					if ( !accepts( kind, context_.register_type( reg.id ) ) )
					{
						return lift_context::failure(
						    reg.span, std::string( requirement( kind ) ) );
					}
					result_.operands.push_back( accumulator
					        ? ir::warpgroup_operand{ ir::warpgroup_operand_kind::
					                                     accumulator,
					              ir::width::b32, reg.id.index }
					        : ir::warpgroup_operand{
					              ir::warpgroup_operand_kind::input,
					              ir::width::b32,
					              context_.read_register( reg.id ).index } );
				}
				result_.groups.push_back(
				    { true, static_cast<std::uint8_t>( registers.size() ) } );
				return {};
			}

			check_result register_input(
			    const operand& value, unsigned bits, std::string_view role )
			{
				const auto* reg = std::get_if<register_id>( &value.value );
				const auto type = reg != nullptr ? context_.register_type( *reg )
				                                 : scalar_type{};
				if ( reg == nullptr || type.bits != bits
				    || !( type.kind == type_class::bit
				        || type.kind == type_class::unsigned_integer
				        || type.kind == type_class::signed_integer ) )
				{
					return lift_context::failure( value.span,
					    "expected a " + std::to_string( bits )
					        + "-bit integer or bit-size register for "
					        + std::string( role ) );
				}
				scalar( { ir::warpgroup_operand_kind::input, width_of( bits ),
				    context_.read_register( *reg ).index } );
				return {};
			}

			check_result constant( const operand& value,
			    std::initializer_list<std::int64_t> allowed, std::string_view role )
			{
				const auto* literal = integer_literal( value );
				std::optional<std::int64_t> chosen;
				std::string listed;
				for ( const auto candidate : allowed )
				{
					listed += listed.empty() ? "" : ", ";
					listed += std::to_string( candidate );
					if ( literal != nullptr
					    && literal->value
					        == static_cast<std::uint64_t>( candidate ) )
					{
						chosen = candidate;
					}
				}
				if ( !chosen )
				{
					return lift_context::failure( value.span,
					    "'" + result_.opcode + "' requires "
					        + std::string( role ) + " in {" + listed + "}" );
				}
				scalar( { ir::warpgroup_operand_kind::immediate, ir::width::b32,
				    static_cast<std::uint64_t>( *chosen ) } );
				return {};
			}

			// scale-d: a predicate register or the constant 0 or 1.
			check_result scale( const operand& value )
			{
				if ( const auto* reg = std::get_if<register_id>( &value.value ) )
				{
					if ( context_.register_type( *reg ).kind
					    != type_class::predicate )
					{
						return lift_context::failure( value.span,
						    "expected a .pred register or 0 or 1 for "
						    "scale-d" );
					}
					const auto one = context_.constant( 32, 1 );
					const auto zero = context_.constant( 32, 0 );
					const auto selected = context_.append( ir::width::b32,
					    ir::select{
					        context_.read_register( *reg ), one, zero } );
					scalar( { ir::warpgroup_operand_kind::predicate,
					    ir::width::b32, selected.index } );
					return {};
				}
				return constant( value, { 0, 1 }, "scale-d" );
			}

			check_result count( const operand& value )
			{
				const auto* literal = integer_literal( value );
				if ( literal == nullptr || literal->value > 0xffffffffull )
				{
					return lift_context::failure( value.span,
					    "'" + result_.opcode
					        + "' requires an integer constant in the range "
					          "0..4294967295" );
				}
				scalar( { ir::warpgroup_operand_kind::immediate, ir::width::b32,
				    literal->value } );
				return {};
			}

			ir::warpgroup_statement take()
			{
				return std::move( result_ );
			}

			[[nodiscard]] const std::string& name() const noexcept
			{
				return result_.opcode;
			}

		private:
			void scalar( const ir::warpgroup_operand& value )
			{
				result_.operands.push_back( value );
				result_.groups.push_back( { false, 1 } );
			}

			lift_context& context_;
			ir::warpgroup_statement result_;
		};

		check_result lower_mma( warpgroup_lowering& lowering, const warpgroup_form& form,
		    const warpgroup_instruction& operation )
		{
			const auto& qualifiers = form.qualifiers;
			if ( auto checked
			    = lowering.fragment( operation.accumulators, operation.accumulator_span,
			        form.accumulators, form.accumulator_kind, true );
			    !checked )
			{
				return checked;
			}
			const bool a_descriptor = operation.a_registers.empty();
			const std::size_t expected = ( a_descriptor ? 1u : 0u ) + 1u
			    + ( qualifiers.sparse ? 2u : 0u ) + 1u + ( form.scaled ? 2u : 0u )
			    + ( form.transposable ? ( a_descriptor ? 2u : 1u ) : 0u );
			const auto& scalars = operation.scalars;
			if ( scalars.size() != expected )
			{
				const auto span = scalars.size() > expected
				    ? scalars[ expected ].span
				    : scalars.empty() ? operation.a_span
				                      : scalars.back().span;
				return lift_context::failure( span,
				    "'" + lowering.name() + "' expects "
				        + std::to_string( expected + ( a_descriptor ? 0u : 1u ) )
				        + " operands after the accumulator fragment" );
			}
			std::size_t next = 0;
			if ( a_descriptor )
			{
				if ( auto checked
				    = lowering.register_input( scalars[ next++ ], 64, "a-desc" );
				    !checked )
				{
					return checked;
				}
			}
			else if ( auto checked = lowering.fragment( operation.a_registers,
			              operation.a_span, 4, form.a_kind, false );
			    !checked )
			{
				return checked;
			}
			if ( auto checked
			    = lowering.register_input( scalars[ next++ ], 64, "b-desc" );
			    !checked )
			{
				return checked;
			}
			if ( qualifiers.sparse )
			{
				if ( auto checked
				    = lowering.register_input( scalars[ next++ ], 32, "sp-meta" );
				    !checked )
				{
					return checked;
				}
				const auto selector = form.selector_limit == 0
				    ? lowering.constant( scalars[ next ], { 0 }, "sp-sel" )
				    : lowering.constant( scalars[ next ], { 0, 1 }, "sp-sel" );
				++next;
				if ( !selector )
				{
					return selector;
				}
			}
			if ( auto checked = lowering.scale( scalars[ next++ ] ); !checked )
			{
				return checked;
			}
			if ( form.scaled )
			{
				for ( const auto* role : { "imm-scale-a", "imm-scale-b" } )
				{
					if ( auto checked = lowering.constant(
					         scalars[ next++ ], { -1, 1 }, role );
					    !checked )
					{
						return checked;
					}
				}
			}
			if ( form.transposable )
			{
				if ( a_descriptor )
				{
					if ( auto checked = lowering.constant(
					         scalars[ next++ ], { 0, 1 }, "imm-trans-a" );
					    !checked )
					{
						return checked;
					}
				}
				if ( auto checked = lowering.constant(
				         scalars[ next++ ], { 0, 1 }, "imm-trans-b" );
				    !checked )
				{
					return checked;
				}
			}
			return {};
		}
	}

	std::span<const instruction_rule> wgmma_rules()
	{
		return warpgroup_catalog().rules();
	}

	instruction_view describe( const warpgroup_instruction& value )
	{
		const auto& table = warpgroup_catalog();
		const auto index = table.find( spelling( value.qualifiers ) );
		return { index ? &table.rule( *index ) : &unknown_rule, {}, 0, {} };
	}

	lower_result lower( lift_context& context, const warpgroup_instruction& operation )
	{
		const auto& table = warpgroup_catalog();
		auto name = spelling( operation.qualifiers );
		const auto index = table.find( name );
		if ( !index )
		{
			return lift_context::failure( operation.modifier_span,
			    "unsupported wgmma instruction '" + name + "'" );
		}
		warpgroup_lowering lowering( context, std::move( name ) );
		check_result checked;
		switch ( operation.qualifiers.operation )
		{
		case warpgroup_operation::fence:
		case warpgroup_operation::commit_group:
			break;
		case warpgroup_operation::wait_group:
			checked = lowering.count( operation.scalars.front() );
			break;
		case warpgroup_operation::mma_async:
			checked = lower_mma( lowering, table.form( *index ), operation );
			break;
		}
		if ( !checked )
		{
			return std::unexpected( checked.error() );
		}
		return lowering.take();
	}
}
