// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90+
// with multicast objects, which the test GPU does not support).
#include "multimem.hh"

#include "families.hh"
#include "memory.hh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	std::string_view element_spelling( multimem_element value )
	{
		constexpr std::array<std::string_view, 25> names{ ".b8", ".b16", ".b32", ".b64",
		    ".b128", ".u8", ".u16", ".u32", ".u64", ".s8", ".s16", ".s32", ".s64", ".f16",
		    ".f16x2", ".bf16", ".bf16x2", ".f32", ".f64", ".e5m2", ".e5m2x2", ".e5m2x4",
		    ".e4m3", ".e4m3x2", ".e4m3x4" };
		return names[ static_cast<std::size_t>( value ) ];
	}

	std::string_view reduction_spelling( multimem_reduction value )
	{
		constexpr std::array<std::string_view, 11> names{ "", ".add", ".min", ".max",
		    ".inc", ".dec", ".and", ".or", ".xor", ".exch", ".cas" };
		return names[ static_cast<std::size_t>( value ) ];
	}

	std::string_view accumulator_spelling( multimem_accumulator value )
	{
		constexpr std::array<std::string_view, 3> names{ "", ".acc::f32", ".acc::f16" };
		return names[ static_cast<std::size_t>( value ) ];
	}

	std::string_view scope_spelling( multimem_scope value )
	{
		constexpr std::array<std::string_view, 5> names{
		    "", ".cta", ".cluster", ".gpu", ".sys" };
		return names[ static_cast<std::size_t>( value ) ];
	}

	bool is_fp8( multimem_element value ) noexcept
	{
		using enum multimem_element;
		return value == e5m2 || value == e5m2x2 || value == e5m2x4 || value == e4m3
		    || value == e4m3x2 || value == e4m3x4;
	}

	scalar_type element_register_type( multimem_element value ) noexcept
	{
		using enum multimem_element;
		switch ( value )
		{
		case b8:
		case e5m2:
		case e4m3:
			return { type_class::bit, 8 };
		case b16:
		case e5m2x2:
		case e4m3x2:
			return { type_class::bit, 16 };
		case b32:
		case e5m2x4:
		case e4m3x4:
			return { type_class::bit, 32 };
		case b64:
			return { type_class::bit, 64 };
		case b128:
			return { type_class::bit, 128 };
		case u8:
			return { type_class::unsigned_integer, 8 };
		case u16:
			return { type_class::unsigned_integer, 16 };
		case u32:
			return { type_class::unsigned_integer, 32 };
		case u64:
			return { type_class::unsigned_integer, 64 };
		case s8:
			return { type_class::signed_integer, 8 };
		case s16:
			return { type_class::signed_integer, 16 };
		case s32:
			return { type_class::signed_integer, 32 };
		case s64:
			return { type_class::signed_integer, 64 };
		case f16:
			return { type_class::floating_point, 16 };
		case f16x2:
			return { type_class::half_pair, 32 };
		case bf16:
			return { type_class::brain_float, 16 };
		case bf16x2:
			return { type_class::brain_float_pair, 32 };
		case f32:
			return { type_class::floating_point, 32 };
		case f64:
			return { type_class::floating_point, 64 };
		}
		return {};
	}

	void spelling_catalog::add( std::string name, spelling_requirement required )
	{
		names_.push_back( std::move( name ) );
		requirements_.push_back( required );
	}

	void spelling_catalog::finish()
	{
		rules_.reserve( names_.size() );
		for ( std::size_t index = 0; index < names_.size(); ++index )
		{
			const auto& required = requirements_[ index ];
			rules_.push_back( { names_[ index ], {}, {}, required.version,
			    required.architecture, required.targets, true } );
			index_.emplace( names_[ index ], index );
		}
	}

	std::span<const instruction_rule> spelling_catalog::rules() const noexcept
	{
		return rules_;
	}

	const instruction_rule* spelling_catalog::find( std::string_view name ) const
	{
		const auto found = index_.find( name );
		return found == index_.end() ? nullptr : &rules_[ found->second ];
	}

	read_result read_multimem_address(
	    lift_context& context, const address_operand& address, memory_space space )
	{
		if ( auto checked = context.check_operand(
		         address, operand_role::address, { type_class::unsigned_integer, 64 } );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		return read_memory_address( context, address, space );
	}

	namespace
	{
		using enum multimem_element;

		// PTX ISA 9.7.10.15 (multimem.ld_reduce/st/red), 9.7.10.13 (multimem.st.async),
		// 9.7.15.8 (multimem.red.async), 9.7.10.28.4.4 (multimem.cp.async.bulk) and
		// 9.7.10.28.4.5 (multimem.cp.reduce.async.bulk).
		std::string spelling( const multimem_qualifiers& value )
		{
			constexpr std::array<std::string_view, 7> operations{ ".ld_reduce", ".st",
			    ".red", ".st.async", ".red.async", ".cp.async.bulk",
			    ".cp.reduce.async.bulk" };
			constexpr std::array<std::string_view, 5> orders{
			    "", ".weak", ".relaxed", ".acquire", ".release" };
			std::string result = "multimem";
			result += operations[ static_cast<std::size_t>( value.operation ) ];
			result += orders[ static_cast<std::size_t>( value.semantics ) ];
			result += scope_spelling( value.scope );
			if ( value.operation == multimem_operation::bulk_copy
			    || value.operation == multimem_operation::bulk_reduce )
			{
				result += ".global.shared::cta.bulk_group";
				result += value.byte_mask ? ".cp_mask" : "";
			}
			else if ( value.global )
			{
				result += ".global";
			}
			result += reduction_spelling( value.reduction );
			result += value.no_flush ? ".noftz" : "";
			result += accumulator_spelling( value.accumulator );
			if ( value.vector != 0 )
			{
				result += ".v";
				result += static_cast<char>( '0' + value.vector );
			}
			if ( value.element )
			{
				result += element_spelling( *value.element );
			}
			return result;
		}

		struct ordering
		{
			multimem_semantics semantics{};
			multimem_scope scope{};
		};

		// ptxas forbids a scope with .weak and requires one with other explicit semantics.
		std::vector<ordering> orderings(
		    std::initializer_list<multimem_semantics> orders, bool weak )
		{
			std::vector<ordering> result{ {} };
			if ( weak )
			{
				result.push_back(
				    { multimem_semantics::weak, multimem_scope::none } );
			}
			for ( const auto order : orders )
			{
				for ( const auto scope :
				    { multimem_scope::cta, multimem_scope::cluster,
				        multimem_scope::gpu, multimem_scope::sys } )
				{
					result.push_back( { order, scope } );
				}
			}
			return result;
		}

		multimem_qualifiers qualifiers_of(
		    multimem_operation operation, ordering order, bool global )
		{
			multimem_qualifiers result{};
			result.operation = operation;
			result.semantics = order.semantics;
			result.scope = order.scope;
			result.global = global;
			return result;
		}

		struct float_vector
		{
			std::uint8_t vector{};
			std::vector<multimem_element> elements;
		};

		// The .vec/base-type table: the type and .vec together are 32, 64 or 128 bits.
		const std::array<float_vector, 4>& float_vectors()
		{
			static const std::array<float_vector, 4> table{
			    float_vector{ 0, { f16x2, bf16x2, f32, f64, e5m2x4, e4m3x4 } },
			    float_vector{ 2,
			        { f16, f16x2, bf16, bf16x2, f32, e5m2x2, e5m2x4, e4m3x2, e4m3x4 } },
			    float_vector{ 4,
			        { f16, f16x2, bf16, bf16x2, f32, e5m2, e5m2x2, e5m2x4, e4m3, e4m3x2,
			            e4m3x4 } },
			    float_vector{ 8, { f16, bf16, e5m2, e4m3, e5m2x2, e4m3x2 } } };
			return table;
		}

		constexpr std::array integer_reductions{ std::pair{ multimem_reduction::add, u32 },
		    std::pair{ multimem_reduction::add, u64 },
		    std::pair{ multimem_reduction::add, s32 },
		    std::pair{ multimem_reduction::bitwise_and, b32 },
		    std::pair{ multimem_reduction::bitwise_and, b64 },
		    std::pair{ multimem_reduction::bitwise_or, b32 },
		    std::pair{ multimem_reduction::bitwise_or, b64 },
		    std::pair{ multimem_reduction::bitwise_xor, b32 },
		    std::pair{ multimem_reduction::bitwise_xor, b64 },
		    std::pair{ multimem_reduction::minimum, u32 },
		    std::pair{ multimem_reduction::minimum, s32 },
		    std::pair{ multimem_reduction::minimum, u64 },
		    std::pair{ multimem_reduction::minimum, s64 },
		    std::pair{ multimem_reduction::maximum, u32 },
		    std::pair{ multimem_reduction::maximum, s32 },
		    std::pair{ multimem_reduction::maximum, u64 },
		    std::pair{ multimem_reduction::maximum, s64 } };

		// fp8 types and .acc::f16: "sm_100a, sm_101a (sm_110a), sm_120a, sm_121a" and, from
		// PTX 8.8, the sm_100f/sm_101f (sm_110f) families.
		constexpr std::string_view fp8_targets[]{
		    "sm_100f", "sm_101f", "sm_110f", "sm_120a", "sm_121a" };
		// multimem.cp.async.bulk .weak/.relaxed/.scope/.type: "sm_90a, sm_100f, sm_110f".
		constexpr std::string_view ordered_bulk_targets[]{ "sm_90a", "sm_100f", "sm_110f" };

		isa_version later( isa_version left, isa_version right )
		{
			return left < right ? right : left;
		}

		class multimem_table
		{
		public:
			multimem_table()
			{
				add_load_reduce();
				add_store();
				add_reduce();
				add_async();
				add_bulk();
				catalog_.finish();
			}

			[[nodiscard]] const spelling_catalog& catalog() const noexcept
			{
				return catalog_;
			}

		private:
			void insert(
			    const multimem_qualifiers& value, spelling_requirement required )
			{
				catalog_.add( spelling( value ), required );
			}

			// ld_reduce/st/red: PTX 8.1, sm_90; .acc::f32 PTX 8.2; fp8 types and
			// .acc::f16 PTX 8.6 on fp8_targets.
			static spelling_requirement base_requirement(
			    multimem_element element, multimem_accumulator accumulator )
			{
				if ( is_fp8( element ) || accumulator == multimem_accumulator::f16 )
				{
					return { { 8, 6 }, 90, fp8_targets };
				}
				return { accumulator == multimem_accumulator::f32
				        ? isa_version{ 8, 2 }
				        : isa_version{ 8, 1 },
				    90 };
			}

			void add_load_reduce()
			{
				for ( const auto order :
				    orderings( { multimem_semantics::relaxed,
				                   multimem_semantics::acquire },
				        true ) )
				{
					for ( const bool global : { false, true } )
					{
						auto value = qualifiers_of(
						    multimem_operation::load_reduce, order,
						    global );
						for ( const auto& [ reduction, element ] :
						    integer_reductions )
						{
							value.reduction = reduction;
							value.element = element;
							insert( value,
							    base_requirement( element, {} ) );
						}
						add_float_reductions( value );
					}
				}
			}

			// Only .add can widen accumulation: half to f32 or fp8 to f16.
			void add_float_reductions( multimem_qualifiers value )
			{
				for ( const auto reduction : { multimem_reduction::minimum,
				          multimem_reduction::maximum, multimem_reduction::add } )
				{
					for ( const auto accumulator :
					    { multimem_accumulator::none, multimem_accumulator::f32,
					        multimem_accumulator::f16 } )
					{
						for ( const auto& entry : float_vectors() )
						{
							for ( const auto element : entry.elements )
							{
								const bool half = element == f16
								    || element == f16x2
								    || element == bf16
								    || element == bf16x2;
								if ( reduction
								        != multimem_reduction::add
								    && !half && !is_fp8( element ) )
								{
									continue;
								}
								if ( accumulator
								        != multimem_accumulator::
								            none
								    && ( reduction
								            != multimem_reduction::
								                add
								        || ( accumulator
								                    == multimem_accumulator::
								                        f32
								                ? !half
								                : !is_fp8(
								                      element ) ) ) )
								{
									continue;
								}
								value.reduction = reduction;
								value.accumulator = accumulator;
								value.vector = entry.vector;
								value.element = element;
								insert( value,
								    base_requirement(
								        element, accumulator ) );
							}
						}
					}
				}
			}

			void add_store()
			{
				for ( const auto order :
				    orderings( { multimem_semantics::relaxed,
				                   multimem_semantics::release },
				        true ) )
				{
					for ( const bool global : { false, true } )
					{
						auto value = qualifiers_of(
						    multimem_operation::store, order, global );
						for ( const auto element :
						    { b32, b64, u32, u64, s32, s64 } )
						{
							value.element = element;
							insert( value,
							    base_requirement( element, {} ) );
						}
						for ( const auto& entry : float_vectors() )
						{
							for ( const auto element : entry.elements )
							{
								value.vector = entry.vector;
								value.element = element;
								insert( value,
								    base_requirement(
								        element, {} ) );
							}
						}
					}
				}
			}

			void add_reduce()
			{
				for ( const auto order :
				    orderings( { multimem_semantics::relaxed,
				                   multimem_semantics::release },
				        false ) )
				{
					for ( const bool global : { false, true } )
					{
						auto value = qualifiers_of(
						    multimem_operation::reduce, order, global );
						for ( const auto& [ reduction, element ] :
						    integer_reductions )
						{
							value.reduction = reduction;
							value.element = element;
							insert( value,
							    base_requirement( element, {} ) );
						}
						value.reduction = multimem_reduction::add;
						for ( const auto& entry : float_vectors() )
						{
							for ( const auto element : entry.elements )
							{
								if ( is_fp8( element ) )
								{
									continue;
								}
								value.vector = entry.vector;
								value.element = element;
								insert( value,
								    base_requirement(
								        element, {} ) );
							}
						}
					}
				}
			}

			// multimem.st.async/red.async: PTX 9.3, sm_100, mandatory .release.gpu/.sys.
			void add_async()
			{
				constexpr spelling_requirement required{ { 9, 3 }, 100 };
				for ( const auto scope :
				    { multimem_scope::gpu, multimem_scope::sys } )
				{
					for ( const bool global : { false, true } )
					{
						auto value = qualifiers_of(
						    multimem_operation::store_async,
						    { multimem_semantics::release, scope },
						    global );
						for ( const auto element :
						    { b8, b16, b32, b64, u8, u16, u32, u64, s8, s16,
						        s32, s64, f32, f64 } )
						{
							value.element = element;
							insert( value, required );
						}
						value.operation = multimem_operation::reduce_async;
						value.reduction = multimem_reduction::add;
						for ( const auto element : { u32, s32, u64 } )
						{
							value.element = element;
							insert( value, required );
						}
					}
				}
			}

			// Ordered copies have narrower target support than ordered reductions.
			void add_bulk()
			{
				for ( const auto order :
				    orderings( { multimem_semantics::relaxed }, true ) )
				{
					for ( const bool masked : { false, true } )
					{
						auto value = qualifiers_of(
						    multimem_operation::bulk_copy, order, true );
						value.byte_mask = masked;
						spelling_requirement required{
						    { 9, 1 }, masked ? 100u : 90u };
						if ( order.semantics != multimem_semantics::none )
						{
							required.version = { 9, 3 };
							required.targets = ordered_bulk_targets;
						}
						if ( order.semantics
						    == multimem_semantics::relaxed )
						{
							value.element = b128;
						}
						insert( value, required );
					}
				}
				struct reduce_entry
				{
					multimem_reduction reduction{};
					bool no_flush{};
					multimem_element element{};
				};
				using enum multimem_reduction;
				constexpr std::array entries{ reduce_entry{ add, false, u32 },
				    reduce_entry{ add, false, s32 },
				    reduce_entry{ add, false, u64 },
				    reduce_entry{ add, false, f32 },
				    reduce_entry{ add, false, f64 }, reduce_entry{ add, true, f16 },
				    reduce_entry{ add, true, bf16 }, reduce_entry{ add, true, f32 },
				    reduce_entry{ minimum, false, u32 },
				    reduce_entry{ minimum, false, s32 },
				    reduce_entry{ minimum, false, u64 },
				    reduce_entry{ minimum, false, s64 },
				    reduce_entry{ minimum, false, f16 },
				    reduce_entry{ minimum, false, bf16 },
				    reduce_entry{ maximum, false, u32 },
				    reduce_entry{ maximum, false, s32 },
				    reduce_entry{ maximum, false, u64 },
				    reduce_entry{ maximum, false, s64 },
				    reduce_entry{ maximum, false, f16 },
				    reduce_entry{ maximum, false, bf16 },
				    reduce_entry{ increment, false, u32 },
				    reduce_entry{ decrement, false, u32 },
				    reduce_entry{ bitwise_and, false, b32 },
				    reduce_entry{ bitwise_and, false, b64 },
				    reduce_entry{ bitwise_or, false, b32 },
				    reduce_entry{ bitwise_or, false, b64 },
				    reduce_entry{ bitwise_xor, false, b32 },
				    reduce_entry{ bitwise_xor, false, b64 } };
				for ( const auto order :
				    orderings( { multimem_semantics::relaxed }, false ) )
				{
					for ( const auto& entry : entries )
					{
						auto value = qualifiers_of(
						    multimem_operation::bulk_reduce, order, true );
						value.reduction = entry.reduction;
						value.no_flush = entry.no_flush;
						value.element = entry.element;
						spelling_requirement required{
						    order.semantics == multimem_semantics::none
						        ? isa_version{ 9, 1 }
						        : isa_version{ 9, 3 },
						    90 };
						if ( entry.no_flush && entry.element == f32 )
						{
							required.version
							    = later( required.version, { 9, 4 } );
						}
						insert( value, required );
					}
				}
			}

			spelling_catalog catalog_;
		};

		const spelling_catalog& multimem_catalog()
		{
			static const multimem_table table;
			return table.catalog();
		}

		constexpr instruction_rule unknown_rule{
		    "multimem", {}, {}, { 1, 0 }, 10, {}, true };

		check_result check_value( lift_context& context, const operand& value,
		    multimem_operation operation, multimem_element element )
		{
			const bool store = operation == multimem_operation::store_async
			    || operation == multimem_operation::reduce_async;
			return context.check_operand( value,
			    store ? operand_role::relaxed_source : operand_role::exact,
			    element_register_type( element ) );
		}

		// A literal size must be a multiple of 16 bytes; other sizes are undefined.
		check_result check_size( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			if ( literal != nullptr && literal->kind == literal_kind::integer
			    && literal->value % 16 != 0 )
			{
				return lift_context::failure(
				    value.span, "bulk copy size must be a multiple of 16" );
			}
			return {};
		}

		lower_result lower_bulk(
		    lift_context& context, const multimem_instruction& operation, std::string name )
		{
			constexpr scalar_type u32{ type_class::unsigned_integer, 32 };
			if ( auto checked
			    = context.check_operand( operation.size, operand_role::exact, u32 );
			    !checked )
			{
				return std::unexpected( checked.error() );
			}
			if ( auto checked = check_size( operation.size ); !checked )
			{
				return std::unexpected( checked.error() );
			}
			const auto destination = read_multimem_address(
			    context, operation.address, memory_space::global );
			if ( !destination )
			{
				return std::unexpected( destination.error() );
			}
			const auto source = read_memory_address(
			    context, operation.source, memory_space::shared );
			if ( !source )
			{
				return std::unexpected( source.error() );
			}
			ir::multimem_bulk result{ std::move( name ), *destination, *source,
			    context.read_operand( operation.size, 32 ), std::nullopt };
			if ( operation.byte_mask )
			{
				constexpr scalar_type b16{ type_class::bit, 16 };
				if ( auto checked = context.check_operand(
				         *operation.byte_mask, operand_role::exact, b16 );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				result.byte_mask = context.read_operand( *operation.byte_mask, 16 );
			}
			return result;
		}
	}

	std::span<const instruction_rule> multimem_rules()
	{
		return multimem_catalog().rules();
	}

	instruction_view describe( const multimem_instruction& value )
	{
		const auto* rule = multimem_catalog().find( spelling( value.qualifiers ) );
		return { rule != nullptr ? rule : &unknown_rule, {}, 0, {} };
	}

	lower_result lower( lift_context& context, const multimem_instruction& operation )
	{
		const auto& qualifiers = operation.qualifiers;
		auto name = spelling( qualifiers );
		if ( multimem_catalog().find( name ) == nullptr )
		{
			return lift_context::failure( operation.modifier_span,
			    "unsupported multimem instruction '" + name + "'" );
		}
		if ( qualifiers.operation == multimem_operation::bulk_copy
		    || qualifiers.operation == multimem_operation::bulk_reduce )
		{
			return lower_bulk( context, operation, std::move( name ) );
		}
		const auto element = *qualifiers.element;
		const auto address = read_multimem_address( context, operation.address,
		    qualifiers.global ? memory_space::global : memory_space::generic );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		ir::multimem_access result{};
		result.opcode = std::move( name );
		result.operation = static_cast<ir::multimem_operation>( qualifiers.operation );
		result.semantics = static_cast<ir::multimem_semantics>( qualifiers.semantics );
		result.scope = static_cast<ir::multimem_scope>( qualifiers.scope );
		result.global = qualifiers.global;
		result.reduction = static_cast<ir::multimem_reduction>( qualifiers.reduction );
		result.element = static_cast<ir::multimem_element>( element );
		result.vector = qualifiers.vector != 0;
		result.address = *address;
		const auto expected = element_register_type( element );
		const bool load = qualifiers.operation == multimem_operation::load_reduce;
		if ( qualifiers.vector != 0 )
		{
			for ( const auto& item : operation.values.items() )
			{
				const register_operand reg{ *item.id, item.span };
				if ( auto checked
				    = context.check_register( reg, operand_role::exact, expected );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				if ( load )
				{
					result.results.push_back( { reg.id.index } );
				}
				else
				{
					result.values.push_back( context.read_register( reg.id ) );
				}
			}
			return result;
		}
		if ( load )
		{
			if ( auto checked = context.check_register(
			         operation.result, operand_role::exact, expected );
			    !checked )
			{
				return std::unexpected( checked.error() );
			}
			result.results.push_back( { operation.result.id.index } );
			return result;
		}
		if ( auto checked
		    = check_value( context, operation.value, qualifiers.operation, element );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		// 8-bit st.async values are passed in 16-bit registers, which ptxas accepts.
		auto type = expected;
		type.bits = std::max<std::uint8_t>( type.bits, 16 );
		auto value = context.read_operand( operation.value, type );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		result.values.push_back( *value );
		return result;
	}
}
