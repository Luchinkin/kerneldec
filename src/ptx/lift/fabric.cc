// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100+,
// sm_107f for the tensor forms, and CUDA Fabric Transport logical endpoints).
#include "families.hh"
#include "memory.hh"
#include "multimem.hh"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum multimem_element;
		using enum multimem_reduction;

		// PTX ISA 9.7.11.5: try_get and try_pullred count bytes; the others count 16B units.
		std::string spelling( const fabric_qualifiers& value )
		{
			std::string result = "fabric";
			switch ( value.operation )
			{
			case fabric_operation::submit:
			{
				constexpr std::array<std::string_view, 3> names{ ".submit",
				    ".submit.op_restrict::fetching", ".submit.commit_group" };
				return result
				    += names[ static_cast<std::size_t>( value.submission ) ];
			}
			case fabric_operation::wait:
				return result += value.wait_reads ? ".wait.sync_restrict::reads"
				                                  : ".wait.sync_restrict::read";
			default:
				break;
			}
			constexpr std::array<std::string_view, 5> operations{
			    ".try_get", ".try_put", ".try_red", ".try_pullred", ".try_atom" };
			result += operations[ static_cast<std::size_t>( value.operation ) ];
			result += ".async";
			result += value.tensor ? ".tensor" : "";
			result += value.multimem ? ".multimem" : "";
			if ( value.dimensions != 0 )
			{
				result += '.';
				result += static_cast<char>( '0' + value.dimensions );
				result += 'd';
			}
			result += ".shared::cta";
			result += value.tile ? ".tile" : "";
			result += value.complete_bytes ? ".mbarrier::complete_tx::bytes"
			                               : ".mbarrier::complete_tx::16B";
			result += ".mbarrier::report::fabric";
			result += value.counted ? ".counted::bytes" : "";
			result += value.hinted ? ".L2::cache_hint" : "";
			result += value.byte_mask ? ".cp_mask" : "";
			result += value.address_override ? ".override::global_address" : "";
			constexpr std::array<std::string_view, 3> attributes{
			    "", ".override::global_dim", ".override::global_dim_stride" };
			result += attributes[ static_cast<std::size_t>( value.attribute ) ];
			result += ".relaxed.sys";
			result += reduction_spelling( value.reduction );
			result += accumulator_spelling( value.accumulator );
			if ( value.element )
			{
				result += element_spelling( *value.element );
			}
			result += value.sync ? ".sync" : "";
			return result;
		}

		// try_pullred .add.acc::f16/.add.acc::f32 and .min/.max on .e4m3/.e5m2:
		// "sm_120a, sm_121a, sm_100f, sm_110f".
		constexpr std::string_view pull_reduce_targets[]{
		    "sm_100f", "sm_110f", "sm_120a", "sm_121a" };
		constexpr std::string_view tensor_targets[]{ "sm_107f" };

		fabric_qualifiers qualifiers_of( fabric_operation operation )
		{
			fabric_qualifiers result{};
			result.operation = operation;
			return result;
		}

		struct typed_reduction
		{
			multimem_reduction reduction{};
			std::vector<multimem_element> elements;
			multimem_accumulator accumulator{};
		};

		class fabric_table
		{
		public:
			fabric_table()
			{
				add_control();
				add_transfers();
				add_tensors();
				catalog_.finish();
			}

			[[nodiscard]] const spelling_catalog& catalog() const noexcept
			{
				return catalog_;
			}

		private:
			void insert( const fabric_qualifiers& value, spelling_requirement required )
			{
				catalog_.add( spelling( value ), required );
			}

			// fabric.submit{.op_restrict::fetching} and fabric.wait.sync_restrict::reads:
			// PTX 9.3; fabric.submit.commit_group and fabric.wait.sync_restrict::read N:
			// PTX 9.5; sm_100.
			void add_control()
			{
				auto value = qualifiers_of( fabric_operation::submit );
				insert( value, { { 9, 3 }, 100 } );
				value.submission = fabric_submission::fetching;
				insert( value, { { 9, 3 }, 100 } );
				value.submission = fabric_submission::commit_group;
				insert( value, { { 9, 5 }, 100 } );
				value = qualifiers_of( fabric_operation::wait );
				insert( value, { { 9, 5 }, 100 } );
				value.wait_reads = true;
				insert( value, { { 9, 3 }, 100 } );
			}

			// try_get/try_put/try_red/try_pullred: PTX 9.3, try_atom PTX 9.4, sm_100;
			// .L2::cache_hint PTX 9.4.
			void add_transfers()
			{
				for ( const bool hinted : { false, true } )
				{
					const spelling_requirement required{
					    hinted ? isa_version{ 9, 4 } : isa_version{ 9, 3 },
					    100 };
					auto value = qualifiers_of( fabric_operation::get );
					value.complete_bytes = true;
					value.hinted = hinted;
					value.element = b128;
					insert( value, required );
					for ( const bool multimem : { false, true } )
					{
						value = qualifiers_of( fabric_operation::put );
						value.multimem = multimem;
						value.hinted = hinted;
						value.element = b128;
						insert( value, required );
						value.byte_mask = true;
						insert( value, required );
						value.byte_mask = false;
						value.counted = true;
						insert( value, required );
						for ( const bool counted : { false, true } )
						{
							value = qualifiers_of(
							    fabric_operation::reduce );
							value.multimem = multimem;
							value.counted = counted;
							value.hinted = hinted;
							add_reductions(
							    value, required, reduce_table() );
						}
					}
					value = qualifiers_of( fabric_operation::atom );
					value.hinted = hinted;
					add_reductions( value, { { 9, 4 }, 100 }, atom_table() );
				}
				auto value = qualifiers_of( fabric_operation::pull_reduce );
				value.multimem = true;
				value.complete_bytes = true;
				value.sync = true;
				for ( const auto& entry : pull_reduce_table() )
				{
					value.reduction = entry.reduction;
					value.accumulator = entry.accumulator;
					for ( const auto element : entry.elements )
					{
						value.element = element;
						const bool specific = entry.accumulator
						        != multimem_accumulator::none
						    || element == e4m3 || element == e5m2;
						insert( value,
						    { { 9, 3 }, 100,
						        specific
						            ? std::span<const std::string_view>(
						                  pull_reduce_targets )
						            : std::span<
						                  const std::string_view>() } );
					}
				}
			}

			void add_reductions( fabric_qualifiers value, spelling_requirement required,
			    const std::vector<typed_reduction>& table )
			{
				for ( const auto& entry : table )
				{
					value.reduction = entry.reduction;
					for ( const auto element : entry.elements )
					{
						value.element = element;
						insert( value, required );
					}
				}
			}

			static const std::vector<typed_reduction>& reduce_table()
			{
				static const std::vector<typed_reduction> table{
				    { bitwise_and, { b32, b64 } }, { bitwise_xor, { b32, b64 } },
				    { bitwise_or, { b32, b64 } },
				    { minimum, { u32, s32, u64, s64, f16, bf16 } },
				    { maximum, { u32, s32, u64, s64, f16, bf16 } },
				    { add, { u32, u64, f16, bf16, f32, f64 } } };
				return table;
			}

			static const std::vector<typed_reduction>& atom_table()
			{
				static const std::vector<typed_reduction> table{
				    { bitwise_and, { b32, b64 } }, { bitwise_xor, { b32, b64 } },
				    { bitwise_or, { b32, b64 } }, { exchange, { b32, b64, b128 } },
				    { compare_exchange, { b32, b64, b128 } },
				    { minimum, { u32, u64, f16x2, bf16x2 } },
				    { maximum, { u32, u64, f16x2, bf16x2 } },
				    { add, { u32, u64, f16x2, bf16x2, f32, f64 } } };
				return table;
			}

			static const std::vector<typed_reduction>& pull_reduce_table()
			{
				static const std::vector<typed_reduction> table{
				    { bitwise_and, { b32, b64 } }, { bitwise_xor, { b32, b64 } },
				    { bitwise_or, { b32, b64 } },
				    { minimum, { u32, s32, u64, s64, bf16, f16, e4m3, e5m2 } },
				    { maximum, { u32, s32, u64, s64, bf16, f16, e4m3, e5m2 } },
				    { add, { u32, u64, f16, bf16, f32 } },
				    { add, { e4m3, e5m2 }, multimem_accumulator::f16 },
				    { add, { f16, bf16 }, multimem_accumulator::f32 } };
				return table;
			}

			// Tensor transfers require .override::global_address. Only 1D uses
			// .override::global_dim instead of .override::global_dim_stride.
			void add_tensors()
			{
				constexpr spelling_requirement required{
				    { 9, 4 }, 107, tensor_targets };
				for ( std::uint8_t dimensions = 1; dimensions <= 5; ++dimensions )
				{
					const auto override_attribute = dimensions == 1
					    ? fabric_attribute::dimension
					    : fabric_attribute::dimension_stride;
					for ( const bool tile : { false, true } )
					{
						for ( const bool hinted : { false, true } )
						{
							for ( const auto attribute :
							    { fabric_attribute::none,
							        override_attribute } )
							{
								auto value = qualifiers_of(
								    fabric_operation::get );
								value.tensor = true;
								value.dimensions = dimensions;
								value.tile = tile;
								value.complete_bytes = true;
								value.hinted = hinted;
								value.address_override = true;
								value.attribute = attribute;
								value.element = b128;
								insert( value, required );
								value.complete_bytes = false;
								for ( const bool multimem :
								    { false, true } )
								{
									for ( const bool counted :
									    { false, true } )
									{
										value.operation
										    = fabric_operation::
										        put;
										value.multimem
										    = multimem;
										value.counted
										    = counted;
										value.element
										    = b128;
										value.reduction
										    = none;
										insert( value,
										    required );
										value.operation
										    = fabric_operation::
										        reduce;
										value.element
										    .reset();
										for (
										    const auto
										        reduction :
										    { bitwise_and,
										        bitwise_xor,
										        bitwise_or,
										        add,
										        minimum,
										        maximum } )
										{
											value
											    .reduction
											    = reduction;
											insert(
											    value,
											    required );
										}
									}
								}
							}
						}
					}
				}
			}

			spelling_catalog catalog_;
		};

		const spelling_catalog& fabric_catalog()
		{
			static const fabric_table table;
			return table.catalog();
		}

		constexpr instruction_rule unknown_rule{ "fabric", {}, {}, { 1, 0 }, 10, {}, true };

		constexpr scalar_type unsigned32{ type_class::unsigned_integer, 32 };
		constexpr scalar_type unsigned64{ type_class::unsigned_integer, 64 };
		constexpr scalar_type signed32{ type_class::signed_integer, 32 };
		constexpr scalar_type bits16{ type_class::bit, 16 };
		constexpr scalar_type bits32{ type_class::bit, 32 };

		std::optional<std::uint64_t> integer_literal( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			if ( literal == nullptr || literal->kind != literal_kind::integer )
			{
				return std::nullopt;
			}
			return literal->value;
		}

		class fabric_lowering
		{
		public:
			explicit fabric_lowering( lift_context& context ) noexcept
			    : context_( context )
			{
			}

			check_result reg( const register_operand& value, scalar_type type,
			    ir::expression_id& result )
			{
				if ( auto checked
				    = context_.check_register( value, operand_role::exact, type );
				    !checked )
				{
					return checked;
				}
				result = context_.read_register( value.id );
				return {};
			}

			check_result registers( const vector_operand& value, scalar_type type,
			    std::vector<ir::expression_id>& result, bool narrow = false )
			{
				for ( const auto& item : value.items() )
				{
					const register_operand element{ *item.id, item.span };
					auto expected = type;
					if ( narrow
					    && context_.register_type( element.id ).bits == 8 )
					{
						expected.bits = 8;
					}
					if ( auto checked
					    = reg( element, expected, result.emplace_back() );
					    !checked )
					{
						return checked;
					}
				}
				return {};
			}

			check_result scalar(
			    const operand& value, scalar_type type, ir::expression_id& result )
			{
				if ( auto checked
				    = context_.check_operand( value, operand_role::exact, type );
				    !checked )
				{
					return checked;
				}
				result = context_.read_operand( value, type.bits );
				return {};
			}

			check_result shared(
			    const address_operand& value, ir::expression_id& result )
			{
				const auto address
				    = read_memory_address( context_, value, memory_space::shared );
				if ( !address )
				{
					return std::unexpected( address.error() );
				}
				result = *address;
				return {};
			}

			// A literal size must be a multiple of 16 bytes; other sizes are undefined.
			check_result size( const operand& value, ir::expression_id& result )
			{
				if ( const auto literal = integer_literal( value );
				    literal && *literal % 16 != 0 )
				{
					return lift_context::failure( value.span,
					    "fabric copy size must be a multiple of 16" );
				}
				return scalar( value, unsigned32, result );
			}

			check_result handle( const fabric_handle& value, ir::fabric_handle& result )
			{
				if ( auto checked
				    = reg( value.endpoint, unsigned32, result.endpoint );
				    !checked )
				{
					return checked;
				}
				if ( auto checked = reg( value.offset, unsigned64, result.offset );
				    !checked )
				{
					return checked;
				}
				if ( !value.counter )
				{
					return {};
				}
				return reg( *value.counter, unsigned64, result.counter.emplace() );
			}

			// Size overrides are `.b8` or `.b16` registers, lower strides `.b32`, the upper
			// stride `.b16`, coordinates `.s32`.
			check_result tensor(
			    const fabric_tensor& value, ir::fabric_transfer& result )
			{
				auto& tensor = result.tensor.emplace();
				if ( auto checked = reg( value.map, unsigned64, tensor.map );
				    !checked )
				{
					return checked;
				}
				if ( auto checked = handle( value.handle, result.handle );
				    !checked )
				{
					return checked;
				}
				if ( auto checked
				    = registers( value.sizes, bits16, tensor.sizes, true );
				    !checked )
				{
					return checked;
				}
				if ( auto checked = registers(
				         value.lower_strides, bits32, tensor.lower_strides );
				    !checked )
				{
					return checked;
				}
				if ( value.upper_stride )
				{
					if ( auto checked = reg( *value.upper_stride, bits16,
					         tensor.upper_stride.emplace() );
					    !checked )
					{
						return checked;
					}
				}
				return registers( value.coordinates, signed32, tensor.coordinates );
			}

		private:
			lift_context& context_;
		};

		lower_result lower_transfer(
		    lift_context& context, const fabric_instruction& operation, std::string name )
		{
			const auto& qualifiers = operation.qualifiers;
			ir::fabric_transfer result{};
			result.opcode = std::move( name );
			result.qualifiers
			    = { static_cast<ir::fabric_operation>( qualifiers.operation ),
			        qualifiers.multimem, qualifiers.counted, qualifiers.tile,
			        static_cast<ir::multimem_reduction>( qualifiers.reduction ),
			        static_cast<ir::multimem_element>(
			            qualifiers.element.value_or( b128 ) ),
			        qualifiers.accumulator == multimem_accumulator::f32 };
			fabric_lowering lowering( context );
			auto checked = qualifiers.tensor
			    ? lowering.tensor( operation.tensor, result )
			    : lowering.handle( operation.handle, result.handle );
			if ( checked )
			{
				checked = lowering.shared( operation.shared, result.shared );
			}
			if ( checked && qualifiers.operation == fabric_operation::atom )
			{
				checked = lowering.shared(
				    operation.atom_source, result.atom_source.emplace() );
			}
			const bool sized = qualifiers.operation != fabric_operation::atom
			    && !( qualifiers.tensor
			        && qualifiers.operation == fabric_operation::get );
			if ( checked && sized )
			{
				checked = lowering.size( operation.size, result.size.emplace() );
			}
			if ( checked )
			{
				checked = lowering.shared( operation.barrier, result.barrier );
			}
			if ( checked && operation.byte_mask )
			{
				checked = lowering.scalar(
				    *operation.byte_mask, bits16, result.byte_mask.emplace() );
			}
			if ( checked && operation.policy )
			{
				checked = lowering.scalar(
				    *operation.policy, unsigned64, result.policy.emplace() );
			}
			if ( !checked )
			{
				return std::unexpected( checked.error() );
			}
			if ( qualifiers.operation == fabric_operation::pull_reduce )
			{
				if ( integer_literal( operation.count ) != 0xffffffffu )
				{
					return lift_context::failure( operation.count.span,
					    "fabric.try_pullred requires the member mask "
					    "0xFFFFFFFF" );
				}
				result.member_mask = 0xffffffffu;
			}
			return result;
		}
	}

	std::span<const instruction_rule> fabric_rules()
	{
		return fabric_catalog().rules();
	}

	instruction_view describe( const fabric_instruction& value )
	{
		const auto* rule = fabric_catalog().find( spelling( value.qualifiers ) );
		return { rule != nullptr ? rule : &unknown_rule, {}, 0, {} };
	}

	lower_result lower( lift_context& context, const fabric_instruction& operation )
	{
		const auto& qualifiers = operation.qualifiers;
		auto name = spelling( qualifiers );
		if ( fabric_catalog().find( name ) == nullptr )
		{
			return lift_context::failure( operation.modifier_span,
			    "unsupported fabric instruction '" + name + "'" );
		}
		switch ( qualifiers.operation )
		{
		case fabric_operation::submit:
			return ir::fabric_submit{
			    static_cast<ir::fabric_submission>( qualifiers.submission ) };
		case fabric_operation::wait:
		{
			if ( qualifiers.wait_reads )
			{
				return ir::fabric_wait{ true, 0 };
			}
			// cuda::ptx spells the count as a template argument of type int.
			const auto pending = integer_literal( operation.count );
			if ( !pending || *pending > 0x7fffffffu )
			{
				return lift_context::failure( operation.count.span,
				    "fabric.wait requires an integer constant below 2^31" );
			}
			return ir::fabric_wait{ false, static_cast<std::uint32_t>( *pending ) };
		}
		default:
			return lower_transfer( context, operation, std::move( name ) );
		}
	}
}
