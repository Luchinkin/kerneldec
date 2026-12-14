// Recreated from the PTX ISA 9.5 documentation; applypriority.async.bulk{.tensor} is not
// executed on hardware (requires sm_107f).
#include "families.hh"
#include "memory.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto word = shift_amount;

		constexpr operand_role address_roles[]{ address };
		constexpr operand_role address_word_roles[]{ address, word };

		// PTX ISA 9.7.10.18-19: sm_107f or later in its family.
		constexpr std::string_view family_targets[]{ "sm_107f" };

		// PTX ISA 9.7.10.20: discard needs PTX 7.4 and sm_80. 9.7.10.18:
		// applypriority.async.bulk PTX 9.4 on sm_107f.
		constexpr std::array<instruction_rule, 4> fixed_rules{ {
		    { "discard.global.L2", {}, address_roles, { 7, 4 }, 80 },
		    { "discard.L2", {}, address_roles, { 7, 4 }, 80 },
		    { "applypriority.async.bulk.global.bulk_group.L2::evict_normal", {},
		        address_word_roles, { 9, 4 }, 100, family_targets, true },
		    { "applypriority.async.bulk.bulk_group.L2::evict_normal", {},
		        address_word_roles, { 9, 4 }, 100, family_targets, true },
		} };
		constexpr std::size_t bulk_first = 2;

		constexpr instruction_rule unknown_tensor_rule{
		    "applypriority.async.bulk.tensor", {}, {} };

		std::string_view mode_spelling( tensor_mode mode )
		{
			constexpr std::string_view names[]{ "", ".tile", ".tile::gather4",
			    ".tile::scatter4", ".im2col", ".im2col::w", ".im2col::w::128",
			    ".im2col_no_offs", ".im2col_no_offs::w" };
			return names[ static_cast<std::size_t>( mode ) ];
		}

		std::string tensor_spelling( const tensor_apply_priority& value )
		{
			std::string result = "applypriority.async.bulk.tensor.";
			result += static_cast<char>( '0' + value.dimensions );
			result += 'd';
			result += value.space == memory_space::global ? ".global" : "";
			result += ".bulk_group";
			result += mode_spelling( value.mode );
			result += ".L2::evict_normal";
			result += value.override_address ? ".override::global_address" : "";
			result += value.attribute == tensor_attribute_override::global_dim
			    ? ".override::global_dim"
			    : value.attribute == tensor_attribute_override::global_dim_stride
			    ? ".override::global_dim_stride"
			    : "";
			return result;
		}

		// PTX ISA 9.7.10.19 and 9.7.10.28.5.2.2: only tile mode allows an
		// attribute override, which must follow .override::global_address.
		class rule_table
		{
		public:
			rule_table()
			{
				rules_.assign( fixed_rules.begin(), fixed_rules.end() );
				constexpr tensor_mode modes[]{ tensor_mode::implicit_tile,
				    tensor_mode::tile, tensor_mode::gather4, tensor_mode::im2col,
				    tensor_mode::im2col_w, tensor_mode::im2col_w_128 };
				for ( std::uint8_t dimensions = 1; dimensions <= 5; ++dimensions )
				{
					for ( const auto space :
					    { memory_space::generic, memory_space::global } )
					{
						for ( const auto mode : modes )
						{
							const bool gather
							    = mode == tensor_mode::gather4;
							const bool tile
							    = mode == tensor_mode::implicit_tile
							    || mode == tensor_mode::tile;
							if ( gather ? dimensions != 2
							            : !tile && dimensions < 3 )
							{
								continue;
							}
							tensor_apply_priority value{};
							value.dimensions = dimensions;
							value.space = space;
							value.mode = mode;
							add( value );
							value.override_address = true;
							add( value );
							if ( tile )
							{
								value.attribute = dimensions == 1
								    ? tensor_attribute_override::
								          global_dim
								    : tensor_attribute_override::
								          global_dim_stride;
								add( value );
							}
						}
					}
				}
			}

			[[nodiscard]] std::span<const instruction_rule> rules() const noexcept
			{
				return rules_;
			}

			[[nodiscard]] const instruction_rule* find( const std::string& name ) const
			{
				const auto found = index_.find( name );
				return found == index_.end() ? nullptr : &rules_[ found->second ];
			}

		private:
			void add( const tensor_apply_priority& value )
			{
				const auto& name = names_.emplace_back( tensor_spelling( value ) );
				index_.emplace( name, rules_.size() );
				rules_.push_back( { name, {}, address_roles, { 9, 4 }, 100,
				    family_targets, true } );
			}

			// Stable storage for the rule mnemonics.
			std::deque<std::string> names_;
			std::vector<instruction_rule> rules_;
			std::unordered_map<std::string_view, std::size_t> index_;
		};

		const rule_table& table()
		{
			static const rule_table value;
			return value;
		}

		const immediate* integer_literal( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			return literal != nullptr && literal->kind == literal_kind::integer
			    ? literal
			    : nullptr;
		}

		ir::address_space lowered_space( memory_space space )
		{
			return space == memory_space::global ? ir::address_space::global
			                                     : ir::address_space::generic;
		}
	}

	std::span<const instruction_rule> l2_hint_rules()
	{
		return table().rules();
	}

	instruction_view describe( const discard_cache& value )
	{
		return { &fixed_rules[ value.space == memory_space::global ? 0 : 1 ], {}, 0,
		    { &value.address } };
	}

	// PTX ISA 9.7.10.20: the only supported size is 128. The discarded line holds unstable
	// indeterminate values until it is overwritten.
	lower_result lower( lift_context& context, const discard_cache& operation )
	{
		const auto* size = integer_literal( operation.size );
		if ( size == nullptr || size->value != 128 )
		{
			return lift_context::failure(
			    operation.size.span, "discard size must be the integer 128" );
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		return ir::discard_cache{ lowered_space( operation.space ), *address };
	}

	instruction_view describe( const bulk_apply_priority& value )
	{
		return {
		    &fixed_rules[ bulk_first + ( value.space == memory_space::global ? 0 : 1 ) ],
		    {}, 0, { &value.address, &value.size } };
	}

	// PTX ISA 9.7.10.18: a 32-bit size that is a multiple of 16.
	lower_result lower( lift_context& context, const bulk_apply_priority& operation )
	{
		if ( const auto* size = integer_literal( operation.size );
		    size != nullptr && size->value % 16 != 0 )
		{
			return lift_context::failure( operation.size.span,
			    "applypriority.async.bulk size must be a multiple of 16" );
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		return ir::bulk_apply_priority{ lowered_space( operation.space ), *address,
		    context.read_operand( operation.size, 32u ) };
	}

	instruction_view describe( const tensor_apply_priority& value )
	{
		const auto* rule = table().find( tensor_spelling( value ) );
		if ( rule == nullptr )
		{
			return { &unknown_tensor_rule, {}, 0, {} };
		}
		return { rule, {}, 0, { &value.tensor.map } };
	}

	lower_result lower( lift_context& context, const tensor_apply_priority& operation )
	{
		const auto name = tensor_spelling( operation );
		if ( table().find( name ) == nullptr )
		{
			return lift_context::failure(
			    operation.tensor.span, "unsupported tensor form of '" + name + "'" );
		}
		const auto registers = [ & ]( const vector_operand& list, scalar_type type,
		                           ir::expression_id* values ) -> check_result
		{
			for ( std::size_t index = 0; index < list.count; ++index )
			{
				const auto& element = list.elements[ index ];
				const register_operand value{ *element.id, element.span };
				if ( auto checked = context.check_register( value, exact, type );
				    !checked )
				{
					return checked;
				}
				values[ index ] = context.read_register( value.id );
			}
			return {};
		};
		constexpr scalar_type s32{ type_class::signed_integer, 32 };
		constexpr scalar_type b16{ type_class::bit, 16 };
		ir::tensor_apply_priority result{};
		result.space = lowered_space( operation.space );
		result.mode = static_cast<ir::tensor_mode>( operation.mode );
		result.attribute
		    = static_cast<ir::tensor_attribute_override>( operation.attribute );
		result.tensor = { context.read_register( operation.tensor.map.id ),
		    operation.dimensions, operation.tensor.coordinates.count, {} };
		if ( auto checked
		    = registers( operation.tensor.coordinates, s32, result.tensor.values.data() );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		if ( operation.override_address )
		{
			if ( auto checked = context.check_register(
			         operation.global_address, exact, { type_class::bit, 64 } );
			    !checked )
			{
				return std::unexpected( checked.error() );
			}
			result.global_address
			    = context.read_register( operation.global_address.id );
		}
		if ( operation.attribute != tensor_attribute_override::none )
		{
			// Each size is an 8-bit or 16-bit register (Table 35).
			result.size_count = operation.sizes.count;
			for ( std::size_t index = 0; index < operation.sizes.count; ++index )
			{
				const auto& element = operation.sizes.elements[ index ];
				const register_operand value{ *element.id, element.span };
				if ( context.check_register(
				         value, exact, { type_class::bit, 8 } ) )
				{
					result.sizes[ index ] = context.read_register( value.id );
					continue;
				}
				if ( auto checked = context.check_register( value, exact, b16 );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				result.sizes[ index ] = context.read_register( value.id );
			}
		}
		if ( operation.attribute == tensor_attribute_override::global_dim_stride )
		{
			result.stride_count = operation.lower_strides.count;
			if ( auto checked = registers( operation.lower_strides,
			         { type_class::bit, 32 }, result.lower_strides.data() );
			    !checked )
			{
				return std::unexpected( checked.error() );
			}
			if ( auto checked
			    = context.check_register( operation.upper_strides, exact, b16 );
			    !checked )
			{
				return std::unexpected( checked.error() );
			}
			result.upper_strides = context.read_register( operation.upper_strides.id );
		}
		// im2col offsets and wHalo/wOffset are 16-bit registers.
		result.offsets.count = operation.im2col.count;
		if ( auto checked
		    = registers( operation.im2col, b16, result.offsets.values.data() );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		return result;
	}
}
