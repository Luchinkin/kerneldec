#include "instruction_table.hh"

#include "lift/families.hh"

#include <variant>

namespace kerneldec::ptx
{
	bool type_set::contains( scalar_type type ) const noexcept
	{
		if ( ( classes & class_bit( type.kind ) ) == 0 )
		{
			return false;
		}
		if ( type.kind == type_class::predicate )
		{
			return type.bits == 1;
		}
		return ( type.bits == 8 || type.bits == 16 || type.bits == 32 || type.bits == 64
		           || type.bits == 128 )
		    && type.bits >= minimum_bits && type.bits <= maximum_bits;
	}

	bool is_integer_or_bit( scalar_type type ) noexcept
	{
		return type_sets::memory_types.contains( type );
	}

	std::string type_name( scalar_type type )
	{
		switch ( type.kind )
		{
		case type_class::predicate:
			return "pred";
		case type_class::brain_float:
			return "bf16";
		case type_class::half_pair:
			return "f16x2";
		case type_class::brain_float_pair:
			return "bf16x2";
		default:
			break;
		}
		constexpr std::string_view prefixes[]{ "b", "u", "s", "f" };
		return std::string( prefixes[ static_cast<unsigned>( type.kind ) ] )
		    + std::to_string( type.bits );
	}

	std::string mnemonic_name( const instruction_view& instruction )
	{
		if ( instruction.memory_hints )
		{
			return memory_mnemonic( instruction );
		}
		std::string name( instruction.rule->mnemonic );
		for ( unsigned index = 0; index < instruction.type_count; ++index )
		{
			name += "." + type_name( instruction.types[ index ] );
		}
		return name;
	}

	std::span<const std::span<const instruction_rule>> instruction_rules()
	{
		static const std::array families{
		    memory_rules(),
		    async_copy_rules(),
		    cache_rules(),
		    pack_rules(),
		    mbarrier_rules(),
		    bulk_rules(),
		    move_rules(),
		    special_register_rules(),
		    arithmetic_rules(),
		    integer_extra_rules(),
		    logic_rules(),
		    funnel_rules(),
		    compare_rules(),
		    convert_rules(),
		    control_rules(),
		    atomic_rules(),
		    bits_rules(),
		    warp_rules(),
		    float_arithmetic_rules(),
		    mixed_rules(),
		    call_rules(),
		    video_rules(),
		    tensor_rules(),
		    wgmma_rules(),
		    tcgen05_rules(),
		    half_rules(),
		    packed_integer_rules(),
		    stack_rules(),
		    texture_rules(),
		    surface_rules(),
		    cluster_rules(),
		    multimem_rules(),
		    fabric_rules(),
		    approximation_rules(),
		    legacy_rules(),
		    l2_hint_rules(),
		    trace_rules(),
		    sparse_rules(),
		    launch_control_rules(),
		};
		return families;
	}

	instruction_view describe_instruction( const instruction_operation& operation )
	{
		return std::visit(
		    []( const auto& value ) { return describe( value ); }, operation );
	}
}
