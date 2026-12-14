#include "probes.hh"

#include "forms/families.hh"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <iterator>
#include <ostream>
#include <sstream>
#include <string_view>
#include <tuple>
#include <utility>

namespace kerneldec::semantics
{
	scalar make_scalar( char kind, unsigned bits )
	{
		return { std::string( 1, kind ) + std::to_string( bits ), bits, kind == 's' };
	}

	form make_form( std::string spelling, scalar value_type, std::string_view operands,
	    unsigned result_bits )
	{
		form item;
		item.spelling = std::move( spelling );
		item.type = std::move( value_type );
		item.destination_bits = result_bits == 0 ? item.type.bits : result_bits;
		item.instruction = item.spelling + " " + std::string( operands ) + ";";
		item.body = write_standard_body;
		return item;
	}

	std::vector<std::uint64_t> boundary_values( unsigned bits, unsigned destination_bits )
	{
		const auto sign = std::uint64_t{ 1 } << ( bits - 1 );
		const auto destination_sign = std::uint64_t{ 1 } << ( destination_bits - 1 );
		std::vector<std::uint64_t> values{ 0, 1, mask( bits ), sign - 1, sign, sign + 1,
		    destination_sign - 1, destination_sign, destination_sign + 1,
		    mask( destination_bits ), mask( destination_bits ) + 1, 0xaaaaaaaaaaaaaaaaull };
		std::sort( values.begin(), values.end() );
		values.erase( std::unique( values.begin(), values.end() ), values.end() );
		return values;
	}

	std::vector<input> boundary_inputs(
	    std::span<const std::uint64_t> left, std::span<const std::uint64_t> right )
	{
		std::vector<input> result;
		result.reserve( left.size() * right.size() * 2 );
		for ( const auto a : left )
		{
			for ( const auto b : right )
			{
				const auto c = left[ ( result.size() / 2 ) % left.size() ];
				result.push_back( { a, b, c, 0 } );
				result.push_back( { a, b, c, 1 } );
			}
		}
		return result;
	}

	std::vector<input> standard_boundaries( unsigned bits )
	{
		const auto values = boundary_values( bits, bits );
		return boundary_inputs( values, values );
	}

	bool is_active( const input& values, unsigned guard_mode )
	{
		return guard_mode == 0
		    || ( guard_mode == 1 ? values.guard != 0 : values.guard == 0 );
	}

	void write_dispatch(
	    std::ostream& out, std::string_view instruction, std::string_view after_instruction )
	{
		out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
		    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n";
		const auto emit_operation = [ & ]( std::string_view guard )
		{
			out << '\t' << guard << instruction << '\n'
			    << after_instruction << "\tbra done;\n";
		};
		emit_operation( "" );
		out << "positive:\n";
		emit_operation( "@%guard " );
		out << "negative:\n";
		emit_operation( "@!%guard " );
	}

	void write_value( std::ostream& out, const form& item )
	{
		if ( item.destination_bits == 1 )
		{
			out << "\tselp.u64 %value, 1, 0, %d;\n";
		}
		else
		{
			out << "\tcvt.u64.u" << item.destination_bits << " %value, %d;\n";
		}
	}

	void write_result( std::ostream& out, const form& item )
	{
		out << "done:\n";
		write_value( out, item );
		out << "\tst.global.u64 [%out], %value;\n";
	}

	void write_standard_body( const form& item, std::ostream& out )
	{
		write_dispatch( out, item.instruction );
		write_result( out, item );
	}

	std::vector<form> forms()
	{
		constexpr std::array families{ arithmetic_forms, logic_forms, compare_forms,
		    funnel_forms, async_copy_forms, mbarrier_forms, cache_forms, pack_forms,
		    bulk_forms, move_forms, special_register_forms, convert_forms, memory_forms,
		    control_forms, atomic_forms, bits_forms, warp_forms, float_arithmetic_forms,
		    half_forms, call_forms, video_forms, packed_integer_forms, cluster_forms,
		    stack_forms, texture_forms, surface_forms, tensor_forms, tcgen05_forms,
		    multimem_forms, fabric_forms, approximation_forms, legacy_forms, l2_hint_forms,
		    trace_forms, sparse_forms, launch_control_forms, wgmma_forms,
		    declarations_forms, mixed_forms };
		std::vector<form> result;
		for ( const auto family : families )
		{
			auto group = family();
			result.insert( result.end(), std::make_move_iterator( group.begin() ),
			    std::make_move_iterator( group.end() ) );
		}
		for ( std::size_t index = 0; index < result.size(); ++index )
		{
			result[ index ].name = "probe_" + std::to_string( index );
		}
		return result;
	}

	std::uint64_t comparison_mask( const form& item )
	{
		return item.destination_bits == 16 ? 0xffffull : ~std::uint64_t{};
	}

	namespace
	{
		// Order variants by feature inclusion and isolate compile-only probes.
		std::tuple<unsigned, unsigned, bool> target_key( const form& item )
		{
			return { item.target,
			    item.target_variant == 'a'       ? 2u
			        : item.target_variant == 'f' ? 1u
			                                     : 0u,
			    item.doc_derived };
		}
	}

	std::string target_name( unsigned target, char variant )
	{
		auto name = std::to_string( target );
		if ( variant != 0 )
		{
			name += variant;
		}
		return name;
	}

	bool runs_on( const probe_module& shard, unsigned capability )
	{
		const auto family = []( unsigned architecture )
		{ return architecture == 101 ? 11 : architecture / 10; };
		switch ( shard.target_variant )
		{
		case 'a':
			return capability == shard.target;
		case 'f':
			return capability >= shard.target
			    && family( capability ) == family( shard.target );
		default:
			return capability >= shard.target;
		}
	}

	std::vector<probe_module> probe_modules( std::vector<form> table )
	{
		std::stable_sort( table.begin(), table.end(),
		    []( const form& left, const form& right )
		    { return target_key( left ) < target_key( right ); } );
		std::vector<probe_module> result;
		for ( auto first = table.begin(); first != table.end(); )
		{
			const auto key = target_key( *first );
			const auto last = std::find_if( first, table.end(),
			    [ key ]( const form& item ) { return target_key( item ) != key; } );
			const auto count = static_cast<std::size_t>( last - first );
			const auto modules = ( count + module_form_limit - 1 ) / module_form_limit;
			for ( std::size_t index = 0; index < modules; ++index )
			{
				const auto size
				    = count / modules + ( index < count % modules ? 1 : 0 );
				auto& shard
				    = result.emplace_back( probe_module{ "generated_probes_sm"
				            + target_name( first->target, first->target_variant )
				            + ( first->doc_derived ? "_doc_" : "_" )
				            + std::to_string( index ),
				        first->target, {}, first->target_variant,
				        first->doc_derived } );
				shard.forms.assign( std::make_move_iterator( first ),
				    std::make_move_iterator(
				        first + static_cast<std::ptrdiff_t>( size ) ) );
				first += static_cast<std::ptrdiff_t>( size );
			}
		}
		return result;
	}

	std::vector<std::string> statement_opcodes( std::string_view text )
	{
		std::vector<std::string> result;
		const auto separator = []( char value )
		{
			return value == ' ' || value == '\t' || value == '\n' || value == '\r'
			    || value == ';' || value == '{' || value == '}';
		};
		while ( !text.empty() )
		{
			const auto end = text.find_first_of( ";\n" );
			auto statement = text.substr( 0, end );
			text.remove_prefix( end == std::string_view::npos ? text.size() : end + 1 );
			const auto token = [ & ]
			{
				while ( !statement.empty() && separator( statement.front() ) )
				{
					statement.remove_prefix( 1 );
				}
				auto length = std::size_t{ 0 };
				while (
				    length < statement.size() && !separator( statement[ length ] ) )
				{
					++length;
				}
				const auto word = statement.substr( 0, length );
				statement.remove_prefix( length );
				return word;
			};
			auto opcode = token();
			if ( opcode.starts_with( '@' ) )
			{
				opcode = token();
			}
			if ( !opcode.empty() && opcode.front() >= 'a' && opcode.front() <= 'z'
			    && !opcode.ends_with( ':' ) )
			{
				result.emplace_back( opcode );
			}
		}
		std::sort( result.begin(), result.end() );
		result.erase( std::unique( result.begin(), result.end() ), result.end() );
		return result;
	}

	std::vector<std::string> expected_opcodes( const probe_module& shard )
	{
		std::vector<std::string> result;
		for ( const auto& item : shard.forms )
		{
			auto opcodes = statement_opcodes( item.instruction );
			result.insert( result.end(), std::make_move_iterator( opcodes.begin() ),
			    std::make_move_iterator( opcodes.end() ) );
		}
		std::sort( result.begin(), result.end() );
		result.erase( std::unique( result.begin(), result.end() ), result.end() );
		return result;
	}

	std::string generate_module( std::span<const form> table )
	{
		std::ostringstream out;
		form highest;
		bool constant_map = false;
		// The default target would promote sm_1x mad.f32 and legacy shfl/vote.
		highest.target = table.empty() ? highest.target : table.front().target;
		highest.target_variant = table.empty() ? char{} : table.front().target_variant;
		for ( const auto& item : table )
		{
			constant_map |= item.tensor_map == tensor_map_storage::constant;
			if ( target_key( highest ) < target_key( item ) )
			{
				highest.target = item.target;
				highest.target_variant = item.target_variant;
			}
		}
		out << ".version 9.5\n.target sm_"
		    << target_name( highest.target, highest.target_variant )
		    << "\n.address_size 64\n";
		if ( constant_map )
		{
			out << ".visible .const .align 64 .b8 " << constant_tensor_map
			    << "[128];\n";
		}
		std::vector<std::string_view> shared;
		for ( const auto& item : table )
		{
			const auto declaration = item.shared_declaration;
			if ( !declaration.empty()
			    && std::find( shared.begin(), shared.end(), declaration )
			        == shared.end() )
			{
				out << '\n' << declaration;
				shared.push_back( declaration );
			}
			if ( !item.module_declarations.empty() )
			{
				out << '\n' << item.module_declarations;
			}
			out << "\n.visible .entry " << item.name
			    << "(.param .u64 input_ptr, .param .u64 output_ptr, .param .u32 mode, "
			       ".param .";
			if ( item.tensor_map == tensor_map_storage::parameter )
			{
				out << "align 64 .b8 payload[128]";
			}
			else
			{
				out << item.parameter_type << " payload";
				if ( item.parameter_elements != 0 )
				{
					out << '[' << item.parameter_elements << ']';
				}
			}
			out << ")\n"
			    << item.entry_directives << "{\n"
			    << "\t.reg .b32 %index, %temp, %mode;\n"
			    << "\t.reg .b64 %in, %out, %offset, %raw_a, %raw_b, %raw_c, "
			       "%raw_guard, %value, %memory, %generic, %global;\n"
			    << "\t.reg .pred %guard, %dispatch, %condition;\n";
			if ( item.type.bits == 1 )
			{
				out << "\t.reg .pred %a, %b;\n";
			}
			else
			{
				out << "\t.reg .b" << std::max( 16u, item.type.bits )
				    << " %a, %b;\n";
			}
			if ( item.destination_bits == 1 )
			{
				out << "\t.reg .pred %d;\n";
			}
			else
			{
				out << "\t.reg .b" << item.destination_bits << " %d;\n";
			}
			out << "\t.reg .b" << std::max( 16u, item.destination_bits ) << " %c;\n"
			    << item.declarations;
			out << "\tld.param.u64 %in, [input_ptr];\n\tld.param.u64 %out, "
			       "[output_ptr];\n"
			    << "\tld.param.u32 %mode, [mode];\n";
			if ( item.cancellation != cancellation_probe::none )
			{
				item.body( item, out );
				out << "\tret;\n}\n";
				continue;
			}
			out << "\tmov.u32 %index, %ctaid.z;\n\tmul.lo.u32 %index, %index, 3;\n"
			    << "\tmov.u32 %temp, %ctaid.y;\n\tadd.u32 %index, %index, %temp;\n"
			    << "\tmul.lo.u32 %index, %index, 2;\n\tmov.u32 %temp, "
			       "%ctaid.x;\n\tadd.u32 %index, %index, %temp;\n"
			    << "\tmul.lo.u32 %index, %index, 2;\n\tmov.u32 %temp, "
			       "%tid.z;\n\tadd.u32 %index, %index, %temp;\n"
			    << "\tmul.lo.u32 %index, %index, 2;\n\tmov.u32 %temp, "
			       "%tid.y;\n\tadd.u32 %index, %index, %temp;\n"
			    << "\tmul.lo.u32 %index, %index, 8;\n\tmov.u32 %temp, "
			       "%tid.x;\n\tadd.u32 %index, %index, %temp;\n"
			    << "\tmul.wide.u32 %offset, %index, 32;\n\tadd.u64 %in, %in, %offset;\n"
			    << "\tmul.wide.u32 %offset, %index, 8;\n\tadd.u64 %out, %out, "
			       "%offset;\n"
			    << "\tld.global.u64 %raw_a, [%in];\n\tld.global.u64 %raw_b, [%in+8];\n"
			    << "\tld.global.u64 %raw_c, [%in+16];\n\tld.global.u64 %raw_guard, "
			       "[%in+24];\n"
			    << "\tsetp.ne.u64 %guard, %raw_guard, 0;\n\tand.b64 %value, %raw_c, "
			       "1;\n"
			    << "\tsetp.ne.u64 %condition, %value, 0;\n";
			if ( item.type.bits == 1 )
			{
				out << "\tand.b64 %value, %raw_a, 1;\n\tsetp.ne.u64 %a, %value, "
				       "0;\n"
				    << "\tand.b64 %value, %raw_b, 1;\n\tsetp.ne.u64 %b, %value, "
				       "0;\n";
			}
			else
			{
				// Signed preparation makes the physical high half of 16-bit operands canonical.
				const auto prepare = ( item.type.is_signed ? "s" : "u" )
				    + std::to_string( std::max( 16u, item.type.bits ) );
				out << "\tcvt." << prepare << ".u64 %a, %raw_a;\n\tcvt." << prepare
				    << ".u64 %b, %raw_b;\n";
			}
			out << "\tcvt.u" << std::max( 16u, item.destination_bits )
			    << ".u64 %c, %raw_c;\n";
			if ( item.destination_bits == 1 )
			{
				out << "\tmov.pred %d, 0;\n";
			}
			else
			{
				out << "\tmov.b" << item.destination_bits << " %d, "
				    << ( output_sentinel & mask( item.destination_bits ) ) << ";\n";
			}
			item.body( item, out );
			out << "\tret;\n}\n";
		}
		return out.str();
	}

	std::array<unsigned, 3> level_extent( const resource& object, unsigned level )
	{
		const auto reduce = [ level ]( unsigned size )
		{ return size == 0 ? 0u : std::max( 1u, size >> level ); };
		return { reduce( object.width ), reduce( object.height ),
		    object.layered || object.cubemap ? object.depth : reduce( object.depth ) };
	}

	std::uint32_t resource_channel( const resource& object, unsigned level, unsigned x,
	    unsigned y, unsigned z, unsigned channel )
	{
		std::uint64_t state = ( std::uint64_t{ level } << 56 )
		    ^ ( std::uint64_t{ z } << 40 ) ^ ( std::uint64_t{ y } << 24 )
		    ^ ( std::uint64_t{ x } << 4 ) ^ channel
		    ^ ( std::uint64_t{ object.width } << 48 );
		state = ( state ^ ( state >> 31 ) ) * 0x9e3779b97f4a7c15ull;
		state = ( state ^ ( state >> 29 ) ) * 0xbf58476d1ce4e5b9ull;
		const auto bits = static_cast<std::uint32_t>( state ^ ( state >> 32 ) );
		if ( object.channel_kind == 'f'
		    && object.contents == texel_contents::small_integers )
		{
			return std::bit_cast<std::uint32_t>(
			    static_cast<float>( static_cast<int>( bits % 128 ) - 64 ) );
		}
		return static_cast<std::uint32_t>( bits & mask( object.channel_bits ) );
	}

	std::vector<std::uint8_t> resource_bytes( const resource& object, unsigned level )
	{
		const auto extent = level_extent( object, level );
		const auto channel_bytes = object.channel_bits / 8;
		std::vector<std::uint8_t> result;
		result.reserve( std::size_t{ extent[ 0 ] } * std::max( 1u, extent[ 1 ] )
		    * std::max( 1u, extent[ 2 ] ) * object.channels * channel_bytes );
		for ( unsigned z = 0; z < std::max( 1u, extent[ 2 ] ); ++z )
		{
			for ( unsigned y = 0; y < std::max( 1u, extent[ 1 ] ); ++y )
			{
				for ( unsigned x = 0; x < extent[ 0 ]; ++x )
				{
					for ( unsigned channel = 0; channel < object.channels;
					    ++channel )
					{
						const auto value = resource_channel(
						    object, level, x, y, z, channel );
						for ( unsigned byte = 0; byte < channel_bytes;
						    ++byte )
						{
							result.push_back( static_cast<std::uint8_t>(
							    value >> ( 8 * byte ) ) );
						}
					}
				}
			}
		}
		return result;
	}
}
