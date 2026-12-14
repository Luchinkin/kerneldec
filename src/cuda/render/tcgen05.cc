// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100a, sm_101a/sm_110a, sm_103a, sm_107a or their sm_100f/sm_103f/sm_107f/sm_110f families).
#include "memory.hh"
#include "nodes.hh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::cuda::render
{
	namespace
	{
		using ir::tcgen05_operation;

		std::string_view constraint( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b16:
				return "h";
			case ir::width::b64:
				return "l";
			default:
				return "r";
			}
		}

		std::vector<std::size_t> group_starts( const ir::tcgen05_instruction& operation )
		{
			std::vector<std::size_t> result;
			result.reserve( operation.groups.size() );
			std::size_t index = 0;
			for ( const auto& group : operation.groups )
			{
				result.push_back( index );
				index += group.count;
			}
			return result;
		}

		void value( context& renderer, const ir::tcgen05_operand& item )
		{
			if ( item.kind == ir::tcgen05_operand_kind::immediate )
			{
				renderer.output() += decimal( item.value );
				renderer.output() += 'u';
				return;
			}
			renderer.argument(
			    ir::expression_id{ static_cast<std::uint32_t>( item.value ) } );
		}

		// Rebuild the enable-input-d predicate from a .b32 operand with setp.ne.b32.
		void emit_asm( context& renderer, const ir::tcgen05_instruction& operation )
		{
			auto& output = renderer.output();
			std::size_t outputs = 0;
			bool predicate = false;
			for ( const auto& item : operation.operands )
			{
				outputs += item.kind == ir::tcgen05_operand_kind::output ? 1 : 0;
				predicate
				    = predicate || item.kind == ir::tcgen05_operand_kind::predicate;
			}
			std::size_t next_output = 0;
			std::size_t next_input = outputs;
			output += "asm volatile(\"";
			if ( predicate )
			{
				std::size_t index = outputs;
				for ( const auto& item : operation.operands )
				{
					if ( item.kind == ir::tcgen05_operand_kind::predicate )
					{
						break;
					}
					index
					    += item.kind == ir::tcgen05_operand_kind::input ? 1 : 0;
				}
				output += "{\\n\\t.reg .pred enable_input_d;\\n\\tsetp.ne.b32 "
				          "enable_input_d, %";
				output += decimal( index );
				output += ", 0;\\n\\t";
			}
			output += operation.opcode;
			std::size_t index = 0;
			bool first_group = true;
			for ( const auto& group : operation.groups )
			{
				output += first_group ? " " : ", ";
				first_group = false;
				output += group.kind == ir::tcgen05_group_kind::vector
				    ? "{"
				    : ( group.kind == ir::tcgen05_group_kind::address ? "[" : "" );
				for ( std::size_t element = 0; element < group.count; ++element )
				{
					const auto& item = operation.operands[ index++ ];
					if ( element != 0 )
					{
						output += ", ";
					}
					switch ( item.kind )
					{
					case ir::tcgen05_operand_kind::immediate:
						output += decimal( item.value );
						break;
					case ir::tcgen05_operand_kind::predicate:
						output += "enable_input_d";
						++next_input;
						break;
					case ir::tcgen05_operand_kind::output:
						output += '%';
						output += decimal( next_output++ );
						break;
					case ir::tcgen05_operand_kind::input:
						output += '%';
						output += decimal( next_input++ );
						break;
					}
				}
				output += group.kind == ir::tcgen05_group_kind::vector
				    ? "}"
				    : ( group.kind == ir::tcgen05_group_kind::address ? "]" : "" );
			}
			output += predicate ? ";\\n}\" :" : ";\" :";
			bool first = true;
			for ( const auto& item : operation.operands )
			{
				if ( item.kind != ir::tcgen05_operand_kind::output )
				{
					continue;
				}
				output += first ? " \"=" : ", \"=";
				first = false;
				output += constraint( item.type );
				output += "\"(";
				renderer.name( 'r', item.value );
				output += ')';
			}
			output += " :";
			first = true;
			for ( const auto& item : operation.operands )
			{
				if ( item.kind == ir::tcgen05_operand_kind::output
				    || item.kind == ir::tcgen05_operand_kind::immediate )
				{
					continue;
				}
				output += first ? " \"" : ", \"";
				first = false;
				if ( item.kind == ir::tcgen05_operand_kind::predicate )
				{
					output += "r\"(static_cast<std::uint32_t>(";
					value( renderer, item );
					output += "))";
					continue;
				}
				output += constraint( item.type );
				output += "\"(";
				value( renderer, item );
				output += ')';
			}
			output += " : \"memory\")";
		}

		std::string_view cta_group( const ir::tcgen05_qualifiers& qualifiers )
		{
			return qualifiers.cta_group == 2 ? "cuda::ptx::cta_group_2"
			                                 : "cuda::ptx::cta_group_1";
		}

		std::string_view shape_name( ir::tcgen05_shape shape )
		{
			constexpr std::string_view names[]{ "", "16x64b", "16x128b", "16x256b",
			    "32x32b", "16x32bx2", "128x256b", "4x256b", "128x128b", "64x128b",
			    "32x128b" };
			return names[ static_cast<std::size_t>( shape ) ];
		}

		std::string_view kind_name( ir::tcgen05_kind kind )
		{
			constexpr std::string_view names[]{ "", "cuda::ptx::kind_f16",
			    "cuda::ptx::kind_tf32", "cuda::ptx::kind_f8f6f4", "cuda::ptx::kind_i8",
			    "cuda::ptx::kind_mxf8f6f4", "cuda::ptx::kind_mxf4",
			    "cuda::ptx::kind_mxf4nvf4" };
			return names[ static_cast<std::size_t>( kind ) ];
		}

		std::string_view collector_name( ir::tcgen05_collector usage )
		{
			constexpr std::string_view names[]{
			    "", "fill", "use", "lastuse", "discard" };
			return names[ static_cast<std::size_t>( usage ) ];
		}

		// Without scale-input-d, CUDA 13.5 overload resolution is ambiguous.
		// Explicit dot_kind and dot_cta_group exclude the scaled overloads,
		// whose first template parameter is an int.
		std::string mma_wrapper( const ir::tcgen05_instruction& operation, bool tensor_a,
		    bool lanes, bool scale_input )
		{
			const auto& qualifiers = operation.qualifiers;
			const auto kind = qualifiers.kind;
			const bool block_scale = kind == ir::tcgen05_kind::mxf8f6f4
			    || kind == ir::tcgen05_kind::mxf4 || kind == ir::tcgen05_kind::mxf4nvf4;
			// libcu++ has no wrapper for .kind::ti16, .decompress::lut::b, .collector::b::*
			// outside tcgen05.mma.ws, or .ashift.
			if ( qualifiers.ashift || kind == ir::tcgen05_kind::ti16
			    || qualifiers.decompress
			    || ( !qualifiers.weight_stationary
			        && qualifiers.collector_b != ir::tcgen05_collector::none ) )
			{
				return {};
			}
			const auto collector = [ & ]( std::string& name )
			{
				if ( qualifiers.collector_a != ir::tcgen05_collector::none )
				{
					name += "_collector_a_";
					name += collector_name( qualifiers.collector_a );
				}
			};
			if ( qualifiers.weight_stationary )
			{
				if ( qualifiers.sparse
				    || qualifiers.collector_b == ir::tcgen05_collector::none )
				{
					return {};
				}
				std::string name = tensor_a ? "tcgen05_mma_ws_tmem_a_collector_b"
				                            : "tcgen05_mma_ws_collector_b";
				name += decimal( qualifiers.collector_buffer );
				name += '_';
				name += collector_name( qualifiers.collector_b );
				return name;
			}
			if ( !block_scale )
			{
				if ( qualifiers.collector_a != ir::tcgen05_collector::none )
				{
					return {};
				}
				if ( qualifiers.sparse )
				{
					const bool supported = kind == ir::tcgen05_kind::f16
					    || kind == ir::tcgen05_kind::f8f6f4;
					return supported && !lanes && !scale_input
					    ? std::string( tensor_a ? "tcgen05_mma_sp_tmem_a"
					                            : "tcgen05_mma_sp" )
					    : std::string{};
				}
				std::string name = tensor_a ? "tcgen05_mma_tmem_a" : "tcgen05_mma";
				if ( scale_input )
				{
					return name;
				}
				name += "<cuda::ptx::dot_kind::";
				name += kind_name( kind ).substr(
				    std::string_view( "cuda::ptx::kind_" ).size() );
				if ( !lanes )
				{
					name += ", cuda::ptx::dot_cta_group::cta_group_";
					name += decimal( qualifiers.cta_group );
				}
				name += '>';
				return name;
			}
			std::string name = qualifiers.sparse ? "tcgen05_mma_sp_block_scale_"
			                                     : "tcgen05_mma_block_scale_";
			switch ( qualifiers.scale )
			{
			case ir::tcgen05_scale::none:
				return {};
			case ir::tcgen05_scale::vector_1x:
				name += "vec_1x";
				break;
			case ir::tcgen05_scale::vector_2x:
				name += tensor_a ? "vec_2" : "vec_2x";
				break;
			case ir::tcgen05_scale::vector_4x:
				name += "vec_4x";
				break;
			case ir::tcgen05_scale::block16:
				name += "block16";
				break;
			case ir::tcgen05_scale::block32:
				name += "block32";
				break;
			}
			if ( qualifiers.sparse && qualifiers.scale != ir::tcgen05_scale::block16
			    && qualifiers.scale != ir::tcgen05_scale::block32 )
			{
				return {};
			}
			if ( tensor_a )
			{
				name += "_tmem_a";
			}
			collector( name );
			return name;
		}

		void begin( context& renderer, std::string_view function )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			renderer.output() += "cuda::ptx::";
			renderer.output() += function;
			renderer.output() += '(';
		}

		void arguments( context& renderer, const ir::tcgen05_instruction& operation,
		    std::size_t first, std::size_t count, bool leading_comma )
		{
			for ( std::size_t index = first; index < first + count; ++index )
			{
				if ( leading_comma || index != first )
				{
					renderer.output() += ", ";
				}
				value( renderer, operation.operands[ index ] );
			}
		}

		bool emit_mma( context& renderer, const ir::tcgen05_instruction& operation )
		{
			const auto& qualifiers = operation.qualifiers;
			const auto starts = group_starts( operation );
			const bool tensor_a
			    = operation.groups[ 1 ].kind == ir::tcgen05_group_kind::address;
			bool lanes = false;
			for ( const auto& group : operation.groups )
			{
				lanes = lanes || group.kind == ir::tcgen05_group_kind::vector;
			}
			const auto& last = operation.operands.back();
			const bool scale_input = !qualifiers.weight_stationary
			    && last.kind == ir::tcgen05_operand_kind::immediate;
			const auto name = mma_wrapper( operation, tensor_a, lanes, scale_input );
			if ( name.empty() )
			{
				return false;
			}
			begin( renderer, name );
			auto& output = renderer.output();
			if ( qualifiers.weight_stationary )
			{
				output += cta_group( qualifiers );
				output += ", ";
				output += kind_name( qualifiers.kind );
			}
			else
			{
				output += kind_name( qualifiers.kind );
				output += ", ";
				output += cta_group( qualifiers );
			}
			for ( std::size_t group = 0; group < operation.groups.size(); ++group )
			{
				const auto start = starts[ group ];
				const auto count = operation.groups[ group ].count;
				if ( operation.groups[ group ].kind
				    == ir::tcgen05_group_kind::vector )
				{
					output += ", {";
					arguments( renderer, operation, start, count, false );
					output += '}';
					continue;
				}
				const auto& item = operation.operands[ start ];
				if ( item.kind == ir::tcgen05_operand_kind::immediate )
				{
					output += ", cuda::ptx::n32_t<";
					output += decimal( item.value );
					output += ">{}";
					continue;
				}
				arguments( renderer, operation, start, count, true );
			}
			output += ')';
			return true;
		}

		void emit_load( context& renderer, const ir::tcgen05_instruction& operation )
		{
			const auto& qualifiers = operation.qualifiers;
			auto& output = renderer.output();
			const auto count = operation.groups[ 0 ].count;
			output += "{ std::uint32_t ";
			output += renderer.prefix();
			output += "tmem[";
			output += decimal( count );
			output += "]; ";
			std::string function = "tcgen05_ld_";
			function += shape_name( qualifiers.shape );
			if ( qualifiers.packed )
			{
				function += "_pack_16b";
			}
			begin( renderer, function );
			output += renderer.prefix();
			output += "tmem, ";
			value( renderer, operation.operands[ count ] );
			if ( operation.groups.size() == 3 )
			{
				output += ", cuda::ptx::n32_t<";
				output += decimal( operation.operands[ count + 1 ].value );
				output += ">{}";
			}
			output += ");";
			for ( std::size_t index = 0; index < count; ++index )
			{
				output += ' ';
				renderer.name( 'r', operation.operands[ index ].value );
				output += " = ";
				output += renderer.prefix();
				output += "tmem[";
				output += decimal( index );
				output += "];";
			}
			output += " }";
		}

		std::string_view element_type( ir::tcgen05_element element )
		{
			switch ( element )
			{
			case ir::tcgen05_element::s32:
				return "std::int32_t";
			case ir::tcgen05_element::f32:
				return "float";
			default:
				return "std::uint32_t";
			}
		}

		void element_bits(
		    context& renderer, ir::tcgen05_element element, std::string_view value )
		{
			auto& output = renderer.output();
			const bool unsigned_element = element == ir::tcgen05_element::u32;
			output += element == ir::tcgen05_element::f32 ? "__float_as_uint("
			    : unsigned_element                        ? ""
			                       : "static_cast<std::uint32_t>(";
			output += renderer.prefix();
			output += value;
			output += unsigned_element ? "" : ")";
		}

		// The wrapper returns the reduction separately from the loaded register array.
		void emit_reduction_load(
		    context& renderer, const ir::tcgen05_instruction& operation )
		{
			const auto& qualifiers = operation.qualifiers;
			auto& output = renderer.output();
			const bool compress = qualifiers.sparse_compress;
			const auto element = qualifiers.element;
			const auto type = element_type( element );
			const std::size_t lists = compress ? 2 : 1;
			std::size_t index = 0;
			output += "{ ";
			for ( std::size_t list = 0; list < lists; ++list )
			{
				const bool metadata = compress && list == 0;
				output += metadata ? "std::uint32_t" : type;
				output += ' ';
				output += renderer.prefix();
				output += metadata ? "meta[" : "tmem[";
				output += decimal( operation.groups[ list ].count );
				output += "]; ";
			}
			output += "const ";
			output += type;
			output += ' ';
			output += renderer.prefix();
			output += "red = ";
			std::string function
			    = compress ? "tcgen05_ld_red_spcompress_" : "tcgen05_ld_red_";
			function += shape_name( qualifiers.shape );
			if ( qualifiers.absolute )
			{
				function += "_abs";
			}
			begin( renderer, function );
			output += qualifiers.reduction == ir::tcgen05_reduction::min
			    ? "cuda::ptx::op_min, "
			    : "cuda::ptx::op_max, ";
			if ( compress )
			{
				output += renderer.prefix();
				output += "meta, ";
			}
			output += renderer.prefix();
			output += "tmem, ";
			std::size_t first_input = 0;
			for ( std::size_t list = 0; list <= lists; ++list )
			{
				first_input += operation.groups[ list ].count;
			}
			value( renderer, operation.operands[ first_input ] );
			if ( operation.groups.size() == lists + 3 )
			{
				output += ", cuda::ptx::n32_t<";
				output += decimal( operation.operands[ first_input + 1 ].value );
				output += ">{}";
			}
			output += ");";
			for ( std::size_t list = 0; list < lists; ++list )
			{
				const bool metadata = compress && list == 0;
				for ( std::size_t item = 0; item < operation.groups[ list ].count;
				    ++item )
				{
					output += ' ';
					renderer.name( 'r', operation.operands[ index++ ].value );
					output += " = ";
					element_bits( renderer,
					    metadata ? ir::tcgen05_element::u32 : element,
					    ( metadata ? "meta[" : "tmem[" ) + decimal( item )
					        + ']' );
					output += ';';
				}
			}
			output += ' ';
			renderer.name( 'r', operation.operands[ index ].value );
			output += " = ";
			element_bits( renderer, element, "red" );
			output += "; }";
		}

		void emit_store( context& renderer, const ir::tcgen05_instruction& operation )
		{
			const auto& qualifiers = operation.qualifiers;
			auto& output = renderer.output();
			const auto& values = operation.groups.back();
			const auto first = operation.operands.size() - values.count;
			output += "{ const std::uint32_t ";
			output += renderer.prefix();
			output += "tmem[";
			output += decimal( values.count );
			output += "]{";
			arguments( renderer, operation, first, values.count, false );
			output += "}; ";
			std::string function = "tcgen05_st_";
			function += shape_name( qualifiers.shape );
			if ( qualifiers.packed )
			{
				function += "_unpack_16b";
			}
			begin( renderer, function );
			value( renderer, operation.operands[ 0 ] );
			if ( operation.groups.size() == 3 )
			{
				output += ", cuda::ptx::n32_t<";
				output += decimal( operation.operands[ 1 ].value );
				output += ">{}";
			}
			output += ", ";
			output += renderer.prefix();
			output += "tmem); }";
		}

		void emit_copy( context& renderer, const ir::tcgen05_instruction& operation )
		{
			const auto& qualifiers = operation.qualifiers;
			std::string function = "tcgen05_cp_";
			function += shape_name( qualifiers.shape );
			switch ( qualifiers.multicast )
			{
			case ir::tcgen05_multicast::none:
				break;
			case ir::tcgen05_multicast::warpx2_02_13:
				function += "_warpx2_02_13";
				break;
			case ir::tcgen05_multicast::warpx2_01_23:
				function += "_warpx2_01_23";
				break;
			case ir::tcgen05_multicast::warpx4:
				function += "_warpx4";
				break;
			}
			switch ( qualifiers.source_format )
			{
			case ir::tcgen05_source_format::none:
				break;
			case ir::tcgen05_source_format::b6x16_p32:
				function += "_b8x16_b6x16_p32";
				break;
			case ir::tcgen05_source_format::b4x16_p64:
				function += "_b8x16_b4x16_p64";
				break;
			}
			begin( renderer, function );
			renderer.output() += cta_group( qualifiers );
			arguments( renderer, operation, 0, 2, true );
			renderer.output() += ')';
		}
	}

	// The tcgen05.commit wrappers use cvta.to.shared, which is undefined
	// for a peer CTA's barrier. Keep the original address in asm.
	void emit( context& renderer, const ir::tcgen05_instruction& operation )
	{
		const auto& qualifiers = operation.qualifiers;
		auto& output = renderer.output();
		switch ( qualifiers.operation )
		{
		case tcgen05_operation::alloc:
			if ( qualifiers.space == ir::tcgen05_space::generic )
			{
				emit_asm( renderer, operation );
				return;
			}
			begin( renderer,
			    qualifiers.exclusive ? "tcgen05_alloc_exclusive" : "tcgen05_alloc" );
			output += cta_group( qualifiers );
			output += ", ";
			space_pointer( renderer, "", "std::uint32_t", ir::address_space::shared,
			    ir::expression_id{
			        static_cast<std::uint32_t>( operation.operands[ 0 ].value ) } );
			arguments( renderer, operation, 1, 1, true );
			output += ')';
			return;
		case tcgen05_operation::dealloc:
			begin( renderer,
			    qualifiers.exclusive ? "tcgen05_dealloc_exclusive"
			                         : "tcgen05_dealloc" );
			output += cta_group( qualifiers );
			arguments( renderer, operation, 0, 2, true );
			output += ')';
			return;
		case tcgen05_operation::relinquish_alloc_permit:
			begin( renderer, "tcgen05_relinquish_alloc_permit" );
			output += cta_group( qualifiers );
			output += ')';
			return;
		case tcgen05_operation::load:
			// libcu++ has no tcgen05.ld.spcompress (without .red) or .NaN wrappers.
			if ( qualifiers.nan
			    || ( qualifiers.sparse_compress && !qualifiers.reduce ) )
			{
				emit_asm( renderer, operation );
				return;
			}
			if ( qualifiers.reduce )
			{
				emit_reduction_load( renderer, operation );
				return;
			}
			emit_load( renderer, operation );
			return;
		case tcgen05_operation::store:
			emit_store( renderer, operation );
			return;
		case tcgen05_operation::wait_load:
			begin( renderer, "tcgen05_wait_ld" );
			output += ')';
			return;
		case tcgen05_operation::wait_store:
			begin( renderer, "tcgen05_wait_st" );
			output += ')';
			return;
		case tcgen05_operation::copy:
			emit_copy( renderer, operation );
			return;
		case tcgen05_operation::shift:
			begin( renderer, "tcgen05_shift_down" );
			output += cta_group( qualifiers );
			arguments( renderer, operation, 0, 1, true );
			output += ')';
			return;
		case tcgen05_operation::fence_before:
			begin( renderer, "tcgen05_fence_before_thread_sync" );
			output += ')';
			return;
		case tcgen05_operation::fence_after:
			begin( renderer, "tcgen05_fence_after_thread_sync" );
			output += ')';
			return;
		case tcgen05_operation::commit:
			emit_asm( renderer, operation );
			return;
		case tcgen05_operation::mma:
			if ( !emit_mma( renderer, operation ) )
			{
				emit_asm( renderer, operation );
			}
			return;
		}
	}
}
