// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90+
// with multicast objects, which the test GPU does not support).
#include "multimem.hh"

#include "memory.hh"
#include "nodes.hh"

#include <cstddef>
#include <string>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view constraint( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b8:
			case ir::width::b16:
				return "h";
			case ir::width::b64:
				return "l";
			default:
				return "r";
			}
		}

		void temporary( context& renderer, std::size_t index )
		{
			auto& output = renderer.output();
			output += renderer.prefix();
			output += 'm';
			output += decimal( index );
		}

		void write_signed_view(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const bool wide = type == ir::width::b64;
			output += "\nstatic __device__ inline ";
			output += wide ? "std::int64_t " : "std::int32_t ";
			output += prefix;
			output += wide
			    ? "signed64(std::uint64_t x)\n{\n    return x <= 0x7fffffffffffffffull "
			      "? "
			      "static_cast<std::int64_t>(x) : -static_cast<std::int64_t>(~x) - "
			      "1;\n}\n"
			    : "signed32(std::uint32_t x)\n{\n    return x <= 0x7fffffffu ? "
			      "static_cast<std::int32_t>(x) : -static_cast<std::int32_t>(~x) - "
			      "1;\n}\n";
		}

		std::string_view semantics_tag( ir::multimem_semantics semantics )
		{
			switch ( semantics )
			{
			case ir::multimem_semantics::weak:
				return "cuda::ptx::sem_weak, ";
			case ir::multimem_semantics::relaxed:
				return "cuda::ptx::sem_relaxed, ";
			case ir::multimem_semantics::acquire:
				return "cuda::ptx::sem_acquire, ";
			case ir::multimem_semantics::release:
				return "cuda::ptx::sem_release, ";
			case ir::multimem_semantics::none:
				break;
			}
			return {};
		}

		std::string_view scope_tag( ir::multimem_scope scope )
		{
			switch ( scope )
			{
			case ir::multimem_scope::cta:
				return "cuda::ptx::scope_cta, ";
			case ir::multimem_scope::cluster:
				return "cuda::ptx::scope_cluster, ";
			case ir::multimem_scope::gpu:
				return "cuda::ptx::scope_gpu, ";
			case ir::multimem_scope::sys:
				return "cuda::ptx::scope_sys, ";
			case ir::multimem_scope::none:
				break;
			}
			return {};
		}

		// libcu++ spells only the .global integer forms with explicit semantics:
		// ld_reduce .weak or .sem.scope, st .weak or .sem.scope on .b32/.b64, and red
		// .sem.scope.
		bool has_wrapper( const ir::multimem_access& operation )
		{
			if ( !operation.global || operation.vector
			    || integer_element_type( operation.element ).empty()
			    || operation.semantics == ir::multimem_semantics::none )
			{
				return false;
			}
			switch ( operation.operation )
			{
			case ir::multimem_operation::load_reduce:
			case ir::multimem_operation::reduce:
				return true;
			case ir::multimem_operation::store:
				return operation.element == ir::multimem_element::b32
				    || operation.element == ir::multimem_element::b64;
			default:
				return false;
			}
		}

		void write_wrapper( context& renderer, const ir::multimem_access& operation )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			auto& output = renderer.output();
			const auto type = integer_element_type( operation.element );
			const bool load
			    = operation.operation == ir::multimem_operation::load_reduce;
			if ( load )
			{
				renderer.name( 'r', operation.results[ 0 ].index );
				output += " = cuda::ptx::multimem_ld_reduce(";
			}
			else
			{
				output += operation.operation == ir::multimem_operation::store
				    ? "cuda::ptx::multimem_st("
				    : "cuda::ptx::multimem_red(";
			}
			output += semantics_tag( operation.semantics );
			output += scope_tag( operation.scope );
			output += reduction_tag( operation.reduction );
			space_pointer( renderer, load ? "const " : "", type,
			    ir::address_space::global, operation.address );
			if ( !load )
			{
				output += ", ";
				const auto value = operation.values[ 0 ];
				if ( type.starts_with( "std::int" ) )
				{
					signed_value( renderer, value, renderer.at( value ).type );
				}
				else
				{
					renderer.argument( value );
				}
			}
			output += ')';
		}
	}

	inline_asm::inline_asm( std::string_view opcode )
	    : opcode_( opcode )
	{
	}

	void inline_asm::text( std::string_view value )
	{
		pieces_.push_back( { piece_kind::text, std::string( value ) } );
	}

	void inline_asm::output( std::uint32_t variable, ir::width type )
	{
		pieces_.push_back( { piece_kind::output, {}, type, variable } );
	}

	void inline_asm::input( ir::expression_id value, ir::width type )
	{
		pieces_.push_back( { piece_kind::input, {}, type, value.index } );
	}

	void inline_asm::immediate( std::uint64_t value )
	{
		pieces_.push_back( { piece_kind::immediate, {}, {}, value } );
	}

	void inline_asm::write( context& renderer ) const
	{
		auto& output = renderer.output();
		std::size_t outputs = 0;
		std::size_t narrow = 0;
		std::size_t narrow_outputs = 0;
		for ( const auto& item : pieces_ )
		{
			const bool operand
			    = item.kind == piece_kind::output || item.kind == piece_kind::input;
			outputs += item.kind == piece_kind::output ? 1 : 0;
			narrow += operand && item.type == ir::width::b8 ? 1 : 0;
			narrow_outputs
			    += item.kind == piece_kind::output && item.type == ir::width::b8 ? 1
			                                                                     : 0;
		}
		if ( narrow_outputs != 0 )
		{
			output += "{ unsigned short ";
			for ( std::size_t index = 0; index < narrow_outputs; ++index )
			{
				output += index == 0 ? "" : ", ";
				temporary( renderer, index );
			}
			output += "; ";
		}
		// Operand numbers and `.b8` registers in piece order.
		std::vector<std::size_t> numbers( pieces_.size() );
		std::vector<std::size_t> registers( pieces_.size() );
		std::size_t next_output = 0;
		std::size_t next_input = outputs;
		std::size_t next_register = 0;
		for ( std::size_t index = 0; index < pieces_.size(); ++index )
		{
			const auto& item = pieces_[ index ];
			if ( item.kind == piece_kind::output )
			{
				numbers[ index ] = next_output++;
			}
			else if ( item.kind == piece_kind::input )
			{
				numbers[ index ] = next_input++;
			}
			if ( ( item.kind == piece_kind::output || item.kind == piece_kind::input )
			    && item.type == ir::width::b8 )
			{
				registers[ index ] = next_register++;
			}
		}
		output += "asm volatile(\"";
		if ( narrow != 0 )
		{
			output += "{\\n\\t.reg .b8 %%km<";
			output += decimal( narrow );
			output += ">;\\n\\t";
			for ( std::size_t index = 0; index < pieces_.size(); ++index )
			{
				if ( pieces_[ index ].kind == piece_kind::input
				    && pieces_[ index ].type == ir::width::b8 )
				{
					output += "cvt.u8.u16 %%km";
					output += decimal( registers[ index ] );
					output += ", %";
					output += decimal( numbers[ index ] );
					output += ";\\n\\t";
				}
			}
		}
		output += opcode_;
		for ( std::size_t index = 0; index < pieces_.size(); ++index )
		{
			const auto& item = pieces_[ index ];
			switch ( item.kind )
			{
			case piece_kind::text:
				output += item.text;
				break;
			case piece_kind::immediate:
				output += decimal( item.value );
				break;
			default:
				if ( item.type == ir::width::b8 )
				{
					output += "%%km";
					output += decimal( registers[ index ] );
				}
				else
				{
					output += '%';
					output += decimal( numbers[ index ] );
				}
				break;
			}
		}
		output += ';';
		if ( narrow != 0 )
		{
			for ( std::size_t index = 0; index < pieces_.size(); ++index )
			{
				if ( pieces_[ index ].kind == piece_kind::output
				    && pieces_[ index ].type == ir::width::b8 )
				{
					output += "\\n\\tcvt.u16.u8 %";
					output += decimal( numbers[ index ] );
					output += ", %%km";
					output += decimal( registers[ index ] );
					output += ';';
				}
			}
			output += "\\n\\t}";
		}
		output += "\" :";
		bool first = true;
		std::size_t temporary_index = 0;
		for ( const auto& item : pieces_ )
		{
			if ( item.kind != piece_kind::output )
			{
				continue;
			}
			output += first ? " \"=" : ", \"=";
			first = false;
			output += constraint( item.type );
			output += "\"(";
			if ( item.type == ir::width::b8 )
			{
				temporary( renderer, temporary_index++ );
			}
			else
			{
				renderer.name( 'r', item.value );
			}
			output += ')';
		}
		output += " :";
		first = true;
		for ( const auto& item : pieces_ )
		{
			if ( item.kind != piece_kind::input )
			{
				continue;
			}
			output += first ? " \"" : ", \"";
			first = false;
			output += constraint( item.type );
			output += "\"(";
			const ir::expression_id value{ static_cast<std::uint32_t>( item.value ) };
			if ( item.type == ir::width::b8 )
			{
				output += "static_cast<unsigned short>(";
				renderer.argument( value );
				output += ')';
			}
			else
			{
				renderer.expression( value );
			}
			output += ')';
		}
		output += " : \"memory\")";
		if ( narrow_outputs != 0 )
		{
			temporary_index = 0;
			for ( const auto& item : pieces_ )
			{
				if ( item.kind == piece_kind::output && item.type == ir::width::b8 )
				{
					output += "; ";
					renderer.name( 'r', item.value );
					output += " = static_cast<std::uint8_t>(";
					temporary( renderer, temporary_index++ );
					output += ')';
				}
			}
			output += "; }";
		}
	}

	std::string_view integer_element_type( ir::multimem_element element )
	{
		switch ( element )
		{
		case ir::multimem_element::b32:
		case ir::multimem_element::u32:
			return "std::uint32_t";
		case ir::multimem_element::b64:
		case ir::multimem_element::u64:
			return "std::uint64_t";
		case ir::multimem_element::s32:
			return "std::int32_t";
		case ir::multimem_element::s64:
			return "std::int64_t";
		default:
			return {};
		}
	}

	std::string_view reduction_tag( ir::multimem_reduction reduction )
	{
		switch ( reduction )
		{
		case ir::multimem_reduction::add:
			return "cuda::ptx::op_add, ";
		case ir::multimem_reduction::minimum:
			return "cuda::ptx::op_min, ";
		case ir::multimem_reduction::maximum:
			return "cuda::ptx::op_max, ";
		case ir::multimem_reduction::increment:
			return "cuda::ptx::op_inc, ";
		case ir::multimem_reduction::decrement:
			return "cuda::ptx::op_dec, ";
		case ir::multimem_reduction::bitwise_and:
			return "cuda::ptx::op_and_op, ";
		case ir::multimem_reduction::bitwise_or:
			return "cuda::ptx::op_or_op, ";
		case ir::multimem_reduction::bitwise_xor:
			return "cuda::ptx::op_xor_op, ";
		case ir::multimem_reduction::exchange:
			return "cuda::ptx::op_exch, ";
		case ir::multimem_reduction::compare_exchange:
			return "cuda::ptx::op_cas, ";
		case ir::multimem_reduction::none:
			break;
		}
		return {};
	}

	void signed_value( context& renderer, ir::expression_id value, ir::width type )
	{
		renderer.require_helper( write_signed_view, type );
		auto& output = renderer.output();
		output += renderer.prefix();
		output += type == ir::width::b64 ? "signed64(" : "signed32(";
		renderer.argument( value );
		output += ')';
	}

	void emit( context& renderer, const ir::multimem_access& operation )
	{
		if ( has_wrapper( operation ) )
		{
			write_wrapper( renderer, operation );
			return;
		}
		inline_asm instruction( operation.opcode );
		const auto group = [ & ]( auto&& element, std::size_t count )
		{
			if ( operation.vector )
			{
				instruction.text( "{" );
			}
			for ( std::size_t index = 0; index < count; ++index )
			{
				if ( index != 0 )
				{
					instruction.text( ", " );
				}
				element( index );
			}
			if ( operation.vector )
			{
				instruction.text( "}" );
			}
		};
		const auto address = [ & ]
		{
			instruction.text( "[" );
			instruction.input(
			    operation.address, renderer.at( operation.address ).type );
			instruction.text( "]" );
		};
		if ( operation.operation == ir::multimem_operation::load_reduce )
		{
			instruction.text( " " );
			group(
			    [ & ]( std::size_t index )
			    {
				    const auto variable = operation.results[ index ].index;
				    instruction.output(
				        variable, renderer.kernel().variables[ variable ] );
			    },
			    operation.results.size() );
			instruction.text( ", " );
			address();
		}
		else
		{
			instruction.text( " " );
			address();
			instruction.text( ", " );
			group(
			    [ & ]( std::size_t index )
			    {
				    const auto value = operation.values[ index ];
				    instruction.input( value, renderer.at( value ).type );
			    },
			    operation.values.size() );
		}
		instruction.write( renderer );
	}

	void emit( context& renderer, const ir::multimem_bulk& operation )
	{
		inline_asm instruction( operation.opcode );
		instruction.text( " [" );
		instruction.input(
		    operation.destination, renderer.at( operation.destination ).type );
		instruction.text( "], [" );
		instruction.input( operation.source, renderer.at( operation.source ).type );
		instruction.text( "], " );
		instruction.input( operation.size, ir::width::b32 );
		if ( operation.byte_mask )
		{
			instruction.text( ", " );
			instruction.input( *operation.byte_mask, ir::width::b16 );
		}
		instruction.write( renderer );
	}
}
