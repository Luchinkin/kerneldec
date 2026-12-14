#include "decode.hh"

#include "decode/families.hh"

#include <array>

namespace kerneldec::ptx
{
	namespace decode
	{
		mnemonic::mnemonic( const token& opcode, context& input )
		    : opcode_( opcode )
		    , input_( input )
		    , position_( opcode.text.find( '.' ) )
		{
		}

		std::string_view mnemonic::base() const
		{
			return opcode_.text.substr( 0, opcode_.text.find( '.' ) );
		}

		bool mnemonic::empty() const
		{
			return position_ == std::string_view::npos;
		}

		token mnemonic::modifier() const
		{
			const auto end = opcode_.text.find( '.', position_ + 1 );
			const auto length
			    = ( end == std::string_view::npos ? opcode_.text.size() : end )
			    - position_;
			return { token_kind::identifier,
			    opcode_.text.substr( position_ + 1, length - 1 ),
			    { opcode_.span.offset + position_, length } };
		}

		bool mnemonic::consume( std::string_view name )
		{
			if ( empty() || modifier().text != name )
			{
				return false;
			}
			advance();
			return true;
		}

		bool mnemonic::type( scalar_type& result, std::string_view what )
		{
			if ( empty() )
			{
				return missing( what );
			}
			const auto value = modifier();
			if ( const auto parsed = parse_scalar_type( value.text ) )
			{
				advance();
				result = *parsed;
				return true;
			}
			const auto text = value.text;
			if ( ( text.size() > 1
			         && std::string_view( "busf" ).contains( text.front() )
			         && text[ 1 ] >= '0' && text[ 1 ] <= '9' )
			    || text.starts_with( "bf" ) || text.starts_with( "tf" )
			    || text.starts_with( "pred" ) )
			{
				return input_.fail(
				    value.span, "unknown type '." + std::string( text ) + "'" );
			}
			return unsupported();
		}

		bool mnemonic::finish()
		{
			return empty() || unsupported();
		}

		bool mnemonic::missing( std::string_view what )
		{
			return input_.fail( opcode_.span,
			    "expected " + std::string( what ) + " in '"
			        + std::string( opcode_.text ) + "'" );
		}

		bool mnemonic::unsupported()
		{
			const auto value = modifier();
			return input_.fail( value.span,
			    "unsupported modifier '." + std::string( value.text ) + "'" );
		}

		bool mnemonic::required( std::string_view what )
		{
			if ( empty() || parse_scalar_type( modifier().text ) )
			{
				return missing( what );
			}
			return unsupported();
		}

		void mnemonic::advance()
		{
			position_ = opcode_.text.find( '.', position_ + 1 );
		}
	}

	bool decode_instruction(
	    const token& opcode, decode::context& input, instruction_operation& result )
	{
		struct family_entry
		{
			std::string_view base;
			decode::family_decoder decoder;
		};
		constexpr std::array families{ family_entry{ "ld", decode::decode_memory },
		    family_entry{ "cp", decode::decode_async_copy },
		    family_entry{ "ldu", decode::decode_memory },
		    family_entry{ "prefetch", decode::decode_cache },
		    family_entry{ "prefetchu", decode::decode_cache },
		    family_entry{ "applypriority", decode::decode_cache },
		    family_entry{ "createpolicy", decode::decode_cache },
		    family_entry{ "mbarrier", decode::decode_mbarrier },
		    family_entry{ "tensormap", decode::decode_tensormap },
		    family_entry{ "st", decode::decode_memory },
		    family_entry{ "cvta", decode::decode_memory },
		    family_entry{ "isspacep", decode::decode_memory },
		    family_entry{ "mov", decode::decode_move },
		    family_entry{ "add", decode::decode_arithmetic },
		    family_entry{ "sub", decode::decode_arithmetic },
		    family_entry{ "mul", decode::decode_arithmetic },
		    family_entry{ "mad", decode::decode_arithmetic },
		    family_entry{ "min", decode::decode_arithmetic },
		    family_entry{ "max", decode::decode_arithmetic },
		    family_entry{ "neg", decode::decode_arithmetic },
		    family_entry{ "abs", decode::decode_arithmetic },
		    family_entry{ "and", decode::decode_logic },
		    family_entry{ "or", decode::decode_logic },
		    family_entry{ "xor", decode::decode_logic },
		    family_entry{ "not", decode::decode_logic },
		    family_entry{ "shl", decode::decode_logic },
		    family_entry{ "shr", decode::decode_logic },
		    family_entry{ "lop3", decode::decode_logic },
		    family_entry{ "shf", decode::decode_funnel },
		    family_entry{ "setp", decode::decode_compare },
		    family_entry{ "selp", decode::decode_compare },
		    family_entry{ "set", decode::decode_compare },
		    family_entry{ "slct", decode::decode_compare },
		    family_entry{ "cvt", decode::decode_convert },
		    family_entry{ "bra", decode::decode_control },
		    family_entry{ "ret", decode::decode_control },
		    family_entry{ "brx", decode::decode_control },
		    family_entry{ "atom", decode::decode_atomic },
		    family_entry{ "red", decode::decode_atomic },
		    family_entry{ "popc", decode::decode_bits },
		    family_entry{ "clz", decode::decode_bits },
		    family_entry{ "bfind", decode::decode_bits },
		    family_entry{ "brev", decode::decode_bits },
		    family_entry{ "cnot", decode::decode_bits },
		    family_entry{ "bfe", decode::decode_bits },
		    family_entry{ "bfi", decode::decode_bits },
		    family_entry{ "prmt", decode::decode_bits },
		    family_entry{ "fns", decode::decode_bits },
		    family_entry{ "szext", decode::decode_bits },
		    family_entry{ "bmsk", decode::decode_bits },
		    family_entry{ "div", decode::decode_arithmetic },
		    family_entry{ "rem", decode::decode_arithmetic },
		    family_entry{ "mul24", decode::decode_arithmetic },
		    family_entry{ "mad24", decode::decode_arithmetic },
		    family_entry{ "sad", decode::decode_arithmetic },
		    family_entry{ "clmad", decode::decode_arithmetic },
		    family_entry{ "addc", decode::decode_arithmetic },
		    family_entry{ "subc", decode::decode_arithmetic },
		    family_entry{ "madc", decode::decode_arithmetic },
		    family_entry{ "dp4a", decode::decode_arithmetic },
		    family_entry{ "dp2a", decode::decode_arithmetic },
		    family_entry{ "bar", decode::decode_warp },
		    family_entry{ "barrier", decode::decode_warp },
		    family_entry{ "membar", decode::decode_warp },
		    family_entry{ "fence", decode::decode_warp },
		    family_entry{ "exit", decode::decode_warp },
		    family_entry{ "trap", decode::decode_warp },
		    family_entry{ "brkpt", decode::decode_warp },
		    family_entry{ "nanosleep", decode::decode_warp },
		    family_entry{ "shfl", decode::decode_warp },
		    family_entry{ "vote", decode::decode_warp },
		    family_entry{ "activemask", decode::decode_warp },
		    family_entry{ "redux", decode::decode_warp },
		    family_entry{ "match", decode::decode_warp },
		    family_entry{ "elect", decode::decode_warp },
		    family_entry{ "griddepcontrol", decode::decode_warp },
		    family_entry{ "pmevent", decode::decode_warp },
		    family_entry{ "setmaxnreg", decode::decode_warp },
		    family_entry{ "tex", decode::decode_texture },
		    family_entry{ "tld4", decode::decode_texture },
		    family_entry{ "txq", decode::decode_texture },
		    family_entry{ "istypep", decode::decode_texture },
		    family_entry{ "suld", decode::decode_surface },
		    family_entry{ "sust", decode::decode_surface },
		    family_entry{ "suq", decode::decode_surface },
		    family_entry{ "sured", decode::decode_surface },
		    family_entry{ "fma", decode::decode_float_arithmetic },
		    family_entry{ "rcp", decode::decode_float_arithmetic },
		    family_entry{ "sqrt", decode::decode_float_arithmetic },
		    family_entry{ "rsqrt", decode::decode_float_arithmetic },
		    family_entry{ "sin", decode::decode_float_arithmetic },
		    family_entry{ "cos", decode::decode_float_arithmetic },
		    family_entry{ "lg2", decode::decode_float_arithmetic },
		    family_entry{ "ex2", decode::decode_float_arithmetic },
		    family_entry{ "tanh", decode::decode_float_arithmetic },
		    family_entry{ "copysign", decode::decode_float_arithmetic },
		    family_entry{ "testp", decode::decode_float_arithmetic },
		    family_entry{ "vadd", decode::decode_video },
		    family_entry{ "vsub", decode::decode_video },
		    family_entry{ "vabsdiff", decode::decode_video },
		    family_entry{ "vmin", decode::decode_video },
		    family_entry{ "vmax", decode::decode_video },
		    family_entry{ "vshl", decode::decode_video },
		    family_entry{ "vshr", decode::decode_video },
		    family_entry{ "vmad", decode::decode_video },
		    family_entry{ "vset", decode::decode_video },
		    family_entry{ "vadd2", decode::decode_video },
		    family_entry{ "vsub2", decode::decode_video },
		    family_entry{ "vavrg2", decode::decode_video },
		    family_entry{ "vabsdiff2", decode::decode_video },
		    family_entry{ "vmin2", decode::decode_video },
		    family_entry{ "vmax2", decode::decode_video },
		    family_entry{ "vset2", decode::decode_video },
		    family_entry{ "vadd4", decode::decode_video },
		    family_entry{ "vsub4", decode::decode_video },
		    family_entry{ "vavrg4", decode::decode_video },
		    family_entry{ "vabsdiff4", decode::decode_video },
		    family_entry{ "vmin4", decode::decode_video },
		    family_entry{ "vmax4", decode::decode_video },
		    family_entry{ "vset4", decode::decode_video },
		    family_entry{ "alloca", decode::decode_stack },
		    family_entry{ "stacksave", decode::decode_stack },
		    family_entry{ "stackrestore", decode::decode_stack },
		    family_entry{ "discard", decode::decode_l2_hint },
		    family_entry{ "trace", decode::decode_trace },
		    family_entry{ "spcompress", decode::decode_sparse },
		    family_entry{ "spdecompress", decode::decode_sparse },
		    family_entry{ "clusterlaunchcontrol", decode::decode_launch_control },
		    family_entry{ "mma", decode::decode_matrix },
		    family_entry{ "ldmatrix", decode::decode_matrix },
		    family_entry{ "stmatrix", decode::decode_matrix },
		    family_entry{ "movmatrix", decode::decode_matrix },
		    family_entry{ "wmma", decode::decode_matrix },
		    family_entry{ "wgmma", decode::decode_wgmma },
		    family_entry{ "tcgen05", decode::decode_tcgen05 },
		    family_entry{ "call", decode::decode_call },
		    family_entry{ "multimem", decode::decode_multimem },
		    family_entry{ "fabric", decode::decode_fabric } };
		if ( opcode.text.starts_with( '.' ) )
		{
			return input.fail( opcode.span, "unsupported instruction or modifiers" );
		}
		decode::mnemonic modifiers( opcode, input );
		if ( opcode.text.starts_with( "cvt.pack." ) )
		{
			return decode::decode_pack( modifiers, input, result );
		}
		if ( opcode.text.starts_with( "mbarrier.check_layout." ) )
		{
			return decode::decode_warp( modifiers, input, result );
		}
		if ( decode::is_hardware_approximation( opcode.text ) )
		{
			return decode::decode_hardware_approximation( modifiers, input, result );
		}
		if ( decode::is_legacy_instruction( opcode.text ) )
		{
			return decode::decode_legacy( modifiers, input, result );
		}
		if ( decode::is_bulk_apply_priority( opcode.text ) )
		{
			return decode::decode_l2_hint( modifiers, input, result );
		}
		if ( decode::is_cluster_instruction( opcode.text ) )
		{
			return decode::decode_cluster( modifiers, input, result );
		}
		const auto base = modifiers.base();
		for ( const auto& family : families )
		{
			if ( base == family.base )
			{
				return family.decoder( modifiers, input, result );
			}
		}
		return input.fail( { opcode.span.offset, base.size() },
		    "unsupported instruction '" + std::string( base ) + "'" );
	}
}
