// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100+,
// sm_107f for the tensor forms, and CUDA Fabric Transport logical endpoints).
#include "memory.hh"
#include "multimem.hh"
#include "nodes.hh"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::cuda::render
{
	namespace
	{
		void write_array_helpers( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T, int count>\nusing ";
			output += prefix;
			output += "fabric_array = T[count];\n";
		}

		// The C++ pointee type whose libcu++ overload spells the element type: unsigned for
		// the bit-size types, which only the bitwise, exchange and compare-and-swap
		// operations take.
		std::string_view element_type( ir::multimem_element element )
		{
			switch ( element )
			{
			case ir::multimem_element::b128:
				return "uint4";
			case ir::multimem_element::f16:
				return "__half";
			case ir::multimem_element::bf16:
				return "__nv_bfloat16";
			case ir::multimem_element::f16x2:
				return "__half2";
			case ir::multimem_element::bf16x2:
				return "__nv_bfloat162";
			case ir::multimem_element::f32:
				return "float";
			case ir::multimem_element::f64:
				return "double";
			default:
				return integer_element_type( element );
			}
		}

		// libcu++ has no try_red tensor wrapper, no .L2::cache_hint wrapper of the
		// non-tensor try_get/try_put/try_red, no tensor wrapper without `.tile` or with
		// `.b8` size overrides, and no try_pullred wrapper of .acc::f16 or the fp8 types.
		bool has_wrapper( context& renderer, const ir::fabric_transfer& operation )
		{
			const auto& qualifiers = operation.qualifiers;
			if ( operation.tensor )
			{
				if ( qualifiers.operation == ir::fabric_operation::reduce
				    || !qualifiers.tile )
				{
					return false;
				}
				for ( const auto size : operation.tensor->sizes )
				{
					if ( renderer.at( size ).type == ir::width::b8 )
					{
						return false;
					}
				}
				return true;
			}
			switch ( qualifiers.operation )
			{
			case ir::fabric_operation::get:
			case ir::fabric_operation::put:
			case ir::fabric_operation::reduce:
				return !operation.policy;
			case ir::fabric_operation::pull_reduce:
				return qualifiers.element != ir::multimem_element::e4m3
				    && qualifiers.element != ir::multimem_element::e5m2;
			case ir::fabric_operation::atom:
				return true;
			}
			return false;
		}

		class call
		{
		public:
			explicit call( context& renderer )
			    : renderer_( renderer )
			{
			}

			void tags( std::string_view text )
			{
				renderer_.output() += text;
			}

			void value( ir::expression_id value )
			{
				renderer_.argument( value );
				renderer_.output() += ", ";
			}

			void shared( std::string_view qualifiers, std::string_view type,
			    ir::expression_id address )
			{
				space_pointer( renderer_, qualifiers, type,
				    ir::address_space::shared, address );
				renderer_.output() += ", ";
			}

			void handle( const ir::fabric_handle& handle )
			{
				value( handle.endpoint );
				value( handle.offset );
				if ( handle.counter )
				{
					value( *handle.counter );
				}
			}

			void array( std::string_view type,
			    const std::vector<ir::expression_id>& values, bool coordinates = false )
			{
				renderer_.require_helper( write_array_helpers, ir::width::b1 );
				auto& output = renderer_.output();
				output += renderer_.prefix();
				output += "fabric_array<";
				output += type;
				output += ", ";
				output += decimal( values.size() );
				output += ">{";
				for ( std::size_t index = 0; index < values.size(); ++index )
				{
					output += index == 0 ? "" : ", ";
					if ( coordinates )
					{
						signed_value(
						    renderer_, values[ index ], ir::width::b32 );
						continue;
					}
					output += "static_cast<";
					output += type;
					output += ">(";
					renderer_.argument( values[ index ] );
					output += ')';
				}
				output += "}, ";
			}

			void tensor( const ir::fabric_transfer& operation )
			{
				const auto& tensor = *operation.tensor;
				auto& output = renderer_.output();
				output += "reinterpret_cast<const void*>(";
				renderer_.argument( tensor.map );
				output += "), ";
				handle( operation.handle );
				if ( !tensor.sizes.empty() )
				{
					array( "std::uint16_t", tensor.sizes );
				}
				if ( !tensor.lower_strides.empty() )
				{
					array( "std::uint32_t", tensor.lower_strides );
				}
				if ( tensor.upper_stride )
				{
					output += "static_cast<std::uint16_t>(";
					renderer_.argument( *tensor.upper_stride );
					output += "), ";
				}
				array( "std::int32_t", tensor.coordinates, true );
			}

			void finish( const ir::fabric_transfer& operation )
			{
				auto& output = renderer_.output();
				space_pointer( renderer_, "", "std::uint64_t",
				    ir::address_space::shared, operation.barrier );
				if ( operation.byte_mask )
				{
					output += ", ";
					renderer_.argument( *operation.byte_mask );
				}
				if ( operation.policy )
				{
					output += ", ";
					renderer_.argument( *operation.policy );
				}
				output += ')';
			}

		private:
			context& renderer_;
		};

		constexpr std::string_view transfer_tags
		    = "cuda::ptx::space_shared, cuda::ptx::sem_relaxed, cuda::ptx::scope_sys, ";

		void write_wrapper( context& renderer, const ir::fabric_transfer& operation )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			auto& output = renderer.output();
			const auto& qualifiers = operation.qualifiers;
			call arguments( renderer );
			output += "cuda::ptx::fabric_";
			switch ( qualifiers.operation )
			{
			case ir::fabric_operation::get:
				output += "try_get";
				if ( operation.tensor )
				{
					output += "_tensor";
					output
					    += operation.tensor->sizes.empty() ? "" : "_override";
					output += operation.policy ? "_L2_cache_hint" : "";
				}
				output += '(';
				arguments.tags( transfer_tags );
				arguments.shared( "", "void", operation.shared );
				if ( operation.tensor )
				{
					arguments.tensor( operation );
				}
				else
				{
					arguments.handle( operation.handle );
					arguments.value( *operation.size );
				}
				break;
			case ir::fabric_operation::put:
				output += "try_put";
				output += operation.tensor ? "_tensor" : "";
				output += qualifiers.multimem ? "_multimem" : "";
				output += operation.byte_mask ? "_cp_mask" : "";
				output += qualifiers.counted ? "_counted" : "";
				if ( operation.tensor )
				{
					output
					    += operation.tensor->sizes.empty() ? "" : "_override";
					output += operation.policy ? "_L2_cache_hint" : "";
				}
				output += '(';
				arguments.tags( transfer_tags );
				if ( operation.tensor )
				{
					arguments.tensor( operation );
				}
				else
				{
					arguments.handle( operation.handle );
				}
				arguments.shared( "const ", "void", operation.shared );
				arguments.value( *operation.size );
				break;
			case ir::fabric_operation::reduce:
				output += "try_red";
				output += qualifiers.multimem ? "_multimem" : "";
				output += qualifiers.counted ? "_counted" : "";
				output += '(';
				arguments.tags( reduction_tag( qualifiers.reduction ) );
				arguments.tags( transfer_tags );
				arguments.handle( operation.handle );
				arguments.shared( "const ", element_type( qualifiers.element ),
				    operation.shared );
				arguments.value( *operation.size );
				break;
			case ir::fabric_operation::pull_reduce:
				output += "try_pullred";
				output += qualifiers.accumulate_f32 ? "_acc_f32(" : "(";
				arguments.tags( reduction_tag( qualifiers.reduction ) );
				arguments.tags( "cuda::ptx::sem_relaxed, cuda::ptx::scope_sys, "
				                "cuda::ptx::space_shared, " );
				arguments.shared(
				    "", element_type( qualifiers.element ), operation.shared );
				arguments.handle( operation.handle );
				arguments.value( *operation.size );
				break;
			case ir::fabric_operation::atom:
				output += "try_atom";
				output += operation.policy ? "_L2_cache_hint(" : "(";
				arguments.tags( transfer_tags );
				arguments.tags( reduction_tag( qualifiers.reduction ) );
				arguments.handle( operation.handle );
				arguments.shared(
				    "", element_type( qualifiers.element ), operation.shared );
				arguments.shared( "const ", element_type( qualifiers.element ),
				    *operation.atom_source );
				break;
			}
			arguments.finish( operation );
		}

		void handle_asm( inline_asm& instruction, const ir::fabric_handle& handle )
		{
			instruction.input( handle.endpoint, ir::width::b32 );
			instruction.text( ", " );
			instruction.input( handle.offset, ir::width::b64 );
			if ( handle.counter )
			{
				instruction.text( ", " );
				instruction.input( *handle.counter, ir::width::b64 );
			}
		}

		void vector_asm( inline_asm& instruction, context& renderer,
		    const std::vector<ir::expression_id>& values )
		{
			instruction.text( "{" );
			for ( std::size_t index = 0; index < values.size(); ++index )
			{
				instruction.text( index == 0 ? "" : ", " );
				instruction.input(
				    values[ index ], renderer.at( values[ index ] ).type );
			}
			instruction.text( "}" );
		}

		void shared_asm(
		    inline_asm& instruction, context& renderer, ir::expression_id address )
		{
			instruction.text( "[" );
			instruction.input( address, renderer.at( address ).type );
			instruction.text( "]" );
		}

		void handle_operand_asm( inline_asm& instruction, context& renderer,
		    const ir::fabric_transfer& operation )
		{
			instruction.text( "[" );
			if ( operation.tensor )
			{
				const auto& tensor = *operation.tensor;
				instruction.input( tensor.map, ir::width::b64 );
				instruction.text( ", " );
				handle_asm( instruction, operation.handle );
				instruction.text( ", " );
				if ( !tensor.sizes.empty() )
				{
					vector_asm( instruction, renderer, tensor.sizes );
					instruction.text( ", " );
				}
				if ( !tensor.lower_strides.empty() )
				{
					vector_asm( instruction, renderer, tensor.lower_strides );
					instruction.text( ", " );
				}
				if ( tensor.upper_stride )
				{
					instruction.input( *tensor.upper_stride, ir::width::b16 );
					instruction.text( ", " );
				}
				vector_asm( instruction, renderer, tensor.coordinates );
			}
			else
			{
				handle_asm( instruction, operation.handle );
			}
			instruction.text( "]" );
		}

		void write_asm( context& renderer, const ir::fabric_transfer& operation )
		{
			inline_asm instruction( operation.opcode );
			instruction.text( " " );
			switch ( operation.qualifiers.operation )
			{
			case ir::fabric_operation::get:
			case ir::fabric_operation::pull_reduce:
				shared_asm( instruction, renderer, operation.shared );
				instruction.text( ", " );
				handle_operand_asm( instruction, renderer, operation );
				break;
			case ir::fabric_operation::atom:
				handle_operand_asm( instruction, renderer, operation );
				instruction.text( ", " );
				shared_asm( instruction, renderer, operation.shared );
				instruction.text( ", " );
				shared_asm( instruction, renderer, *operation.atom_source );
				break;
			case ir::fabric_operation::put:
			case ir::fabric_operation::reduce:
				handle_operand_asm( instruction, renderer, operation );
				instruction.text( ", " );
				shared_asm( instruction, renderer, operation.shared );
				break;
			}
			if ( operation.size )
			{
				instruction.text( ", " );
				instruction.input( *operation.size, ir::width::b32 );
			}
			instruction.text( ", " );
			shared_asm( instruction, renderer, operation.barrier );
			if ( operation.byte_mask )
			{
				instruction.text( ", " );
				instruction.input( *operation.byte_mask, ir::width::b16 );
			}
			if ( operation.policy )
			{
				instruction.text( ", " );
				instruction.input( *operation.policy, ir::width::b64 );
			}
			if ( operation.member_mask )
			{
				instruction.text( ", " );
				instruction.immediate( *operation.member_mask );
			}
			instruction.write( renderer );
		}
	}

	void emit( context& renderer, const ir::fabric_transfer& operation )
	{
		if ( has_wrapper( renderer, operation ) )
		{
			write_wrapper( renderer, operation );
			return;
		}
		write_asm( renderer, operation );
	}

	void emit( context& renderer, const ir::fabric_submit& operation )
	{
		renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
		switch ( operation.submission )
		{
		case ir::fabric_submission::all:
			renderer.output() += "cuda::ptx::fabric_submit()";
			break;
		case ir::fabric_submission::fetching:
			renderer.output() += "cuda::ptx::fabric_submit_op_restrict_fetching()";
			break;
		case ir::fabric_submission::commit_group:
			renderer.output() += "cuda::ptx::fabric_submit_commit_group()";
			break;
		}
	}

	// libcu++ omits the deprecated .sync_restrict::reads wrapper for PTX 9.5.
	void emit( context& renderer, const ir::fabric_wait& operation )
	{
		auto& output = renderer.output();
		if ( operation.reads )
		{
			output += "asm volatile(\"fabric.wait.sync_restrict::reads;\" : : : "
			          "\"memory\")";
			return;
		}
		renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
		output += "cuda::ptx::fabric_wait(cuda::ptx::n32_t<";
		output += decimal( operation.pending );
		output += ">{})";
	}
}
