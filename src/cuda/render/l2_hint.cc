// Recreated from the PTX ISA 9.5 documentation; applypriority.async.bulk{.tensor} is not
// executed on hardware (requires sm_107f).
#include "memory.hh"
#include "nodes.hh"

#include <cstddef>
#include <string>
#include <string_view>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view space_name( ir::address_space space )
		{
			return space == ir::address_space::global ? ".global" : "";
		}

		void operand( context& renderer, std::string_view constraint,
		    ir::expression_id value, ir::width type )
		{
			auto& output = renderer.output();
			output += '"';
			output += constraint;
			output += "\"(";
			renderer.cast( value, type );
			output += ')';
		}
	}

	// cuda::discard_memory loops over cache lines instead of issuing a single discard.
	void emit( context& renderer, const ir::discard_cache& operation )
	{
		auto& output = renderer.output();
		output += "asm volatile(\"discard";
		output += space_name( operation.space );
		output += ".L2 [%0], 128;\" : : ";
		operand( renderer, "l", operation.address, ir::width::b64 );
		output += " : \"memory\")";
	}

	// cuda::ptx::applypriority_async_bulk_L2_evict_normal spells the .global form and
	// converts its generic argument back to the global window; the generic form is asm.
	void emit( context& renderer, const ir::bulk_apply_priority& operation )
	{
		auto& output = renderer.output();
		if ( operation.space == ir::address_space::global )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			output += "cuda::ptx::applypriority_async_bulk_L2_evict_normal("
			          "__cvta_global_to_generic(";
			renderer.argument( operation.address );
			output += "), ";
			renderer.cast( operation.size, ir::width::b32 );
			output += ')';
			return;
		}
		output += "asm volatile(\"applypriority.async.bulk.bulk_group.L2::evict_normal "
		          "[%0], %1;\" : : ";
		operand( renderer, "l", operation.address, ir::width::b64 );
		output += ", ";
		operand( renderer, "r", operation.size, ir::width::b32 );
		output += " : \"memory\")";
	}

	// PTX accepts 8-bit size overrides in the low byte of .b16 operands.
	void emit( context& renderer, const ir::tensor_apply_priority& operation )
	{
		constexpr std::string_view mode_names[]{ "", ".tile", ".tile::gather4",
		    ".tile::scatter4", ".im2col", ".im2col::w", ".im2col::w::128",
		    ".im2col_no_offs", ".im2col_no_offs::w" };
		auto& output = renderer.output();
		const auto& tensor = operation.tensor;
		unsigned next = 1;
		const auto list = [ & ]( unsigned count )
		{
			output += '{';
			for ( unsigned index = 0; index < count; ++index )
			{
				output += index == 0 ? "%" : ", %";
				output += std::to_string( next++ );
			}
			output += '}';
		};
		output += "asm volatile(\"applypriority.async.bulk.tensor.";
		output += std::to_string( tensor.dimensions );
		output += 'd';
		output += space_name( operation.space );
		output += ".bulk_group";
		output += mode_names[ static_cast<std::size_t>( operation.mode ) ];
		output += ".L2::evict_normal";
		output += operation.global_address ? ".override::global_address" : "";
		output += operation.attribute == ir::tensor_attribute_override::global_dim
		    ? ".override::global_dim"
		    : operation.attribute == ir::tensor_attribute_override::global_dim_stride
		    ? ".override::global_dim_stride"
		    : "";
		output += " [%0, ";
		if ( operation.global_address )
		{
			output += '%';
			output += std::to_string( next++ );
			output += ", ";
		}
		if ( operation.attribute != ir::tensor_attribute_override::none )
		{
			list( operation.size_count );
			output += ", ";
		}
		if ( operation.upper_strides )
		{
			list( operation.stride_count );
			output += ", %";
			output += std::to_string( next++ );
			output += ", ";
		}
		list( tensor.count );
		output += ']';
		if ( operation.offsets.count != 0 )
		{
			output += ", ";
			list( operation.offsets.count );
		}
		output += ";\" : : ";
		operand( renderer, "l", tensor.map, ir::width::b64 );
		const auto bind
		    = [ & ]( std::string_view constraint, ir::expression_id value, ir::width type )
		{
			output += ", ";
			operand( renderer, constraint, value, type );
		};
		if ( operation.global_address )
		{
			bind( "l", *operation.global_address, ir::width::b64 );
		}
		for ( unsigned index = 0; index < operation.size_count; ++index )
		{
			bind( "h", operation.sizes[ index ], ir::width::b16 );
		}
		if ( operation.upper_strides )
		{
			for ( unsigned index = 0; index < operation.stride_count; ++index )
			{
				bind( "r", operation.lower_strides[ index ], ir::width::b32 );
			}
			bind( "h", *operation.upper_strides, ir::width::b16 );
		}
		for ( unsigned index = 0; index < tensor.count; ++index )
		{
			bind( "r", tensor.values[ index ], ir::width::b32 );
		}
		for ( unsigned index = 0; index < operation.offsets.count; ++index )
		{
			bind( "h", operation.offsets.values[ index ], ir::width::b16 );
		}
		output += " : \"memory\")";
	}
}
