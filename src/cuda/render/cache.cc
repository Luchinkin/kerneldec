#include "memory.hh"
#include "nodes.hh"

#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view priority_name( ir::eviction_priority priority )
		{
			switch ( priority )
			{
			case ir::eviction_priority::evict_last:
				return ".L2::evict_last";
			case ir::eviction_priority::evict_normal:
				return ".L2::evict_normal";
			case ir::eviction_priority::evict_first:
				return ".L2::evict_first";
			case ir::eviction_priority::evict_unchanged:
				return ".L2::evict_unchanged";
			}
			std::unreachable();
		}

		std::string_view level_name( ir::prefetch_level level )
		{
			switch ( level )
			{
			case ir::prefetch_level::level1:
				return ".L1";
			case ir::prefetch_level::level2:
				return ".L2";
			case ir::prefetch_level::level2_evict_last:
				return ".L2::evict_last";
			case ir::prefetch_level::level2_evict_normal:
				return ".L2::evict_normal";
			case ir::prefetch_level::level1_32_bytes:
				return ".L1::32B.valid_addr";
			case ir::prefetch_level::tensormap:
				return ".tensormap";
			}
			std::unreachable();
		}

		std::string_view space_name( ir::address_space space )
		{
			switch ( space )
			{
			case ir::address_space::global:
				return ".global";
			case ir::address_space::local:
				return ".local";
			case ir::address_space::generic:
				return "";
			case ir::address_space::constant:
				return ".const";
			case ir::address_space::param:
				return ".param";
			case ir::address_space::shared:
				break;
			}
			std::unreachable();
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

		void hint_asm( context& renderer, std::string_view instruction,
		    std::string_view space, std::string_view qualifiers, std::string_view operands,
		    ir::expression_id address )
		{
			auto& output = renderer.output();
			output += "asm volatile(\"";
			output += instruction;
			output += space;
			output += qualifiers;
			output += " [%0]";
			output += operands;
			output += ";\" : : ";
			operand( renderer, "l", address, ir::width::b64 );
			output += " : \"memory\")";
		}
	}

	// cuda::ptx prefetches convert their generic argument back to the global window;
	// cuda::ptx::prefetch_tensormap takes the generic address itself.
	void emit( context& renderer, const ir::prefetch& operation )
	{
		const bool generic_tensormap = operation.level == ir::prefetch_level::tensormap
		    && operation.space == ir::address_space::generic;
		if ( ( operation.space != ir::address_space::global || operation.uniform )
		    && !generic_tensormap )
		{
			hint_asm( renderer, operation.uniform ? "prefetchu" : "prefetch",
			    space_name( operation.space ), level_name( operation.level ), {},
			    operation.address );
			return;
		}
		renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
		auto& output = renderer.output();
		if ( generic_tensormap )
		{
			output += "cuda::ptx::prefetch_tensormap(reinterpret_cast<const void*>(";
			renderer.argument( operation.address );
			output += "))";
			return;
		}
		switch ( operation.level )
		{
		case ir::prefetch_level::level1:
			output += "cuda::ptx::prefetch_L1(";
			break;
		case ir::prefetch_level::level2:
			output += "cuda::ptx::prefetch_L2(";
			break;
		case ir::prefetch_level::level2_evict_last:
			output += "cuda::ptx::prefetch_L2_evict_last(";
			break;
		case ir::prefetch_level::level2_evict_normal:
			output += "cuda::ptx::prefetch_L2_evict_normal(";
			break;
		case ir::prefetch_level::level1_32_bytes:
			output += "cuda::ptx::prefetch_L1_32B(";
			break;
		case ir::prefetch_level::tensormap:
			std::unreachable();
		}
		output += "__cvta_global_to_generic(";
		renderer.argument( operation.address );
		output += "))";
	}

	void emit( context& renderer, const ir::apply_priority& operation )
	{
		hint_asm( renderer, "applypriority", space_name( operation.space ),
		    ".L2::evict_normal", ", 128", operation.address );
	}

	// createpolicy produces an opaque value for .L2::cache_hint accesses.
	void emit( context& renderer, const ir::create_policy& operation )
	{
		auto& output = renderer.output();
		output += "asm(\"createpolicy";
		switch ( operation.kind )
		{
		case ir::policy_kind::fractional:
			output += ".fractional";
			break;
		case ir::policy_kind::range:
			output += ".range";
			output += space_name( operation.space );
			break;
		case ir::policy_kind::convert:
			output += ".cvt.L2";
			break;
		case ir::policy_kind::fabric_range:
			output += ".range.fabric";
			break;
		}
		if ( operation.kind != ir::policy_kind::convert )
		{
			output += priority_name( operation.primary );
			if ( operation.secondary )
			{
				output += priority_name( *operation.secondary );
			}
		}
		output += ".b64 %0";
		switch ( operation.kind )
		{
		case ir::policy_kind::fractional:
			output += operation.fraction ? ", %1" : "";
			break;
		case ir::policy_kind::range:
			output += ", [%1], %2, %3";
			break;
		case ir::policy_kind::convert:
			output += ", %1";
			break;
		case ir::policy_kind::fabric_range:
			output += ", [%1, %2], %3, %4";
			break;
		}
		output += ";\" : \"=l\"(";
		renderer.name( 'r', operation.destination.index );
		output += ')';
		switch ( operation.kind )
		{
		case ir::policy_kind::fractional:
			if ( operation.fraction )
			{
				output += " : \"f\"(__uint_as_float(";
				renderer.cast( *operation.fraction, ir::width::b32 );
				output += "))";
			}
			break;
		case ir::policy_kind::range:
			output += " : ";
			operand( renderer, "l", operation.address, ir::width::b64 );
			output += ", ";
			operand( renderer, "r", operation.primary_size, ir::width::b32 );
			output += ", ";
			operand( renderer, "r", operation.total_size, ir::width::b32 );
			break;
		case ir::policy_kind::convert:
			output += " : ";
			operand( renderer, "l", operation.source, ir::width::b64 );
			break;
		case ir::policy_kind::fabric_range:
			output += " : ";
			operand( renderer, "r", operation.endpoint, ir::width::b32 );
			output += ", ";
			operand( renderer, "l", operation.address, ir::width::b64 );
			output += ", ";
			operand( renderer, "r", operation.primary_size, ir::width::b32 );
			output += ", ";
			operand( renderer, "r", operation.total_size, ir::width::b32 );
			break;
		}
		output += ')';
	}
}
