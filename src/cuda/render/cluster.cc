#include "memory.hh"
#include "nodes.hh"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		void require_ptx( context& renderer )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
		}

		std::string_view cache_name( ir::cluster_cache cache )
		{
			constexpr std::string_view names[]{
			    "", ".ca", ".cg", ".cs", ".lu", ".cv", ".wb", ".wt" };
			return names[ std::to_underlying( cache ) ];
		}

		std::string_view order_name( ir::cluster_order order )
		{
			switch ( order )
			{
			case ir::cluster_order::plain:
				return "";
			case ir::cluster_order::weak:
				return ".weak";
			case ir::cluster_order::volatile_access:
				return ".volatile";
			case ir::cluster_order::relaxed:
				return ".relaxed";
			case ir::cluster_order::acquire:
				return ".acquire";
			case ir::cluster_order::release:
				return ".release";
			case ir::cluster_order::acquire_release:
				return ".acq_rel";
			}
			std::unreachable();
		}

		std::string_view scope_name( ir::cluster_scope scope )
		{
			switch ( scope )
			{
			case ir::cluster_scope::none:
				return "";
			case ir::cluster_scope::cta:
				return ".cta";
			case ir::cluster_scope::cluster:
				return ".cluster";
			case ir::cluster_scope::gpu:
				return ".gpu";
			case ir::cluster_scope::system:
				return ".sys";
			}
			std::unreachable();
		}

		std::string_view operation_name( ir::cluster_atomic_operation operation )
		{
			constexpr std::string_view names[]{ ".and", ".or", ".xor", ".exch", ".cas",
			    ".add", ".inc", ".dec", ".min", ".max" };
			return names[ std::to_underlying( operation ) ];
		}

		std::string type_suffix( ir::cluster_type type, ir::width element )
		{
			switch ( type )
			{
			case ir::cluster_type::half_pair:
				return ".f16x2";
			case ir::cluster_type::brain_float:
				return ".bf16";
			case ir::cluster_type::brain_float_pair:
				return ".bf16x2";
			default:
				break;
			}
			constexpr char kinds[]{ 'b', 'u', 's', 'f' };
			return std::string( 1, '.' ) + kinds[ std::to_underlying( type ) ]
			    + std::to_string( ir::bit_count( element ) );
		}

		std::string_view constraint( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b64:
				return "l";
			case ir::width::b32:
				return "r";
			default:
				return "h";
			}
		}

		ir::width operand_width( ir::width type )
		{
			return type == ir::width::b8 ? ir::width::b16 : type;
		}

		void input_operand( context& renderer, ir::expression_id value )
		{
			const auto type = operand_width( renderer.at( value ).type );
			auto& output = renderer.output();
			output += '"';
			output += constraint( type );
			output += "\"(";
			renderer.cast( value, type );
			output += ')';
		}

		void output_operand( context& renderer, ir::variable_id destination )
		{
			auto& output = renderer.output();
			output += "\"=";
			output += constraint( renderer.kernel().variables[ destination.index ] );
			output += "\"(";
			renderer.name( 'r', destination.index );
			output += ')';
		}

		void operand_list( std::string& output, std::size_t first, std::size_t count )
		{
			if ( count > 1 )
			{
				output += '{';
			}
			for ( std::size_t item = 0; item < count; ++item )
			{
				if ( item != 0 )
				{
					output += ", ";
				}
				output += '%';
				output += std::to_string( first + item );
			}
			if ( count > 1 )
			{
				output += '}';
			}
		}

		// Bind the expression once, before exposing its two halves to inline asm.
		void begin_wide_store( context& renderer, ir::expression_id value )
		{
			auto& output = renderer.output();
			output += "{ const ulonglong2 ";
			output += renderer.prefix();
			output += "value = ";
			renderer.argument( value );
			output += "; asm volatile(\"{ .reg .b128 b128_value; mov.b128 b128_value, "
			          "{%1, %2}; st";
		}

		void wide_store_inputs( context& renderer )
		{
			auto& output = renderer.output();
			output += ", \"l\"(";
			output += renderer.prefix();
			output += "value.x), \"l\"(";
			output += renderer.prefix();
			output += "value.y)";
		}

		std::string_view release_name( ir::async_route route )
		{
			switch ( route )
			{
			case ir::async_route::release_gpu:
				return ".release.gpu";
			case ir::async_route::release_sys:
				return ".release.sys";
			case ir::async_route::mmio_release_sys:
				return ".mmio.release.sys";
			default:
				std::unreachable();
			}
		}

		std::string_view vector_name( std::size_t count )
		{
			return count == 2 ? ".v2" : count == 4 ? ".v4" : "";
		}

		ir::address_space window_of( ir::cluster_space space )
		{
			switch ( space )
			{
			case ir::cluster_space::global:
				return ir::address_space::global;
			case ir::cluster_space::generic:
				return ir::address_space::generic;
			case ir::cluster_space::shared:
			case ir::cluster_space::shared_cta:
				return ir::address_space::shared;
			case ir::cluster_space::shared_cluster:
				break;
			}
			std::unreachable();
		}

		std::string_view atomic_order( ir::cluster_order order )
		{
			switch ( order )
			{
			case ir::cluster_order::relaxed:
				return "__NV_ATOMIC_RELAXED";
			case ir::cluster_order::acquire:
				return "__NV_ATOMIC_ACQUIRE";
			case ir::cluster_order::release:
				return "__NV_ATOMIC_RELEASE";
			default:
				std::unreachable();
			}
		}

		void write_map_window(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const bool wide = type == ir::width::b64;
			const auto name = type_name( type );
			output += "\nstatic __device__ inline ";
			output += name;
			output += ' ';
			output += prefix;
			output += wide ? "mapa_shared_cluster_u64(" : "mapa_shared_cluster_u32(";
			output += name;
			output += " address, std::uint32_t rank)\n{\n    ";
			output += name;
			output += " value;\n    asm(\"mapa.shared::cluster.";
			output += wide ? "u64" : "u32";
			output += " %0, %1, %2;\" : \"";
			output += wide ? "=l" : "=r";
			output += "\"(value) : \"";
			output += wide ? "l" : "r";
			output += "\"(address), \"r\"(rank));\n    return value;\n}\n";
		}

		// mapa.u32 on the low 32 bits of a generic address has no CUDA API
		// (__cluster_map_shared_rank is mapa.u64).
		void write_map_generic32( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += "mapa_u32(std::uint32_t address, std::uint32_t rank)\n{\n"
			          "    std::uint32_t value;\n    asm(\"mapa.u32 %0, %1, %2;\" : "
			          "\"=r\"(value) : \"r\"(address), \"r\"(rank));\n    return "
			          "value;\n}\n";
		}

		// getctarank.u32 on a generic address and getctarank.shared::cluster.u64 have no CUDA
		// API (__cluster_query_shared_rank is getctarank.u64, cuda::ptx::getctarank
		// getctarank.shared::cluster.u32); `type` is the address width.
		void write_rank_query(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const bool wide = type == ir::width::b64;
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += wide ? "getctarank_shared_cluster_u64(std::uint64_t"
			               : "getctarank_u32(std::uint32_t";
			output += " address)\n{\n    std::uint32_t value;\n    asm(\"getctarank.";
			output += wide ? "shared::cluster.u64" : "u32";
			output += " %0, %1;\" : \"=r\"(value) : \"";
			output += wide ? "l" : "r";
			output += "\"(address));\n    return value;\n}\n";
		}

		template <bool ToGeneric>
		void write_conversion( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\nstatic __device__ inline std::uint64_t ";
			output += prefix;
			output += ToGeneric ? "cvta_shared_cluster" : "cvta_to_shared_cluster";
			output += "(std::uint64_t address)\n{\n    std::uint64_t value;\n    "
			          "asm(\"cvta.";
			output += ToGeneric ? "" : "to.";
			output
			    += "shared::cluster.u64 %0, %1;\" : \"=l\"(value) : \"l\"(address));\n"
			       "    return value;\n}\n";
		}
	}

	void emit( context& renderer, const ir::cluster_barrier& operation )
	{
		auto& output = renderer.output();
		if ( operation.aligned )
		{
			constexpr std::string_view names[]{
			    "arrive", "arrive.release", "arrive.relaxed", "wait", "wait.acquire" };
			output += "asm volatile(\"barrier.cluster.";
			output += names[ std::to_underlying( operation.operation ) ];
			output += ".aligned;\" ::: \"memory\")";
			return;
		}
		require_ptx( renderer );
		switch ( operation.operation )
		{
		case ir::cluster_barrier_operation::arrive:
			output += "cuda::ptx::barrier_cluster_arrive()";
			break;
		case ir::cluster_barrier_operation::arrive_release:
			output += "cuda::ptx::barrier_cluster_arrive(cuda::ptx::sem_release)";
			break;
		case ir::cluster_barrier_operation::arrive_relaxed:
			output += "cuda::ptx::barrier_cluster_arrive(cuda::ptx::sem_relaxed)";
			break;
		case ir::cluster_barrier_operation::wait:
			output += "cuda::ptx::barrier_cluster_wait()";
			break;
		case ir::cluster_barrier_operation::wait_acquire:
			output += "cuda::ptx::barrier_cluster_wait(cuda::ptx::sem_acquire)";
			break;
		}
	}

	void emit( context& renderer, const ir::cluster_fence& operation )
	{
		auto& output = renderer.output();
		output += "__nv_atomic_thread_fence(";
		output += operation.sequentially_consistent ? "__NV_ATOMIC_SEQ_CST"
		                                            : "__NV_ATOMIC_ACQ_REL";
		output += ", __NV_THREAD_SCOPE_CLUSTER)";
	}

	void emit( context& renderer, const ir::cluster_map& operation, ir::width type )
	{
		auto& output = renderer.output();
		if ( !operation.shared_window && type == ir::width::b64 )
		{
			output += "reinterpret_cast<std::uint64_t>(__cluster_map_shared_rank("
			          "reinterpret_cast<const void*>(";
			renderer.argument( operation.address );
			output += "), ";
			renderer.argument( operation.rank );
			output += "))";
			return;
		}
		if ( operation.shared_window )
		{
			renderer.require_helper( write_map_window, type );
			output += renderer.prefix();
			output += type == ir::width::b64 ? "mapa_shared_cluster_u64("
			                                 : "mapa_shared_cluster_u32(";
		}
		else
		{
			renderer.require_helper( write_map_generic32, type );
			output += renderer.prefix();
			output += "mapa_u32(";
		}
		renderer.argument( operation.address );
		output += ", ";
		renderer.argument( operation.rank );
		output += ')';
	}

	void emit( context& renderer, const ir::cluster_rank& operation, ir::width )
	{
		auto& output = renderer.output();
		const bool wide = operation.address_type == ir::width::b64;
		if ( !operation.shared_window && wide )
		{
			output += "static_cast<std::uint32_t>(__cluster_query_shared_rank("
			          "reinterpret_cast<const void*>(";
			renderer.argument( operation.address );
			output += ")))";
			return;
		}
		if ( operation.shared_window && !wide )
		{
			require_ptx( renderer );
			output += "cuda::ptx::getctarank(cuda::ptx::space_cluster, "
			          "__cvta_shared_to_generic(";
			renderer.argument( operation.address );
			output += "))";
			return;
		}
		renderer.require_helper( write_rank_query, operation.address_type );
		output += renderer.prefix();
		output += wide ? "getctarank_shared_cluster_u64(" : "getctarank_u32(";
		renderer.argument( operation.address );
		output += ')';
	}

	void emit( context& renderer, const ir::cluster_address_conversion& operation, ir::width )
	{
		auto& output = renderer.output();
		renderer.require_helper(
		    operation.to_generic ? write_conversion<true> : write_conversion<false>,
		    ir::width::b64 );
		output += renderer.prefix();
		output += operation.to_generic ? "cvta_shared_cluster(" : "cvta_to_shared_cluster(";
		renderer.argument( operation.address );
		output += ')';
	}

	void emit( context& renderer, const ir::cluster_space_test& operation, ir::width )
	{
		auto& output = renderer.output();
		output += "(__isClusterShared(reinterpret_cast<const void*>(";
		renderer.argument( operation.address );
		output += ")) != 0u)";
	}

	void emit( context& renderer, const ir::cluster_ordered_load& operation, ir::width type )
	{
		auto& output = renderer.output();
		output += "__nv_atomic_load_n(";
		space_pointer( renderer, "", type_name( type ), window_of( operation.state_space ),
		    operation.address );
		output += ", ";
		output += atomic_order( operation.order );
		output += ", __NV_THREAD_SCOPE_CLUSTER)";
	}

	// NVCC emits shared::cluster accesses only for pointers derived from
	// __cluster_map_shared_rank.
	void emit( context& renderer, const ir::cluster_load& operation )
	{
		auto& output = renderer.output();
		const bool wide = operation.element == ir::width::b128;
		output += wide ? "asm volatile(\"{ .reg .b128 b128_value; ld" : "asm volatile(\"ld";
		output += order_name( operation.order );
		output += scope_name( operation.scope );
		output += ".shared::cluster";
		output += cache_name( operation.cache );
		output += vector_name( operation.count );
		output += type_suffix( operation.type, operation.element );
		if ( wide )
		{
			output += " b128_value, [%2]; mov.b128 {%0, %1}, b128_value; }\" : \"=l\"(";
			renderer.name( 'r', operation.destinations[ 0 ].index );
			output += ".x), \"=l\"(";
			renderer.name( 'r', operation.destinations[ 0 ].index );
			output += ".y)";
		}
		else
		{
			output += ' ';
			operand_list( output, 0, operation.count );
			output += ", [%";
			output += std::to_string( operation.count );
			output += "];\" : ";
			for ( std::size_t item = 0; item < operation.count; ++item )
			{
				if ( item != 0 )
				{
					output += ", ";
				}
				output_operand( renderer, operation.destinations[ item ] );
			}
		}
		output += " : \"l\"(";
		renderer.expression( operation.address );
		output += ") : \"memory\")";
	}

	void emit( context& renderer, const ir::cluster_store& operation )
	{
		auto& output = renderer.output();
		if ( operation.state_space != ir::cluster_space::shared_cluster )
		{
			const auto type = renderer.at( operation.values[ 0 ] ).type;
			output += "__nv_atomic_store_n(";
			space_pointer( renderer, "", type_name( type ),
			    window_of( operation.state_space ), operation.address );
			output += ", ";
			renderer.cast( operation.values[ 0 ], type );
			output += ", ";
			output += atomic_order( operation.order );
			output += ", __NV_THREAD_SCOPE_CLUSTER)";
			return;
		}
		const bool wide = operation.element == ir::width::b128;
		if ( wide )
		{
			begin_wide_store( renderer, operation.values[ 0 ] );
		}
		else
		{
			output += "asm volatile(\"st";
		}
		output += order_name( operation.order );
		output += scope_name( operation.scope );
		output += ".shared::cluster";
		output += cache_name( operation.cache );
		output += vector_name( operation.count );
		output += type_suffix( operation.type, operation.element );
		if ( wide )
		{
			output += " [%0], b128_value; }\" :: \"l\"(";
			renderer.expression( operation.address );
			output += ')';
			wide_store_inputs( renderer );
			output += " : \"memory\"); }";
			return;
		}
		output += " [%0], ";
		operand_list( output, 1, operation.count );
		output += ";\" :: \"l\"(";
		renderer.expression( operation.address );
		output += ')';
		for ( std::size_t item = 0; item < operation.count; ++item )
		{
			output += ", ";
			input_operand( renderer, operation.values[ item ] );
		}
		output += " : \"memory\")";
	}

	void emit( context& renderer, const ir::cluster_atomic& operation )
	{
		if ( operation.element == ir::width::b128 )
		{
			emit_wide_cluster( renderer, operation, order_name( operation.order ),
			    scope_name( operation.scope ) );
			return;
		}
		auto& output = renderer.output();
		const bool returning = operation.destination.has_value();
		output += operation.reduction ? "asm volatile(\"red" : "asm volatile(\"atom";
		output += order_name( operation.order );
		output += scope_name( operation.scope );
		output += ".shared::cluster";
		output += operation_name( operation.operation );
		output += operation.no_flush ? ".noftz" : "";
		output += type_suffix( operation.type, operation.element );
		if ( !returning && !operation.reduction )
		{
			output += " _,";
		}
		output += returning ? " %0, [%1], %2" : " [%0], %1";
		if ( operation.compare )
		{
			output += returning ? ", %3" : ", %2";
		}
		output += ";\" : ";
		if ( returning )
		{
			output_operand( renderer, *operation.destination );
		}
		output += " : \"l\"(";
		renderer.expression( operation.address );
		output += ')';
		if ( operation.compare )
		{
			output += ", ";
			input_operand( renderer, *operation.compare );
		}
		output += ", ";
		input_operand( renderer, operation.value );
		output += " : \"memory\")";
	}

	// cuda::ptx::st_async supports only .weak with bit-size types.
	void emit( context& renderer, const ir::cluster_async_store& operation )
	{
		auto& output = renderer.output();
		const bool shared = operation.route == ir::async_route::cluster;
		const bool completion
		    = shared || operation.route == ir::async_route::generic_cluster;
		const bool wide = operation.element == ir::width::b128;
		const bool byte = operation.element == ir::width::b8;
		if ( shared && operation.weak && operation.type == ir::cluster_type::bits && !wide )
		{
			const auto value_type = type_name( operation.element );
			require_ptx( renderer );
			output += "{ ";
			if ( operation.count != 1 )
			{
				output += "const ";
				output += value_type;
				output += ' ';
				output += renderer.prefix();
				output += "elements[";
				output += std::to_string( operation.count );
				output += "]{";
				for ( std::size_t item = 0; item < operation.count; ++item )
				{
					if ( item != 0 )
					{
						output += ", ";
					}
					renderer.cast(
					    operation.values[ item ], operation.element );
				}
				output += "}; ";
			}
			output += "cuda::ptx::st_async(static_cast<";
			output += value_type;
			output += "*>(__cvta_shared_to_generic(";
			renderer.argument( operation.address );
			output += ")), ";
			if ( operation.count != 1 )
			{
				output += renderer.prefix();
				output += "elements";
			}
			else
			{
				renderer.cast( operation.values[ 0 ], operation.element );
			}
			output += ", static_cast<std::uint64_t*>(__cvta_shared_to_generic(";
			renderer.argument( operation.barrier );
			output += "))); }";
			return;
		}
		if ( wide )
		{
			begin_wide_store( renderer, operation.values[ 0 ] );
		}
		else if ( byte )
		{
			// NVCC has no byte constraint; st.async requires an exact-width source.
			output += "asm volatile(\"{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; st";
		}
		else
		{
			output += "asm volatile(\"st";
		}
		output += ".async";
		if ( completion )
		{
			output += operation.weak ? ".weak" : "";
			output += shared ? ".shared::cluster" : "";
			output += ".mbarrier::complete_tx::bytes";
			output += vector_name( operation.count );
		}
		else
		{
			output += release_name( operation.route );
			output += operation.global ? ".global" : "";
		}
		output += type_suffix( operation.type, operation.element );
		output += " [%0], ";
		if ( wide || byte )
		{
			output += wide ? "b128_value" : "lo";
		}
		else
		{
			operand_list( output, 1, operation.count );
		}
		if ( completion )
		{
			output += ", [%";
			output += std::to_string( wide ? 3 : operation.count + 1 );
			output += ']';
		}
		output += wide || byte ? "; }\" :: \"l\"(" : ";\" :: \"l\"(";
		renderer.expression( operation.address );
		output += ')';
		if ( wide )
		{
			wide_store_inputs( renderer );
		}
		else
		{
			for ( std::size_t item = 0; item < operation.count; ++item )
			{
				output += ", ";
				input_operand( renderer, operation.values[ item ] );
			}
		}
		if ( completion )
		{
			output += ", \"l\"(";
			renderer.expression( operation.barrier );
			output += ')';
		}
		output += " : \"memory\")";
		if ( wide )
		{
			output += "; }";
		}
	}

	void emit( context& renderer, const ir::cluster_async_reduce& operation )
	{
		auto& output = renderer.output();
		if ( operation.route != ir::async_route::cluster )
		{
			const bool completion = operation.route == ir::async_route::generic_cluster;
			output += "asm volatile(\"red.async";
			output += completion ? ".relaxed.cluster.mbarrier::complete_tx::bytes"
			                     : release_name( operation.route );
			output += operation.global ? ".global" : "";
			output += operation_name( operation.operation );
			output += type_suffix( operation.type, operation.element );
			output += completion ? " [%0], %1, [%2];\"" : " [%0], %1;\"";
			output += " :: \"l\"(";
			renderer.expression( operation.address );
			output += "), ";
			input_operand( renderer, operation.value );
			if ( completion )
			{
				output += ", \"l\"(";
				renderer.expression( operation.barrier );
				output += ')';
			}
			output += " : \"memory\")";
			return;
		}
		require_ptx( renderer );
		constexpr std::string_view operations[]{ "cuda::ptx::op_and_op",
		    "cuda::ptx::op_or_op", "cuda::ptx::op_xor_op", "", "", "cuda::ptx::op_add",
		    "cuda::ptx::op_inc", "cuda::ptx::op_dec", "cuda::ptx::op_min",
		    "cuda::ptx::op_max" };
		const auto value_type = operation.type == ir::cluster_type::signed_integer
		    ? std::string_view( "std::int32_t" )
		    : type_name( operation.element );
		output += "cuda::ptx::red_async(";
		output += operations[ std::to_underlying( operation.operation ) ];
		output += ", static_cast<";
		output += value_type;
		output += "*>(__cvta_shared_to_generic(";
		renderer.argument( operation.address );
		output += ")), static_cast<";
		output += value_type;
		output += ">(";
		renderer.argument( operation.value );
		output += "), static_cast<std::uint64_t*>(__cvta_shared_to_generic(";
		renderer.argument( operation.barrier );
		output += ")))";
	}
}
