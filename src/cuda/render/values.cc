#include "memory.hh"
#include "nodes.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		struct special_register
		{
			std::string_view name;
			bool varies_while_running{};
		};

		constexpr special_register special_register_of( ir::builtin kind )
		{
			switch ( kind )
			{
			case ir::builtin::lane_index:
				return { "laneid" };
			case ir::builtin::warp_index:
				return { "warpid", true };
			case ir::builtin::warp_count:
				return { "nwarpid" };
			case ir::builtin::sm_index:
				return { "smid", true };
			case ir::builtin::sm_count:
				return { "nsmid" };
			case ir::builtin::grid_launch:
				return { "gridid" };
			case ir::builtin::lane_mask_equal:
				return { "lanemask_eq" };
			case ir::builtin::lane_mask_less_equal:
				return { "lanemask_le" };
			case ir::builtin::lane_mask_less:
				return { "lanemask_lt" };
			case ir::builtin::lane_mask_greater_equal:
				return { "lanemask_ge" };
			case ir::builtin::lane_mask_greater:
				return { "lanemask_gt" };
			case ir::builtin::clock_high:
				return { "clock_hi", true };
			case ir::builtin::global_timer:
				return { "globaltimer", true };
			case ir::builtin::global_timer_low:
				return { "globaltimer_lo", true };
			case ir::builtin::global_timer_high:
				return { "globaltimer_hi", true };
			case ir::builtin::dynamic_shared_memory_size:
				return { "dynamic_smem_size" };
			case ir::builtin::total_shared_memory_size:
				return { "total_smem_size" };
			case ir::builtin::reserved_shared_memory_begin:
				return { "reserved_smem_offset_begin" };
			case ir::builtin::reserved_shared_memory_end:
				return { "reserved_smem_offset_end" };
			case ir::builtin::reserved_shared_memory_capacity:
				return { "reserved_smem_offset_cap" };
			case ir::builtin::locality_domain:
				return { "locality_domain_id" };
			case ir::builtin::locality_domain_supplemental:
				return { "locality_domain_supplemental_sm" };
			default:
				std::unreachable();
			}
		}

		void write_register_read( ir::width type, std::string_view prefix,
		    std::string_view name, bool varies_while_running, std::string& output )
		{
			const bool wide = type == ir::width::b64;
			output += "\nstatic __device__ inline ";
			output += type_name( type );
			output += ' ';
			output += prefix;
			output += name;
			output += "()\n{\n    ";
			output += type_name( type );
			output += " value;\n    asm";
			output += varies_while_running ? " volatile(\"mov." : "(\"mov.";
			output += wide ? "u64" : "u32";
			output += " %0, %%";
			output += name;
			output += wide ? ";\" : \"=l\"(value));\n" : ";\" : \"=r\"(value));\n";
			output += "    return value;\n}\n";
		}

		template <ir::builtin Kind>
		void write_special_register(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			constexpr auto special = special_register_of( Kind );
			write_register_read(
			    type, prefix, special.name, special.varies_while_running, output );
		}

		template <std::size_t Index>
		void write_environment_register(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			write_register_read(
			    type, prefix, "envreg" + std::to_string( Index ), false, output );
		}

		template <std::size_t... Indices>
		constexpr auto environment_writers( std::index_sequence<Indices...> )
		{
			return std::array<helper_writer, sizeof...( Indices )>{
			    write_environment_register<Indices>... };
		}

		constexpr auto environment_register_writers
		    = environment_writers( std::make_index_sequence<32>{} );

		// %pm<n> and %pm<n>_64 have undefined values that may change while running
		// (PTX ISA 10.25, 10.26); %reserved_smem_offset_<n> is fixed for the launch.
		template <std::size_t Index>
		void write_performance_monitor(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			write_register_read( type, prefix,
			    "pm" + std::to_string( Index )
			        + ( type == ir::width::b64 ? "_64" : "" ),
			    true, output );
		}

		template <std::size_t Index>
		void write_reserved_offset(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			write_register_read( type, prefix,
			    "reserved_smem_offset_" + std::to_string( Index ), false, output );
		}

		template <std::size_t... Indices>
		constexpr auto performance_monitor_writers( std::index_sequence<Indices...> )
		{
			return std::array<helper_writer, sizeof...( Indices )>{
			    write_performance_monitor<Indices>... };
		}

		constexpr auto performance_monitor_register_writers
		    = performance_monitor_writers( std::make_index_sequence<8>{} );
		constexpr std::array<helper_writer, 2> reserved_offset_writers{
		    write_reserved_offset<0>, write_reserved_offset<1> };

		helper_writer special_register_writer( ir::builtin kind )
		{
			switch ( kind )
			{
			case ir::builtin::lane_index:
				return write_special_register<ir::builtin::lane_index>;
			case ir::builtin::warp_index:
				return write_special_register<ir::builtin::warp_index>;
			case ir::builtin::warp_count:
				return write_special_register<ir::builtin::warp_count>;
			case ir::builtin::sm_index:
				return write_special_register<ir::builtin::sm_index>;
			case ir::builtin::sm_count:
				return write_special_register<ir::builtin::sm_count>;
			case ir::builtin::grid_launch:
				return write_special_register<ir::builtin::grid_launch>;
			case ir::builtin::lane_mask_equal:
				return write_special_register<ir::builtin::lane_mask_equal>;
			case ir::builtin::lane_mask_less_equal:
				return write_special_register<ir::builtin::lane_mask_less_equal>;
			case ir::builtin::lane_mask_less:
				return write_special_register<ir::builtin::lane_mask_less>;
			case ir::builtin::lane_mask_greater_equal:
				return write_special_register<ir::builtin::lane_mask_greater_equal>;
			case ir::builtin::lane_mask_greater:
				return write_special_register<ir::builtin::lane_mask_greater>;
			case ir::builtin::clock_high:
				return write_special_register<ir::builtin::clock_high>;
			case ir::builtin::global_timer:
				return write_special_register<ir::builtin::global_timer>;
			case ir::builtin::global_timer_low:
				return write_special_register<ir::builtin::global_timer_low>;
			case ir::builtin::global_timer_high:
				return write_special_register<ir::builtin::global_timer_high>;
			case ir::builtin::dynamic_shared_memory_size:
				return write_special_register<
				    ir::builtin::dynamic_shared_memory_size>;
			case ir::builtin::total_shared_memory_size:
				return write_special_register<
				    ir::builtin::total_shared_memory_size>;
			case ir::builtin::reserved_shared_memory_begin:
				return write_special_register<
				    ir::builtin::reserved_shared_memory_begin>;
			case ir::builtin::reserved_shared_memory_end:
				return write_special_register<
				    ir::builtin::reserved_shared_memory_end>;
			case ir::builtin::reserved_shared_memory_capacity:
				return write_special_register<
				    ir::builtin::reserved_shared_memory_capacity>;
			case ir::builtin::locality_domain:
				return write_special_register<ir::builtin::locality_domain>;
			case ir::builtin::locality_domain_supplemental:
				return write_special_register<
				    ir::builtin::locality_domain_supplemental>;
			default:
				std::unreachable();
			}
		}

		std::string_view cluster_register_name( ir::builtin kind )
		{
			switch ( kind )
			{
			case ir::builtin::cluster_index:
				return "clusterid";
			case ir::builtin::cluster_count:
				return "nclusterid";
			case ir::builtin::cluster_block_index:
				return "cluster_ctaid";
			case ir::builtin::cluster_block_count:
				return "cluster_nctaid";
			case ir::builtin::cluster_block_rank:
				return "cluster_ctarank";
			case ir::builtin::cluster_block_rank_count:
				return "cluster_nctarank";
			case ir::builtin::explicit_cluster:
				return "is_explicit_cluster";
			default:
				std::unreachable();
			}
		}
	}

	void emit( context& renderer, const ir::variable_read& operation, ir::width )
	{
		renderer.name( 'r', operation.variable.index );
	}

	void emit( context& renderer, const ir::parameter_read& operation, ir::width )
	{
		renderer.parameter_bits( operation.parameter.index );
	}

	void emit( context& renderer, const ir::constant& operation, ir::width type )
	{
		auto& output = renderer.output();
		switch ( type )
		{
		case ir::width::b1:
			output += operation.value == 0 ? "false" : "true";
			break;
		case ir::width::b8:
		case ir::width::b16:
		case ir::width::b32:
		case ir::width::b64:
			output += type_name( type );
			output += '{';
			output += decimal( operation.value );
			output += type == ir::width::b64 ? "ull}" : "u}";
			break;
		case ir::width::b128:
			// Lifting never produces 128-bit constants.
			std::unreachable();
		}
	}

	void emit( context& renderer, const ir::builtin_read& operation, ir::width type )
	{
		auto& output = renderer.output();
		switch ( operation.kind )
		{
		case ir::builtin::thread_index:
			output += "threadIdx";
			break;
		case ir::builtin::block_dimension:
			output += "blockDim";
			break;
		case ir::builtin::block_index:
			output += "blockIdx";
			break;
		case ir::builtin::grid_dimension:
			output += "gridDim";
			break;
		case ir::builtin::clock:
			output += "static_cast<std::uint32_t>(clock())";
			return;
		case ir::builtin::clock64:
			output += "static_cast<std::uint64_t>(clock64())";
			return;
		case ir::builtin::environment:
			renderer.require_helper(
			    environment_register_writers[ operation.index ], type );
			output += renderer.prefix();
			output += "envreg";
			output += decimal( operation.index );
			output += "()";
			return;
		case ir::builtin::performance_monitor:
		case ir::builtin::performance_monitor64:
			renderer.require_helper(
			    performance_monitor_register_writers[ operation.index ], type );
			output += renderer.prefix();
			output += "pm";
			output += decimal( operation.index );
			output += type == ir::width::b64 ? "_64()" : "()";
			return;
		case ir::builtin::reserved_shared_memory_offset:
			renderer.require_helper( reserved_offset_writers[ operation.index ], type );
			output += renderer.prefix();
			output += "reserved_smem_offset_";
			output += decimal( operation.index );
			output += "()";
			return;
		case ir::builtin::aggregate_shared_memory_size:
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			output += "cuda::ptx::get_sreg_aggr_smem_size()";
			return;
		case ir::builtin::current_graph_exec:
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			output += "cuda::ptx::get_sreg_current_graph_exec()";
			return;
		case ir::builtin::cluster_index:
		case ir::builtin::cluster_count:
		case ir::builtin::cluster_block_index:
		case ir::builtin::cluster_block_count:
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			output += "cuda::ptx::get_sreg_";
			output += cluster_register_name( operation.kind );
			output += '_';
			output += "xyz"[ static_cast<std::size_t>( operation.component ) ];
			output += "()";
			return;
		case ir::builtin::cluster_block_rank:
		case ir::builtin::cluster_block_rank_count:
		case ir::builtin::explicit_cluster:
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			output += "cuda::ptx::get_sreg_";
			output += cluster_register_name( operation.kind );
			output += "()";
			return;
		default:
			renderer.require_helper( special_register_writer( operation.kind ), type );
			output += renderer.prefix();
			output += special_register_of( operation.kind ).name;
			output += "()";
			return;
		}
		output += '.';
		switch ( operation.component )
		{
		case ir::dimension::x:
			output += 'x';
			break;
		case ir::dimension::y:
			output += 'y';
			break;
		case ir::dimension::z:
			output += 'z';
			break;
		}
	}

	void emit( context& renderer, const ir::zero_extend& operation, ir::width type )
	{
		renderer.cast( operation.value, type );
	}

	void emit( context& renderer, const ir::sign_extend& operation, ir::width type )
	{
		const auto source = renderer.at( operation.value ).type;
		auto& output = renderer.output();
		renderer.begin_cast( type );
		if ( renderer.readable() && source != ir::width::b1 )
		{
			// Interpret the original register bits as signed, but keep any
			// enclosing arithmetic (notably a wide product) unsigned.
			output += "static_cast<std::int";
			output += decimal( ir::bit_count( source ) );
			output += "_t>(";
			renderer.cast( operation.value, source );
			output += "))";
			return;
		}
		const auto computation = computation_width( type );
		const ir::constant bias{ std::uint64_t{ 1 } << ( ir::bit_count( source ) - 1 ) };
		output += '(';
		renderer.cast( operation.value, computation );
		output += " ^ ";
		emit( renderer, bias, computation );
		output += ") - ";
		emit( renderer, bias, computation );
		output += ')';
	}

	void emit( context& renderer, const ir::truncate& operation, ir::width type )
	{
		renderer.cast( operation.value, type );
	}
}
