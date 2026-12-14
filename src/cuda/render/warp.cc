#include "mbarrier.hh"
#include "nodes.hh"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		void arguments( context& renderer, std::initializer_list<ir::expression_id> values )
		{
			auto& output = renderer.output();
			bool first = true;
			for ( const auto value : values )
			{
				if ( !first )
				{
					output += ", ";
				}
				first = false;
				renderer.expression( value );
			}
		}

		void call( context& renderer, std::string_view function,
		    std::initializer_list<ir::expression_id> values )
		{
			auto& output = renderer.output();
			output += function;
			output += '(';
			arguments( renderer, values );
			output += ')';
		}

		void assign_to( context& renderer, ir::variable_id destination )
		{
			renderer.name( 'r', destination.index );
			renderer.output() += " = ";
		}

		// A 32-bit asm input: constants keep their immediate spelling ("n").
		void asm_input( context& renderer, ir::expression_id value )
		{
			auto& output = renderer.output();
			if ( const auto bits = renderer.literal( value ) )
			{
				output += "\"n\"(";
				emit( renderer, ir::constant{ *bits }, ir::width::b32 );
			}
			else
			{
				output += "\"r\"(";
				renderer.expression( value );
			}
			output += ')';
		}

		std::string_view shuffle_name( ir::shuffle_mode mode )
		{
			switch ( mode )
			{
			case ir::shuffle_mode::up:
				return "up";
			case ir::shuffle_mode::down:
				return "down";
			case ir::shuffle_mode::butterfly:
				return "bfly";
			case ir::shuffle_mode::index:
				return "idx";
			}
			std::unreachable();
		}

		std::string_view shuffle_source( ir::shuffle_mode mode )
		{
			switch ( mode )
			{
			case ir::shuffle_mode::up:
				return "    const std::uint32_t source = lane - offset;\n"
				       "    const bool valid = lane >= offset + bound;\n";
			case ir::shuffle_mode::down:
				return "    const std::uint32_t source = lane + offset;\n"
				       "    const bool valid = source <= bound;\n";
			case ir::shuffle_mode::butterfly:
				return "    const std::uint32_t source = lane ^ offset;\n"
				       "    const bool valid = source <= bound;\n";
			case ir::shuffle_mode::index:
				return "    const std::uint32_t source = (lane & segment) | "
				       "(offset & "
				       "~segment);\n"
				       "    const bool valid = source <= bound;\n";
			}
			std::unreachable();
		}

		// PTX ISA 9.7.10.6 "Semantics": bound is maxLane, which bounds the source lane from
		// below for .up.
		template <ir::shuffle_mode Mode>
		void write_shuffle( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += "shfl_";
			output += shuffle_name( Mode );
			output
			    += "(std::uint32_t mask, std::uint32_t value, std::uint32_t b, "
			       "std::uint32_t c, std::uint32_t lane, bool* in_range)\n{\n"
			       "    const std::uint32_t offset = b & 31u;\n"
			       "    const std::uint32_t segment = (c >> 8) & 31u;\n"
			       "    const std::uint32_t bound = (lane & segment) | (c & ~segment & "
			       "31u);\n";
			output += shuffle_source( Mode );
			output += "    if (in_range)\n    {\n        *in_range = valid;\n    }\n"
			          "    return __shfl_sync(mask, value, static_cast<int>(valid ? "
			          "source : "
			          "lane));\n}\n";
		}

		helper_writer shuffle_writer( ir::shuffle_mode mode )
		{
			switch ( mode )
			{
			case ir::shuffle_mode::up:
				return write_shuffle<ir::shuffle_mode::up>;
			case ir::shuffle_mode::down:
				return write_shuffle<ir::shuffle_mode::down>;
			case ir::shuffle_mode::butterfly:
				return write_shuffle<ir::shuffle_mode::butterfly>;
			case ir::shuffle_mode::index:
				return write_shuffle<ir::shuffle_mode::index>;
			}
			std::unreachable();
		}

		// The CUDA shuffle intrinsics encode c as ((32 - width) << 8) | clamp, with a zero clamp
		// for __shfl_up_sync and 31 otherwise; width must be a power of two.
		std::optional<unsigned> intrinsic_width(
		    context& renderer, const ir::warp_shuffle& value )
		{
			const auto control = renderer.literal( value.control );
			if ( value.in_range || !control )
			{
				return std::nullopt;
			}
			const auto clamp = *control & 31u;
			const auto segment = ( *control >> 8 ) & 31u;
			if ( clamp != ( value.mode == ir::shuffle_mode::up ? 0u : 31u ) )
			{
				return std::nullopt;
			}
			for ( const unsigned width : { 32u, 16u, 8u, 4u, 2u, 1u } )
			{
				if ( segment == 32u - width )
				{
					return width;
				}
			}
			return std::nullopt;
		}

		void lane_argument( context& renderer, const ir::warp_shuffle& value )
		{
			auto& output = renderer.output();
			if ( value.mode == ir::shuffle_mode::up
			    || value.mode == ir::shuffle_mode::down )
			{
				renderer.expression( value.lane );
				return;
			}
			if ( const auto lane = renderer.literal( value.lane ) )
			{
				output += decimal( *lane & 31u );
				return;
			}
			output += "static_cast<int>(";
			renderer.operand( value.lane );
			output += " & 31u)";
		}

		std::string_view shuffle_intrinsic( ir::shuffle_mode mode )
		{
			switch ( mode )
			{
			case ir::shuffle_mode::up:
				return "__shfl_up_sync(";
			case ir::shuffle_mode::down:
				return "__shfl_down_sync(";
			case ir::shuffle_mode::butterfly:
				return "__shfl_xor_sync(";
			case ir::shuffle_mode::index:
				return "__shfl_sync(";
			}
			std::unreachable();
		}

		void write_signed_view( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\nstatic __device__ inline int ";
			output += prefix;
			output
			    += "warp_signed32(std::uint32_t x)\n{\n    return x <= 0x7fffffffu ? "
			       "static_cast<int>(x) : -static_cast<int>(~x) - 1;\n}\n";
		}

		std::string_view reduction_name( ir::warp_reduction operation )
		{
			switch ( operation )
			{
			case ir::warp_reduction::add:
				return "__reduce_add_sync";
			case ir::warp_reduction::unsigned_minimum:
			case ir::warp_reduction::signed_minimum:
				return "__reduce_min_sync";
			case ir::warp_reduction::unsigned_maximum:
			case ir::warp_reduction::signed_maximum:
				return "__reduce_max_sync";
			case ir::warp_reduction::bitwise_and:
				return "__reduce_and_sync";
			case ir::warp_reduction::bitwise_or:
				return "__reduce_or_sync";
			case ir::warp_reduction::bitwise_xor:
				return "__reduce_xor_sync";
			case ir::warp_reduction::float_minimum:
			case ir::warp_reduction::float_maximum:
				break;
			}
			std::unreachable();
		}
	}

	void emit( context& renderer, const ir::barrier& operation )
	{
		if ( operation.aligned && !operation.count
		    && renderer.literal( operation.id ) == 0u )
		{
			renderer.output() += "__syncthreads()";
			return;
		}
		if ( operation.count )
		{
			call(
			    renderer, "__barrier_sync_count", { operation.id, *operation.count } );
			return;
		}
		call( renderer, "__barrier_sync", { operation.id } );
	}

	// CUDA and NVVM named barrier builtins also wait; PTX arrive does not.
	void emit( context& renderer, const ir::barrier_arrive& operation )
	{
		auto& output = renderer.output();
		output += operation.aligned
		    ? "asm volatile(\"barrier.arrive.aligned %0, %1;\" :: \"r\"("
		    : "asm volatile(\"barrier.arrive %0, %1;\" :: \"r\"(";
		renderer.expression( operation.id );
		output += "), \"r\"(";
		renderer.expression( operation.count );
		output += ") : \"memory\")";
	}

	// __syncthreads_* only covers aligned, CTA-wide reductions on barrier 0.
	void emit( context& renderer, const ir::barrier_reduce& operation )
	{
		auto& output = renderer.output();
		if ( !operation.spelling )
		{
			assign_to( renderer, operation.destination );
			switch ( operation.operation )
			{
			case ir::barrier_reduction::population_count:
				output += "static_cast<std::uint32_t>(__syncthreads_count(";
				renderer.expression( operation.predicate );
				output += "))";
				return;
			case ir::barrier_reduction::all:
				call( renderer, "__syncthreads_and", { operation.predicate } );
				break;
			case ir::barrier_reduction::any:
				call( renderer, "__syncthreads_or", { operation.predicate } );
				break;
			}
			output += " != 0";
			return;
		}
		const auto& spelling = *operation.spelling;
		const bool count = operation.operation == ir::barrier_reduction::population_count;
		const unsigned predicate_index = spelling.count ? 3 : 2;
		if ( !count )
		{
			output += "{ std::uint32_t ";
			output += renderer.prefix();
			output += "reduced; ";
		}
		output += count ? "asm volatile(\"{ .reg .pred kd_p; setp.ne.u32 kd_p, %"
		                : "asm volatile(\"{ .reg .pred kd_p, kd_d; setp.ne.u32 kd_p, %";
		output += decimal( predicate_index );
		output += ", 0; ";
		output += spelling.named ? "barrier" : "bar";
		output += spelling.cta ? ".cta.red." : ".red.";
		switch ( operation.operation )
		{
		case ir::barrier_reduction::population_count:
			output += "popc";
			break;
		case ir::barrier_reduction::all:
			output += "and";
			break;
		case ir::barrier_reduction::any:
			output += "or";
			break;
		}
		if ( spelling.named && spelling.aligned )
		{
			output += ".aligned";
		}
		output += count ? ".u32 %0, %1, " : ".pred kd_d, %1, ";
		if ( spelling.count )
		{
			output += "%2, ";
		}
		output += spelling.negated ? "!kd_p; " : "kd_p; ";
		if ( !count )
		{
			output += "selp.u32 %0, 1, 0, kd_d; ";
		}
		output += "}\" : \"=r\"(";
		if ( count )
		{
			renderer.name( 'r', operation.destination.index );
		}
		else
		{
			output += renderer.prefix();
			output += "reduced";
		}
		output += ") : ";
		asm_input( renderer, spelling.id );
		if ( spelling.count )
		{
			output += ", ";
			asm_input( renderer, *spelling.count );
		}
		output += ", \"r\"(static_cast<std::uint32_t>(";
		renderer.expression( operation.predicate );
		output += ")) : \"memory\")";
		if ( !count )
		{
			output += "; ";
			assign_to( renderer, operation.destination );
			output += renderer.prefix();
			output += "reduced != 0; }";
		}
	}

	void emit( context& renderer, const ir::warp_barrier& operation )
	{
		call( renderer, "__syncwarp", { operation.mask } );
	}

	// fence.sc is __threadfence*, the other thread fences __nv_atomic_thread_fence.
	void emit( context& renderer, const ir::memory_fence& operation )
	{
		auto& output = renderer.output();
		if ( operation.order == ir::fence_order::sequentially_consistent )
		{
			switch ( operation.scope )
			{
			case ir::fence_scope::block:
				output += "__threadfence_block()";
				return;
			case ir::fence_scope::device:
				output += "__threadfence()";
				return;
			case ir::fence_scope::system:
				output += "__threadfence_system()";
				return;
			case ir::fence_scope::cluster:
				break;
			}
		}
		output += "__nv_atomic_thread_fence(";
		switch ( operation.order )
		{
		case ir::fence_order::sequentially_consistent:
			output += "__NV_ATOMIC_SEQ_CST, ";
			break;
		case ir::fence_order::acquire_release:
			output += "__NV_ATOMIC_ACQ_REL, ";
			break;
		case ir::fence_order::acquire:
			output += "__NV_ATOMIC_ACQUIRE, ";
			break;
		case ir::fence_order::release:
			output += "__NV_ATOMIC_RELEASE, ";
			break;
		}
		switch ( operation.scope )
		{
		case ir::fence_scope::block:
			output += "__NV_THREAD_SCOPE_BLOCK)";
			return;
		case ir::fence_scope::device:
			output += "__NV_THREAD_SCOPE_DEVICE)";
			return;
		case ir::fence_scope::system:
			output += "__NV_THREAD_SCOPE_SYSTEM)";
			return;
		case ir::fence_scope::cluster:
			output += "__NV_THREAD_SCOPE_CLUSTER)";
			return;
		}
		std::unreachable();
	}

	void emit( context& renderer, const ir::special_fence& operation )
	{
		using enum ir::special_fence_kind;
		auto& output = renderer.output();
		if ( operation.kind == membar_proxy_alias || operation.kind == membar_proxy_async )
		{
			output += operation.kind == membar_proxy_alias
			    ? "asm volatile(\"membar.proxy.alias;\" ::: \"memory\")"
			    : "asm volatile(\"membar.proxy.async;\" ::: \"memory\")";
			return;
		}
		require_ptx_header( renderer );
		switch ( operation.kind )
		{
		case proxy_alias:
			output += "cuda::ptx::fence_proxy_alias()";
			return;
		case proxy_alias_acquire:
			output += "cuda::ptx::fence_proxy_alias(cuda::ptx::sem_acquire)";
			return;
		case proxy_alias_release:
			output += "cuda::ptx::fence_proxy_alias(cuda::ptx::sem_release)";
			return;
		case mbarrier_init:
			output += "cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, "
			          "cuda::ptx::scope_cluster)";
			return;
		case acquire_shared_cluster:
			output += "cuda::ptx::fence_sync_restrict(cuda::ptx::sem_acquire, "
			          "cuda::ptx::space_cluster, cuda::ptx::scope_cluster)";
			return;
		case release_shared_cta:
			output += "cuda::ptx::fence_sync_restrict(cuda::ptx::sem_release, "
			          "cuda::ptx::space_shared, cuda::ptx::scope_cluster)";
			return;
		case async_generic_acquire_shared_cluster:
			output += "cuda::ptx::fence_proxy_async_generic_sync_restrict("
			          "cuda::ptx::sem_acquire, cuda::ptx::space_cluster, "
			          "cuda::ptx::scope_cluster)";
			return;
		case async_generic_release_shared_cta:
			output += "cuda::ptx::fence_proxy_async_generic_sync_restrict("
			          "cuda::ptx::sem_release, cuda::ptx::space_shared, "
			          "cuda::ptx::scope_cluster)";
			return;
		case async_generic_release_shared_cluster_read:
			output += "cuda::ptx::fence_proxy_async_generic_sync_restrict("
			          "cuda::ptx::sem_release, cuda::ptx::space_cluster, "
			          "cuda::ptx::scope_cluster)";
			return;
		case generic_fabric_acquire:
			output += "cuda::ptx::fence_proxy_generic_fabric_alias(cuda::ptx::sem_"
			          "acquire)";
			return;
		case generic_fabric_release:
			output += "cuda::ptx::fence_proxy_generic_fabric_alias(cuda::ptx::sem_"
			          "release)";
			return;
		case fabric_generic_acquire:
			output += "cuda::ptx::fence_proxy_fabric_generic_alias(cuda::ptx::sem_"
			          "acquire)";
			return;
		case fabric_generic_release:
			output += "cuda::ptx::fence_proxy_fabric_generic_alias(cuda::ptx::sem_"
			          "release)";
			return;
		case fabric_fabric_acquire:
			output
			    += "cuda::ptx::fence_proxy_fabric_fabric_alias(cuda::ptx::sem_acquire)";
			return;
		case fabric_fabric_release:
			output
			    += "cuda::ptx::fence_proxy_fabric_fabric_alias(cuda::ptx::sem_release)";
			return;
		case alias_read_release:
			output += "cuda::ptx::fence_alias_sync_restrict_read_release_sys()";
			return;
		case membar_proxy_alias:
		case membar_proxy_async:
			break;
		}
		std::unreachable();
	}

	void emit( context& renderer, const ir::performance_event& operation )
	{
		auto& output = renderer.output();
		output += operation.mask ? "asm volatile(\"pmevent.mask " : "__prof_trigger(";
		output += decimal( operation.value );
		output += operation.mask ? ";\")" : ")";
	}

	void emit( context& renderer, const ir::register_limit& operation )
	{
		require_ptx_header( renderer );
		auto& output = renderer.output();
		output += operation.increase ? "cuda::ptx::setmaxnreg_inc(cuda::ptx::n32_t<"
		                             : "cuda::ptx::setmaxnreg_dec(cuda::ptx::n32_t<";
		output += decimal( operation.count );
		output += ">{})";
	}

	// The cuda::ptx wrapper spells the .shared::cta form; a generic address outside that
	// window is undefined in PTX.
	void emit( context& renderer, const ir::mbarrier_layout_check& operation )
	{
		require_ptx_header( renderer );
		auto& output = renderer.output();
		assign_to( renderer, operation.destination );
		output += operation.v1 ? "cuda::ptx::mbarrier_check_layout(cuda::ptx::layout_v1, "
		                       : "cuda::ptx::mbarrier_check_layout(cuda::ptx::layout_v0, ";
		barrier_pointer( renderer, operation.space, operation.address );
		output += ')';
	}

	void emit( context& renderer, const ir::trap& operation )
	{
		renderer.output()
		    += operation.kind == ir::trap_kind::abort ? "__trap()" : "__brkpt()";
	}

	void emit( context& renderer, const ir::sleep& operation )
	{
		call( renderer, "__nanosleep", { operation.duration } );
	}

	void emit( context& renderer, const ir::warp_shuffle& operation )
	{
		auto& output = renderer.output();
		assign_to( renderer, operation.destination );
		if ( const auto width = intrinsic_width( renderer, operation ) )
		{
			output += shuffle_intrinsic( operation.mode );
			arguments( renderer, { operation.mask, operation.value } );
			output += ", ";
			lane_argument( renderer, operation );
			if ( *width != 32u )
			{
				output += ", ";
				output += decimal( *width );
			}
			output += ')';
			return;
		}
		renderer.require_helper( shuffle_writer( operation.mode ), ir::width::b32 );
		output += renderer.prefix();
		output += "shfl_";
		output += shuffle_name( operation.mode );
		output += '(';
		arguments( renderer,
		    { operation.mask, operation.value, operation.lane, operation.control } );
		output += ", ";
		emit(
		    renderer, ir::builtin_read{ ir::builtin::lane_index, {}, 0 }, ir::width::b32 );
		if ( operation.in_range )
		{
			output += ", &";
			renderer.name( 'r', operation.in_range->index );
			output += ')';
		}
		else
		{
			output += ", nullptr)";
		}
	}

	void emit( context& renderer, const ir::warp_vote& operation )
	{
		assign_to( renderer, operation.destination );
		switch ( operation.mode )
		{
		case ir::vote_mode::all:
			call( renderer, "__all_sync", { operation.mask, operation.predicate } );
			break;
		case ir::vote_mode::any:
			call( renderer, "__any_sync", { operation.mask, operation.predicate } );
			break;
		case ir::vote_mode::uniform:
			call( renderer, "__uni_sync", { operation.mask, operation.predicate } );
			break;
		case ir::vote_mode::ballot:
			call( renderer, "__ballot_sync", { operation.mask, operation.predicate } );
			return;
		}
		renderer.output() += " != 0";
	}

	// The elected lane is the only set bit of a ballot of the election over the same mask.
	void emit( context& renderer, const ir::warp_elect& operation )
	{
		require_ptx_header( renderer );
		auto& output = renderer.output();
		output += "{ const bool ";
		output += renderer.prefix();
		output += "elected = cuda::ptx::elect_sync(";
		renderer.expression( operation.mask );
		output += "); ";
		assign_to( renderer, operation.elected );
		output += renderer.prefix();
		output += "elected; ";
		if ( operation.destination )
		{
			assign_to( renderer, *operation.destination );
			output += "static_cast<std::uint32_t>(__ffs(__ballot_sync(";
			renderer.expression( operation.mask );
			output += ", ";
			output += renderer.prefix();
			output += "elected)) - 1); ";
		}
		output += '}';
	}

	void emit( context& renderer, const ir::grid_dependency& operation )
	{
		renderer.output() += operation.wait ? "cudaGridDependencySynchronize()"
		                                    : "cudaTriggerProgrammaticLaunchCompletion()";
	}

	void emit( context& renderer, const ir::active_mask& operation )
	{
		assign_to( renderer, operation.destination );
		renderer.output() += "__activemask()";
	}

	void emit( context& renderer, const ir::warp_reduce& operation )
	{
		auto& output = renderer.output();
		if ( operation.operation == ir::warp_reduction::float_minimum
		    || operation.operation == ir::warp_reduction::float_maximum )
		{
			output += operation.operation == ir::warp_reduction::float_minimum
			    ? "asm volatile(\"redux.sync.min"
			    : "asm volatile(\"redux.sync.max";
			if ( operation.absolute )
			{
				output += ".abs";
			}
			if ( operation.nan )
			{
				output += ".NaN";
			}
			output += ".f32 %0, %1, %2;\" : \"=r\"(";
			renderer.name( 'r', operation.destination.index );
			output += ") : \"r\"(";
			renderer.expression( operation.value );
			output += "), ";
			asm_input( renderer, operation.mask );
			output += ')';
			return;
		}
		assign_to( renderer, operation.destination );
		const bool signed_operands
		    = operation.operation == ir::warp_reduction::signed_minimum
		    || operation.operation == ir::warp_reduction::signed_maximum;
		if ( !signed_operands )
		{
			call( renderer, reduction_name( operation.operation ),
			    { operation.mask, operation.value } );
			return;
		}
		renderer.require_helper( write_signed_view, ir::width::b32 );
		renderer.begin_cast( ir::width::b32 );
		output += reduction_name( operation.operation );
		output += '(';
		renderer.expression( operation.mask );
		output += ", ";
		output += renderer.prefix();
		output += "warp_signed32(";
		renderer.expression( operation.value );
		output += ")))";
	}

	void emit( context& renderer, const ir::warp_match& operation )
	{
		auto& output = renderer.output();
		const bool wide = renderer.at( operation.value ).type == ir::width::b64;
		const auto value = [ & ]
		{
			if ( wide )
			{
				output += "static_cast<unsigned long long>(";
				renderer.expression( operation.value );
				output += ')';
			}
			else
			{
				renderer.expression( operation.value );
			}
		};
		if ( !operation.all )
		{
			assign_to( renderer, *operation.destination );
			output += "__match_any_sync(";
			renderer.expression( operation.mask );
			output += ", ";
			value();
			output += ')';
			return;
		}
		output += "{ int ";
		output += renderer.prefix();
		output += "matched{}; ";
		if ( operation.destination )
		{
			assign_to( renderer, *operation.destination );
		}
		else
		{
			output += "static_cast<void>(";
		}
		output += "__match_all_sync(";
		renderer.expression( operation.mask );
		output += ", ";
		value();
		output += ", &";
		output += renderer.prefix();
		output += "matched)";
		if ( !operation.destination )
		{
			output += ')';
		}
		output += "; ";
		if ( operation.all_equal )
		{
			assign_to( renderer, *operation.all_equal );
			output += renderer.prefix();
			output += "matched != 0; ";
		}
		output += '}';
	}
}
