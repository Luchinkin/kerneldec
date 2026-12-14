#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::string_view shared_cluster = "shared::cluster";

		constexpr std::array<std::string_view, 5> scope_names{
		    "", "cta", "cluster", "gpu", "sys" };
		constexpr std::array<std::string_view, 10> operation_names{
		    "and", "or", "xor", "exch", "cas", "add", "inc", "dec", "min", "max" };

		bool has_modifier( std::string_view opcode, std::string_view name )
		{
			for ( auto rest
			    = opcode.substr( std::min( opcode.size(), opcode.find( '.' ) ) );
			    !rest.empty(); )
			{
				rest.remove_prefix( 1 );
				const auto end = std::min( rest.size(), rest.find( '.' ) );
				if ( rest.substr( 0, end ) == name )
				{
					return true;
				}
				rest.remove_prefix( end );
			}
			return false;
		}

		template <std::size_t Count>
		std::optional<std::size_t> find_name(
		    const std::array<std::string_view, Count>& names, std::string_view text )
		{
			const auto found = std::ranges::find( names, text );
			if ( found == names.end() || found->empty() )
			{
				return std::nullopt;
			}
			return static_cast<std::size_t>( found - names.begin() );
		}

		bool decode_barrier( mnemonic& modifiers, instruction_operation& result )
		{
			cluster_barrier value{};
			if ( !modifiers.consume( "cluster" ) )
			{
				return modifiers.required( "'.cluster'" );
			}
			if ( modifiers.consume( "arrive" ) )
			{
				value.operation = modifiers.consume( "release" )
				    ? cluster_barrier_operation::arrive_release
				    : modifiers.consume( "relaxed" )
				    ? cluster_barrier_operation::arrive_relaxed
				    : cluster_barrier_operation::arrive;
			}
			else if ( modifiers.consume( "wait" ) )
			{
				value.operation = modifiers.consume( "acquire" )
				    ? cluster_barrier_operation::wait_acquire
				    : cluster_barrier_operation::wait;
			}
			else
			{
				return modifiers.required( "barrier operation" );
			}
			value.aligned = modifiers.consume( "aligned" );
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_fence( mnemonic& modifiers, instruction_operation& result )
		{
			cluster_fence value{ fence_semantics::unqualified };
			if ( modifiers.consume( "sc" ) )
			{
				value.semantics = fence_semantics::sequentially_consistent;
			}
			else if ( modifiers.consume( "acq_rel" ) )
			{
				value.semantics = fence_semantics::acquire_release;
			}
			if ( !modifiers.consume( "cluster" ) )
			{
				return modifiers.required( "fence scope" );
			}
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_map(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			map_address value{};
			value.shared_window = modifiers.consume( shared_cluster );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) || !input.comma()
			    || !input.source( value.rank ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_rank(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			cluster_rank_query value{};
			value.shared_window = modifiers.consume( shared_cluster );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma()
			    || !input.source( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_conversion(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			cluster_address_conversion value{};
			value.to_generic = !modifiers.consume( "to" );
			if ( !modifiers.consume( shared_cluster ) )
			{
				return modifiers.required( "memory space" );
			}
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) || !input.comma() )
			{
				return false;
			}
			if ( value.to_generic )
			{
				if ( !input.source( value.source ) )
				{
					return false;
				}
			}
			else
			{
				register_operand source;
				if ( !input.reg( source ) )
				{
					return false;
				}
				value.source = { source.id, source.span };
			}
			result = value;
			return true;
		}

		bool decode_space_test(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			cluster_space_test value{};
			if ( !modifiers.consume( shared_cluster ) )
			{
				return modifiers.required( "memory space" );
			}
			if ( !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.reg( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		struct access_modifiers
		{
			cluster_space space{ cluster_space::generic };
			cluster_order order{};
			cluster_scope scope{};
			cluster_cache cache{};
			std::uint8_t count{ 1 };
		};

		// ISA 9.7.10.8/.11: all orders take vectors, but .cop requires implicit or explicit .weak.
		bool decode_access( mnemonic& modifiers, std::string_view ordering,
		    cluster_order ordered, access_modifiers& result )
		{
			constexpr std::array spaces{
			    std::pair{ shared_cluster, cluster_space::shared_cluster },
			    std::pair{ std::string_view( "global" ), cluster_space::global },
			    std::pair{ std::string_view( "shared" ), cluster_space::shared },
			    std::pair{
			        std::string_view( "shared::cta" ), cluster_space::shared_cta } };
			constexpr std::array<std::string_view, 8> load_cache{
			    "", "ca", "cg", "cs", "lu", "cv", "", "" };
			constexpr std::array<std::string_view, 8> store_cache{
			    "", "", "cg", "cs", "", "", "wb", "wt" };
			const auto& caches
			    = ordered == cluster_order::acquire ? load_cache : store_cache;
			bool spaced = false;
			while (
			    !modifiers.empty() && !parse_scalar_type( modifiers.modifier().text ) )
			{
				const auto text = modifiers.modifier().text;
				const bool vector = text == "v2" || text == "v4";
				const bool uncached = result.cache == cluster_cache::none;
				const auto space = std::ranges::find( spaces, text,
				    &std::pair<std::string_view, cluster_space>::first );
				if ( result.order == cluster_order::plain
				    && ( text == "weak" || ( uncached && text == "volatile" ) ) )
				{
					result.order = text == "weak"
					    ? cluster_order::weak
					    : cluster_order::volatile_access;
				}
				else if ( result.order == cluster_order::plain && uncached
				    && ( text == "relaxed" || text == ordering ) )
				{
					result.order
					    = text == "relaxed" ? cluster_order::relaxed : ordered;
					modifiers.consume( text );
					const auto spelled = modifiers.empty()
					    ? std::nullopt
					    : find_name( scope_names, modifiers.modifier().text );
					if ( !spelled )
					{
						return modifiers.required( "scope" );
					}
					result.scope = static_cast<cluster_scope>( *spelled );
					modifiers.consume( scope_names[ *spelled ] );
					continue;
				}
				else if ( !spaced && space != spaces.end() )
				{
					spaced = true;
					result.space = space->second;
				}
				else if ( result.count == 1 && vector )
				{
					result.count = text == "v2" ? 2 : 4;
				}
				else if ( const auto cache = find_name( caches, text ); cache
				    && uncached
				    && ( result.order == cluster_order::plain
				        || result.order == cluster_order::weak ) )
				{
					result.cache = static_cast<cluster_cache>( *cache );
				}
				else
				{
					return modifiers.unsupported();
				}
				modifiers.consume( text );
			}
			if ( result.space != cluster_space::shared_cluster
			    && result.scope != cluster_scope::cluster )
			{
				return modifiers.missing(
				    "'.shared::cluster' or the '.cluster' scope" );
			}
			return true;
		}

		bool decode_load(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			access_modifiers access;
			cluster_load value{};
			if ( !decode_access( modifiers, "acquire", cluster_order::acquire, access )
			    || !modifiers.type( value.type ) || !modifiers.finish() )
			{
				return false;
			}
			value.state_space = access.space;
			value.order = access.order;
			value.scope = access.scope;
			value.cache = access.cache;
			value.count = access.count;
			if ( value.count == 1 )
			{
				if ( !load_destination( input, value.destination ) )
				{
					return false;
				}
			}
			else if ( !input.vector( value.elements, value.count, false ) )
			{
				return false;
			}
			if ( !input.comma()
			    || !input.address( value.address, memory_space::shared ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_store(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			access_modifiers access;
			cluster_store value{};
			if ( !decode_access( modifiers, "release", cluster_order::release, access )
			    || !modifiers.type( value.type ) || !modifiers.finish() )
			{
				return false;
			}
			value.state_space = access.space;
			value.order = access.order;
			value.scope = access.scope;
			value.cache = access.cache;
			value.count = access.count;
			if ( !input.address( value.address, memory_space::shared )
			    || !input.comma() )
			{
				return false;
			}
			if ( value.count == 1 )
			{
				if ( !store_source( input, value.source ) )
				{
					return false;
				}
			}
			else if ( !input.vector( value.elements, value.count, false ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_shared_atomic(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			cluster_atomic value{};
			value.reduction = modifiers.base() == "red";
			constexpr std::array<std::string_view, 5> orders{
			    "relaxed", "acquire", "release", "acq_rel", "" };
			if ( const auto order = modifiers.empty()
			        ? std::nullopt
			        : find_name( orders, modifiers.modifier().text ) )
			{
				constexpr std::array order_values{ cluster_order::relaxed,
				    cluster_order::acquire, cluster_order::release,
				    cluster_order::acquire_release };
				value.order = order_values[ *order ];
				if ( value.reduction && value.order != cluster_order::relaxed
				    && value.order != cluster_order::release )
				{
					return modifiers.unsupported();
				}
				modifiers.consume( orders[ *order ] );
			}
			if ( const auto scope = modifiers.empty()
			        ? std::nullopt
			        : find_name( scope_names, modifiers.modifier().text ) )
			{
				value.scope = static_cast<cluster_scope>( *scope );
				modifiers.consume( scope_names[ *scope ] );
			}
			if ( !modifiers.consume( shared_cluster ) )
			{
				return modifiers.required( "'.shared::cluster'" );
			}
			const auto operation = modifiers.empty()
			    ? std::nullopt
			    : find_name( operation_names, modifiers.modifier().text );
			if ( !operation
			    || ( value.reduction
			        && ( *operation
			                == std::to_underlying( cluster_atomic_operation::exchange )
			            || *operation
			                == std::to_underlying(
			                    cluster_atomic_operation::compare_exchange ) ) ) )
			{
				return modifiers.required( "atomic operation" );
			}
			value.operation = static_cast<cluster_atomic_operation>( *operation );
			modifiers.consume( operation_names[ *operation ] );
			// PTX ISA 9.7.15.5/9.7.15.6: `.add.noftz` (half precision; .f32 since PTX 9.4).
			value.no_flush = value.operation == cluster_atomic_operation::add
			    && modifiers.consume( "noftz" );
			if ( !modifiers.type( value.type ) || !modifiers.finish() )
			{
				return false;
			}
			if ( !value.reduction )
			{
				register_or_sink destination;
				if ( !input.destination( destination, true ) || !input.comma() )
				{
					return false;
				}
				if ( destination.id )
				{
					value.destination
					    = register_operand{ *destination.id, destination.span };
				}
			}
			if ( !input.address( value.address, memory_space::shared ) || !input.comma()
			    || !input.source( value.value ) )
			{
				return false;
			}
			if ( value.operation == cluster_atomic_operation::compare_exchange )
			{
				value.compare = value.value;
				if ( !input.comma() || !input.source( value.value ) )
				{
					return false;
				}
			}
			result = value;
			return true;
		}

		constexpr std::string_view complete_tx = "mbarrier::complete_tx::bytes";

		bool decode_async_route(
		    mnemonic& modifiers, async_route& route, bool& global, bool weak )
		{
			const auto next
			    = modifiers.empty() ? std::string_view{} : modifiers.modifier().text;
			if ( !weak
			    && ( next == "release" || next == "mmio" || next == "gpu"
			        || next == "sys" ) )
			{
				const bool mmio = modifiers.consume( "mmio" );
				// The ISA also spells the scope first in st.async.sys.release.
				const bool release = modifiers.consume( "release" );
				if ( modifiers.consume( "sys" ) )
				{
					route = mmio ? async_route::mmio_release_sys
					             : async_route::release_sys;
				}
				else if ( !mmio && modifiers.consume( "gpu" ) )
				{
					route = async_route::release_gpu;
				}
				else
				{
					return modifiers.required(
					    mmio ? "'.sys'" : "'.gpu' or '.sys'" );
				}
				if ( !release && !modifiers.consume( "release" ) )
				{
					return modifiers.required( "'.release'" );
				}
				global = modifiers.consume( "global" );
				return true;
			}
			if ( modifiers.base() == "red" )
			{
				if ( !modifiers.consume( "relaxed" ) )
				{
					return modifiers.required( "'.relaxed'" );
				}
				if ( !modifiers.consume( "cluster" ) )
				{
					return modifiers.required( "'.cluster'" );
				}
			}
			route = modifiers.consume( shared_cluster ) ? async_route::cluster
			                                            : async_route::generic_cluster;
			return modifiers.consume( complete_tx )
			    || modifiers.required( "'.mbarrier::complete_tx::bytes'" );
		}

		memory_space async_space( async_route route, bool global )
		{
			if ( route == async_route::cluster )
			{
				return memory_space::shared;
			}
			return global ? memory_space::global : memory_space::generic;
		}

		bool decode_async_store(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			async_store value{};
			modifiers.consume( "async" );
			value.weak = modifiers.consume( "weak" );
			if ( !decode_async_route(
			         modifiers, value.route, value.global, value.weak ) )
			{
				return false;
			}
			const bool barrier = has_async_barrier( value.route );
			const auto space = async_space( value.route, value.global );
			if ( barrier && modifiers.consume( "v2" ) )
			{
				value.count = 2;
			}
			else if ( barrier && modifiers.consume( "v4" ) )
			{
				value.count = 4;
			}
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.address( value.address, space ) || !input.comma() )
			{
				return false;
			}
			if ( value.count == 1 )
			{
				if ( !input.source( value.source ) )
				{
					return false;
				}
			}
			else if ( !input.vector( value.elements, value.count, false ) )
			{
				return false;
			}
			if ( barrier
			    && ( !input.comma() || !input.address( value.barrier, space ) ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_async_reduce(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			async_reduce value{};
			modifiers.consume( "async" );
			if ( !decode_async_route( modifiers, value.route, value.global, false ) )
			{
				return false;
			}
			const bool barrier = has_async_barrier( value.route );
			const auto space = async_space( value.route, value.global );
			const auto operation = modifiers.empty()
			    ? std::nullopt
			    : find_name( operation_names, modifiers.modifier().text );
			if ( !operation
			    || *operation
			        == std::to_underlying( cluster_atomic_operation::exchange )
			    || *operation
			        == std::to_underlying( cluster_atomic_operation::compare_exchange )
			    || ( !barrier
			        && *operation
			            != std::to_underlying( cluster_atomic_operation::add ) ) )
			{
				return modifiers.required( "reduction operation" );
			}
			value.operation = static_cast<cluster_atomic_operation>( *operation );
			modifiers.consume( operation_names[ *operation ] );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.address( value.address, space ) || !input.comma()
			    || !input.source( value.value )
			    || ( barrier
			        && ( !input.comma() || !input.address( value.barrier, space ) ) ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool is_cluster_instruction( std::string_view opcode )
	{
		const auto base = opcode.substr( 0, opcode.find( '.' ) );
		if ( base == "mapa" || base == "getctarank" )
		{
			return true;
		}
		if ( base == "barrier" )
		{
			return opcode == "barrier.cluster"
			    || opcode.starts_with( "barrier.cluster." );
		}
		if ( base == "fence" )
		{
			return opcode == "fence.cluster" || opcode == "fence.sc.cluster"
			    || opcode == "fence.acq_rel.cluster";
		}
		if ( base == "ld" || base == "st" )
		{
			// Outside the cluster window only ordinary scalar transfers use
			// cluster atomics. Wide transfers use the memory family's exact PTX.
			return has_modifier( opcode, shared_cluster )
			    || ( base == "st" && has_modifier( opcode, "async" ) )
			    || ( has_modifier( opcode, "cluster" ) && !opcode.contains( ".L1::" )
			        && !opcode.contains( ".L2::" ) && !has_modifier( opcode, "v2" )
			        && !has_modifier( opcode, "v4" ) && !has_modifier( opcode, "v8" )
			        && !has_modifier( opcode, "b128" ) );
		}
		if ( base == "atom" || base == "red" || base == "cvta" || base == "isspacep" )
		{
			return has_modifier( opcode, shared_cluster )
			    || ( base == "red" && has_modifier( opcode, "async" ) );
		}
		return false;
	}

	bool decode_cluster( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "barrier" )
		{
			return decode_barrier( modifiers, result );
		}
		if ( base == "fence" )
		{
			return decode_fence( modifiers, result );
		}
		if ( base == "mapa" )
		{
			return decode_map( modifiers, input, result );
		}
		if ( base == "getctarank" )
		{
			return decode_rank( modifiers, input, result );
		}
		if ( base == "cvta" )
		{
			return decode_conversion( modifiers, input, result );
		}
		if ( base == "isspacep" )
		{
			return decode_space_test( modifiers, input, result );
		}
		if ( !modifiers.empty() && modifiers.modifier().text == "async" )
		{
			if ( base == "st" )
			{
				return decode_async_store( modifiers, input, result );
			}
			if ( base == "red" )
			{
				return decode_async_reduce( modifiers, input, result );
			}
			return modifiers.unsupported();
		}
		if ( base == "ld" )
		{
			return decode_load( modifiers, input, result );
		}
		if ( base == "st" )
		{
			return decode_store( modifiers, input, result );
		}
		return decode_shared_atomic( modifiers, input, result );
	}
}
