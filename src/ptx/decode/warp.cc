#include "families.hh"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx::decode
{
	namespace
	{
		template <typename Value, std::size_t Count>
		std::optional<Value> select_modifier( mnemonic& modifiers,
		    const std::array<std::pair<std::string_view, Value>, Count>& names )
		{
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			return std::nullopt;
		}

		bool optional_source( context& input, std::optional<operand>& result )
		{
			if ( input.current().kind != token_kind::comma )
			{
				return true;
			}
			return input.comma() && input.source( result.emplace() );
		}

		bool required_register( context& input, register_operand& result )
		{
			register_or_sink value;
			if ( !input.destination( value, false ) )
			{
				return false;
			}
			result = { *value.id, value.span };
			return true;
		}

		std::optional<register_operand> optional_register( const register_or_sink& value )
		{
			if ( value.sink() )
			{
				return std::nullopt;
			}
			return register_operand{ *value.id, value.span };
		}

		bool negatable_predicate( context& input, register_operand& result, bool& negated )
		{
			if ( input.current().kind == token_kind::bang )
			{
				negated = true;
				if ( !input.advance() )
				{
					return false;
				}
			}
			return input.reg( result );
		}

		bool require( mnemonic& modifiers, std::string_view name, std::string_view what )
		{
			return modifiers.consume( name ) || modifiers.required( what );
		}

		std::optional<bool> acquire_or_release( mnemonic& modifiers )
		{
			if ( modifiers.consume( "acquire" ) )
			{
				return true;
			}
			if ( modifiers.consume( "release" ) )
			{
				return false;
			}
			modifiers.required( "'.acquire' or '.release'" );
			return std::nullopt;
		}

		bool decode_barrier_reduce( mnemonic& modifiers, context& input,
		    const barrier_sync& spelled, instruction_operation& result )
		{
			constexpr std::array operations{ std::pair{ std::string_view( "popc" ),
			                                     barrier_reduction::population_count },
			    std::pair{ std::string_view( "and" ), barrier_reduction::all },
			    std::pair{ std::string_view( "or" ), barrier_reduction::any } };
			modifiers.consume( "red" );
			barrier_reduce value{};
			value.spelling = spelled.spelling;
			value.cta = spelled.cta;
			const auto operation = select_modifier( modifiers, operations );
			if ( !operation )
			{
				return modifiers.required( "barrier reduction" );
			}
			value.operation = *operation;
			value.aligned = value.spelling == barrier_spelling::bar
			    || modifiers.consume( "aligned" );
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !required_register( input, value.destination ) || !input.comma()
			    || !input.source( value.barrier ) || !input.comma() )
			{
				return false;
			}
			// A non-negated operand is the count only if another operand follows.
			if ( input.current().kind != token_kind::bang )
			{
				operand next;
				if ( !input.source( next ) )
				{
					return false;
				}
				if ( input.current().kind != token_kind::comma )
				{
					const auto* predicate
					    = std::get_if<register_id>( &next.value );
					if ( !predicate )
					{
						return input.fail(
						    next.span, "expected a predicate register" );
					}
					value.predicate = { *predicate, next.span };
					result = value;
					return true;
				}
				value.thread_count = next;
				if ( !input.comma() )
				{
					return false;
				}
			}
			if ( !negatable_predicate( input, value.predicate, value.negated ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_barrier(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			barrier_sync value{};
			value.spelling = modifiers.base() == "bar" ? barrier_spelling::bar
			                                           : barrier_spelling::barrier;
			if ( value.spelling == barrier_spelling::bar
			    && modifiers.consume( "warp" ) )
			{
				warp_sync warp{};
				if ( !modifiers.consume( "sync" ) )
				{
					return modifiers.required( "'.sync'" );
				}
				if ( !modifiers.finish() || !input.source( warp.member_mask ) )
				{
					return false;
				}
				result = warp;
				return true;
			}
			value.cta = modifiers.consume( "cta" );
			const bool bar = value.spelling == barrier_spelling::bar;
			if ( modifiers.consume( "arrive" ) )
			{
				barrier_arrive arrive{ value.spelling, value.cta,
				    bar || modifiers.consume( "aligned" ), {}, {} };
				if ( !modifiers.finish() || !input.source( arrive.barrier )
				    || !input.comma() || !input.source( arrive.thread_count ) )
				{
					return false;
				}
				result = arrive;
				return true;
			}
			if ( !modifiers.empty() && modifiers.modifier().text == "red" )
			{
				return decode_barrier_reduce( modifiers, input, value, result );
			}
			if ( !modifiers.consume( "sync" ) )
			{
				return modifiers.required( "barrier operation" );
			}
			value.aligned = bar || modifiers.consume( "aligned" );
			if ( !modifiers.finish() || !input.source( value.barrier )
			    || !optional_source( input, value.thread_count ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool finish_special_fence(
		    mnemonic& modifiers, special_fence_kind kind, instruction_operation& result )
		{
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = special_fence{ kind };
			return true;
		}

		bool decode_membar( mnemonic& modifiers, instruction_operation& result )
		{
			if ( modifiers.consume( "proxy" ) )
			{
				if ( modifiers.consume( "alias" ) )
				{
					return finish_special_fence( modifiers,
					    special_fence_kind::membar_proxy_alias, result );
				}
				if ( modifiers.consume( "async" ) )
				{
					return finish_special_fence( modifiers,
					    special_fence_kind::membar_proxy_async, result );
				}
				return modifiers.required( "proxy kind" );
			}
			constexpr std::array levels{
			    std::pair{ std::string_view( "cta" ), fence_scope::cta },
			    std::pair{ std::string_view( "gl" ), fence_scope::gpu },
			    std::pair{ std::string_view( "sys" ), fence_scope::system } };
			const auto scope = select_modifier( modifiers, levels );
			if ( !scope )
			{
				return modifiers.required( "membar level" );
			}
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = memory_fence{ fence_semantics::membar, *scope };
			return true;
		}

		bool decode_proxy_kind( mnemonic& modifiers, instruction_operation& result )
		{
			using enum special_fence_kind;
			if ( modifiers.consume( "alias" ) )
			{
				if ( modifiers.empty() )
				{
					result = special_fence{ proxy_alias };
					return true;
				}
				const auto acquire = acquire_or_release( modifiers );
				if ( !acquire || !require( modifiers, "sys", "'.sys'" ) )
				{
					return false;
				}
				return finish_special_fence( modifiers,
				    *acquire ? proxy_alias_acquire : proxy_alias_release, result );
			}
			if ( modifiers.consume( "async::generic" ) )
			{
				const auto acquire = acquire_or_release( modifiers );
				if ( !acquire )
				{
					return false;
				}
				special_fence_kind kind = async_generic_acquire_shared_cluster;
				if ( *acquire )
				{
					if ( !require( modifiers, "sync_restrict::shared::cluster",
					         "'.sync_restrict::shared::cluster'" ) )
					{
						return false;
					}
				}
				else if ( modifiers.consume( "sync_restrict::shared::cta" ) )
				{
					kind = async_generic_release_shared_cta;
				}
				else if ( modifiers.consume(
				              "sync_restrict::shared::cluster::read" ) )
				{
					kind = async_generic_release_shared_cluster_read;
				}
				else
				{
					return modifiers.required( "synchronization restriction" );
				}
				if ( !require( modifiers, "cluster", "'.cluster'" ) )
				{
					return false;
				}
				return finish_special_fence( modifiers, kind, result );
			}
			struct fabric_kind
			{
				std::string_view name;
				special_fence_kind acquire;
				special_fence_kind release;
			};
			constexpr std::array fabric_kinds{
			    fabric_kind{
			        "generic::fabric", generic_fabric_acquire, generic_fabric_release },
			    fabric_kind{
			        "fabric::generic", fabric_generic_acquire, fabric_generic_release },
			    fabric_kind{
			        "fabric::fabric", fabric_fabric_acquire, fabric_fabric_release } };
			for ( const auto& [ name, acquire_kind, release_kind ] : fabric_kinds )
			{
				if ( !modifiers.consume( name ) )
				{
					continue;
				}
				if ( !require( modifiers, "alias", "'.alias'" ) )
				{
					return false;
				}
				const auto acquire = acquire_or_release( modifiers );
				if ( !acquire || !require( modifiers, "sys", "'.sys'" ) )
				{
					return false;
				}
				return finish_special_fence(
				    modifiers, *acquire ? acquire_kind : release_kind, result );
			}
			return modifiers.required( "proxy kind" );
		}

		bool decode_fence(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			using enum special_fence_kind;
			if ( modifiers.consume( "proxy" ) )
			{
				// fence.proxy.async{.space} and fence.proxy.tensormap::generic belong to the
				// bulk family.
				if ( !modifiers.empty() && modifiers.modifier().text == "async" )
				{
					return decode_proxy_fence( modifiers, result );
				}
				if ( !modifiers.empty()
				    && modifiers.modifier().text == "tensormap::generic" )
				{
					return decode_tensormap_fence( modifiers, input, result );
				}
				return decode_proxy_kind( modifiers, result );
			}
			if ( modifiers.consume( "mbarrier_init" ) )
			{
				if ( !require( modifiers, "release", "'.release'" )
				    || !require( modifiers, "cluster", "'.cluster'" ) )
				{
					return false;
				}
				return finish_special_fence( modifiers, mbarrier_init, result );
			}
			if ( modifiers.consume( "alias" ) )
			{
				if ( !require( modifiers, "sync_restrict::read",
				         "'.sync_restrict::read'" )
				    || !require( modifiers, "release", "'.release'" )
				    || !require( modifiers, "sys", "'.sys'" ) )
				{
					return false;
				}
				return finish_special_fence(
				    modifiers, alias_read_release, result );
			}
			constexpr std::array semantics{
			    std::pair{ std::string_view( "sc" ),
			        fence_semantics::sequentially_consistent },
			    std::pair{
			        std::string_view( "acq_rel" ), fence_semantics::acquire_release },
			    std::pair{ std::string_view( "acquire" ), fence_semantics::acquire },
			    std::pair{ std::string_view( "release" ), fence_semantics::release } };
			const auto order = select_modifier( modifiers, semantics )
			                       .value_or( fence_semantics::unqualified );
			// PTX ISA 9.7.15.4: .sync_restrict::shared::cluster needs .acquire and
			// .sync_restrict::shared::cta .release, both at .cluster scope.
			const auto restricted = order == fence_semantics::acquire
			    ? modifiers.consume( "sync_restrict::shared::cluster" )
			    : order == fence_semantics::release
			        && modifiers.consume( "sync_restrict::shared::cta" );
			if ( restricted )
			{
				if ( !require( modifiers, "cluster", "'.cluster'" ) )
				{
					return false;
				}
				return finish_special_fence( modifiers,
				    order == fence_semantics::acquire ? acquire_shared_cluster
				                                      : release_shared_cta,
				    result );
			}
			constexpr std::array scopes{
			    std::pair{ std::string_view( "cta" ), fence_scope::cta },
			    std::pair{ std::string_view( "gpu" ), fence_scope::gpu },
			    std::pair{ std::string_view( "sys" ), fence_scope::system } };
			auto scope = select_modifier( modifiers, scopes );
			// The cluster family decodes .cluster fences with .sc, .acq_rel or no semantics.
			if ( !scope
			    && ( order == fence_semantics::acquire
			        || order == fence_semantics::release )
			    && modifiers.consume( "cluster" ) )
			{
				scope = fence_scope::cluster;
			}
			if ( !scope )
			{
				return modifiers.required( "fence scope" );
			}
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = memory_fence{ order, *scope };
			return true;
		}

		bool decode_shuffle(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			constexpr std::array modes{
			    std::pair{ std::string_view( "up" ), shuffle_mode::up },
			    std::pair{ std::string_view( "down" ), shuffle_mode::down },
			    std::pair{ std::string_view( "bfly" ), shuffle_mode::butterfly },
			    std::pair{ std::string_view( "idx" ), shuffle_mode::index } };
			shuffle value{};
			if ( !modifiers.consume( "sync" ) )
			{
				return modifiers.required( "'.sync'" );
			}
			const auto mode = select_modifier( modifiers, modes );
			if ( !mode )
			{
				return modifiers.required( "shuffle mode" );
			}
			value.mode = *mode;
			std::optional<register_or_sink> in_range;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !required_register( input, value.destination )
			    || !input.second_destination( in_range, true ) || !input.comma()
			    || !input.source( value.value ) || !input.comma()
			    || !input.source( value.lane ) || !input.comma()
			    || !input.source( value.control ) || !input.comma()
			    || !input.source( value.member_mask ) )
			{
				return false;
			}
			if ( in_range )
			{
				value.in_range = optional_register( *in_range );
			}
			result = value;
			return true;
		}

		bool decode_vote(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			constexpr std::array modes{
			    std::pair{ std::string_view( "all" ), vote_mode::all },
			    std::pair{ std::string_view( "any" ), vote_mode::any },
			    std::pair{ std::string_view( "uni" ), vote_mode::uniform },
			    std::pair{ std::string_view( "ballot" ), vote_mode::ballot } };
			vote value{};
			if ( !modifiers.consume( "sync" ) )
			{
				return modifiers.required( "'.sync'" );
			}
			const auto mode = select_modifier( modifiers, modes );
			if ( !mode )
			{
				return modifiers.required( "vote mode" );
			}
			value.mode = *mode;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !required_register( input, value.destination ) || !input.comma() )
			{
				return false;
			}
			if ( input.current().kind == token_kind::bang )
			{
				value.negated = true;
				if ( !input.advance() )
				{
					return false;
				}
			}
			if ( !input.reg( value.predicate ) || !input.comma()
			    || !input.source( value.member_mask ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_active_mask(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			active_mask value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !required_register( input, value.destination ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_reduce(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			constexpr std::array operations{
			    std::pair{ std::string_view( "add" ), warp_reduction::add },
			    std::pair{ std::string_view( "min" ), warp_reduction::minimum },
			    std::pair{ std::string_view( "max" ), warp_reduction::maximum },
			    std::pair{ std::string_view( "and" ), warp_reduction::bitwise_and },
			    std::pair{ std::string_view( "or" ), warp_reduction::bitwise_or },
			    std::pair{ std::string_view( "xor" ), warp_reduction::bitwise_xor } };
			reduce_sync value{};
			if ( !modifiers.consume( "sync" ) )
			{
				return modifiers.required( "'.sync'" );
			}
			const auto operation = select_modifier( modifiers, operations );
			if ( !operation )
			{
				return modifiers.required( "reduction operation" );
			}
			value.operation = *operation;
			if ( value.operation == warp_reduction::minimum
			    || value.operation == warp_reduction::maximum )
			{
				value.absolute = modifiers.consume( "abs" );
				value.nan = modifiers.consume( "NaN" );
			}
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !required_register( input, value.destination ) || !input.comma()
			    || !input.source( value.value ) || !input.comma()
			    || !input.source( value.member_mask ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_elect(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			elect_sync value{};
			if ( !modifiers.consume( "sync" ) )
			{
				return modifiers.required( "'.sync'" );
			}
			register_or_sink destination;
			std::optional<register_or_sink> elected;
			if ( !modifiers.finish() || !input.destination( destination, true )
			    || !input.second_destination( elected, false ) )
			{
				return false;
			}
			if ( !elected )
			{
				return input.fail(
				    destination.span, "expected a '|' predicate destination" );
			}
			value.destination = optional_register( destination );
			value.elected = { *elected->id, elected->span };
			if ( !input.comma() || !input.source( value.member_mask ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_match(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			match_sync value{};
			if ( modifiers.consume( "all" ) )
			{
				value.all = true;
			}
			else if ( !modifiers.consume( "any" ) )
			{
				return modifiers.required( "match mode" );
			}
			if ( !modifiers.consume( "sync" ) )
			{
				return modifiers.required( "'.sync'" );
			}
			register_or_sink destination;
			std::optional<register_or_sink> predicate;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.destination( destination, value.all ) )
			{
				return false;
			}
			if ( value.all )
			{
				if ( !input.second_destination( predicate, true ) )
				{
					return false;
				}
				if ( destination.sink() && ( !predicate || predicate->sink() ) )
				{
					return input.fail(
					    predicate ? predicate->span : destination.span,
					    "at most one destination of 'match.all' may be the "
					    "sink symbol "
					    "'_'" );
				}
				if ( predicate )
				{
					value.predicate = optional_register( *predicate );
				}
			}
			value.destination = optional_register( destination );
			if ( !input.comma() || !input.source( value.value ) || !input.comma()
			    || !input.source( value.member_mask ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_performance_event(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			performance_event value{};
			value.mask = modifiers.consume( "mask" );
			if ( !modifiers.finish() || !input.source( value.value ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_register_limit(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			register_limit value{};
			value.increase = modifiers.consume( "inc" );
			if ( !value.increase && !modifiers.consume( "dec" ) )
			{
				return modifiers.required( "'.inc' or '.dec'" );
			}
			if ( !require( modifiers, "sync", "'.sync'" )
			    || !require( modifiers, "aligned", "'.aligned'" )
			    || !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.source( value.count ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_layout_check(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			mbarrier_layout_check value{};
			if ( !require( modifiers, "check_layout", "'.check_layout'" ) )
			{
				return false;
			}
			value.v1 = modifiers.consume( "layout::v1" );
			if ( !value.v1 && !modifiers.consume( "layout::v0" ) )
			{
				return modifiers.required( "mbarrier layout" );
			}
			if ( modifiers.consume( "shared::cta" ) )
			{
				value.space = memory_space::shared;
			}
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !required_register( input, value.destination ) || !input.comma()
			    || !input.address( value.barrier, value.space ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_warp( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "bar" || base == "barrier" )
		{
			return decode_barrier( modifiers, input, result );
		}
		if ( base == "membar" )
		{
			return decode_membar( modifiers, result );
		}
		if ( base == "fence" )
		{
			return decode_fence( modifiers, input, result );
		}
		if ( base == "pmevent" )
		{
			return decode_performance_event( modifiers, input, result );
		}
		if ( base == "setmaxnreg" )
		{
			return decode_register_limit( modifiers, input, result );
		}
		if ( base == "mbarrier" )
		{
			return decode_layout_check( modifiers, input, result );
		}
		if ( base == "shfl" )
		{
			return decode_shuffle( modifiers, input, result );
		}
		if ( base == "vote" )
		{
			return decode_vote( modifiers, input, result );
		}
		if ( base == "activemask" )
		{
			return decode_active_mask( modifiers, input, result );
		}
		if ( base == "redux" )
		{
			return decode_reduce( modifiers, input, result );
		}
		if ( base == "match" )
		{
			return decode_match( modifiers, input, result );
		}
		if ( base == "elect" )
		{
			return decode_elect( modifiers, input, result );
		}
		if ( base == "griddepcontrol" )
		{
			grid_dependency_control value{};
			value.wait = modifiers.consume( "wait" );
			if ( !value.wait && !modifiers.consume( "launch_dependents" ) )
			{
				return modifiers.required( "griddepcontrol action" );
			}
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = value;
			return true;
		}
		if ( base == "nanosleep" )
		{
			nanosleep value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.source( value.duration ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		if ( !modifiers.finish() )
		{
			return false;
		}
		if ( base == "exit" )
		{
			result = exit_thread{};
		}
		else if ( base == "trap" )
		{
			result = trap{};
		}
		else
		{
			result = breakpoint{};
		}
		return true;
	}
}
