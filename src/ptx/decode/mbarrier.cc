// Multicast arrivals: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
#include "families.hh"

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		enum class barrier_operation : std::uint8_t
		{
			init,
			invalidate,
			arrive,
			arrive_drop,
			test_wait,
			try_wait,
			pending_count,
			expect_tx,
			complete_tx,
		};

		std::optional<barrier_operation> operation( mnemonic& modifiers )
		{
			constexpr std::pair<std::string_view, barrier_operation> names[]{
			    { "init", barrier_operation::init },
			    { "inval", barrier_operation::invalidate },
			    { "arrive", barrier_operation::arrive },
			    { "arrive_drop", barrier_operation::arrive_drop },
			    { "test_wait", barrier_operation::test_wait },
			    { "try_wait", barrier_operation::try_wait },
			    { "pending_count", barrier_operation::pending_count },
			    { "expect_tx", barrier_operation::expect_tx },
			    { "complete_tx", barrier_operation::complete_tx } };
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			return std::nullopt;
		}

		// Only arrivals without .noComplete and tx-count operations accept .shared::cluster.
		void decode_space( mnemonic& modifiers, memory_space& space, bool& cta_qualifier,
		    bool* cluster_space )
		{
			if ( modifiers.consume( "shared" ) )
			{
				space = memory_space::shared;
			}
			else if ( modifiers.consume( "shared::cta" ) )
			{
				space = memory_space::shared;
				cta_qualifier = true;
			}
			else if ( cluster_space != nullptr
			    && modifiers.consume( "shared::cluster" ) )
			{
				space = memory_space::shared;
				*cluster_space = true;
			}
		}

		bool space_and_type( mnemonic& modifiers, memory_space& space, bool& cta_qualifier,
		    scalar_type& type, bool* cluster_space = nullptr )
		{
			decode_space( modifiers, space, cta_qualifier, cluster_space );
			return modifiers.type( type ) && modifiers.finish();
		}

		// .sem and .scope must appear together.
		bool order( mnemonic& modifiers, barrier_order& result )
		{
			constexpr std::pair<std::string_view, barrier_semantics> semantics[]{
			    { "release", barrier_semantics::release },
			    { "acquire", barrier_semantics::acquire },
			    { "relaxed", barrier_semantics::relaxed } };
			if ( modifiers.empty() )
			{
				return true;
			}
			const auto start = modifiers.modifier().span;
			for ( const auto& [ name, value ] : semantics )
			{
				if ( modifiers.consume( name ) )
				{
					result.semantics = value;
					break;
				}
			}
			if ( result.semantics == barrier_semantics::implied )
			{
				return true;
			}
			if ( modifiers.empty() )
			{
				return modifiers.missing( "mbarrier scope" );
			}
			const auto end = modifiers.modifier().span;
			if ( modifiers.consume( "cluster" ) )
			{
				result.scope = barrier_scope::cluster;
			}
			else if ( !modifiers.consume( "cta" ) )
			{
				return modifiers.required( "mbarrier scope" );
			}
			result.span = { start.offset, end.offset + end.length - start.offset };
			return true;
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

		bool optional_source( context& input, std::optional<operand>& result )
		{
			if ( input.current().kind != token_kind::comma )
			{
				return true;
			}
			return input.comma() && input.source( result.emplace() );
		}

		bool decode_arrive(
		    mnemonic& modifiers, context& input, bool drop, instruction_operation& result )
		{
			mbarrier_arrive value{};
			value.drop = drop;
			value.expect_tx = modifiers.consume( "expect_tx" );
			value.no_complete = !value.expect_tx && modifiers.consume( "noComplete" );
			if ( !order( modifiers, value.order ) )
			{
				return false;
			}
			decode_space( modifiers, value.space, value.cta_qualifier,
			    value.no_complete ? nullptr : &value.cluster_space );
			const bool multicast = !value.no_complete
			    && ( value.space == memory_space::generic || value.cluster_space )
			    && modifiers.consume( "multicast::cluster::32b" );
			register_or_sink state;
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.destination( state, true ) || !input.comma()
			    || !input.address( value.barrier, value.space ) )
			{
				return false;
			}
			if ( state.id )
			{
				value.state = register_operand{ *state.id, state.span };
			}
			if ( value.no_complete || value.expect_tx || multicast )
			{
				if ( !input.comma() || !input.source( value.count.emplace() ) )
				{
					return false;
				}
			}
			else if ( !optional_source( input, value.count ) )
			{
				return false;
			}
			if ( multicast )
			{
				// A single trailing operand is the required mask, not a count.
				if ( !value.expect_tx && input.current().kind != token_kind::comma )
				{
					value.cta_mask.swap( value.count );
				}
				else if ( !input.comma()
				    || !input.source( value.cta_mask.emplace() ) )
				{
					return false;
				}
			}
			result = value;
			return true;
		}

		bool decode_wait( mnemonic& modifiers, context& input, bool blocking,
		    instruction_operation& result )
		{
			mbarrier_test_wait value{};
			value.blocking = blocking;
			value.parity = modifiers.consume( "parity" );
			if ( !order( modifiers, value.order )
			    || !space_and_type(
			        modifiers, value.space, value.cta_qualifier, value.type )
			    || !required_register( input, value.destination ) || !input.comma()
			    || !input.address( value.barrier, value.space ) || !input.comma()
			    || !input.source( value.phase ) )
			{
				return false;
			}
			if ( blocking && !optional_source( input, value.time_hint ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_mbarrier( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto kind = operation( modifiers );
		if ( !kind )
		{
			return modifiers.required( "mbarrier operation" );
		}
		switch ( *kind )
		{
		case barrier_operation::init:
		{
			mbarrier_init value{};
			if ( !space_and_type(
			         modifiers, value.space, value.cta_qualifier, value.type )
			    || !input.address( value.barrier, value.space ) || !input.comma()
			    || !input.source( value.count ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		case barrier_operation::invalidate:
		{
			mbarrier_invalidate value{};
			if ( !space_and_type(
			         modifiers, value.space, value.cta_qualifier, value.type )
			    || !input.address( value.barrier, value.space ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		case barrier_operation::arrive:
		case barrier_operation::arrive_drop:
			return decode_arrive(
			    modifiers, input, *kind == barrier_operation::arrive_drop, result );
		case barrier_operation::test_wait:
		case barrier_operation::try_wait:
			return decode_wait(
			    modifiers, input, *kind == barrier_operation::try_wait, result );
		case barrier_operation::expect_tx:
		case barrier_operation::complete_tx:
		{
			mbarrier_transaction value{};
			value.complete = *kind == barrier_operation::complete_tx;
			if ( !order( modifiers, value.order )
			    || !space_and_type( modifiers, value.space, value.cta_qualifier,
			        value.type, &value.cluster_space )
			    || !input.address( value.barrier, value.space ) || !input.comma()
			    || !input.source( value.count ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		case barrier_operation::pending_count:
		{
			mbarrier_pending_count value{};
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !required_register( input, value.destination ) || !input.comma()
			    || !input.source( value.state ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		}
		std::unreachable();
	}
}
