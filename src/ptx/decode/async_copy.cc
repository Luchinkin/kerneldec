#include "families.hh"

#include <optional>

namespace kerneldec::ptx::decode
{
	namespace
	{
		bool decode_arrive(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			async_copy_arrive value{};
			if ( !modifiers.consume( "arrive" ) )
			{
				return modifiers.required( "'.arrive'" );
			}
			value.no_increment = modifiers.consume( "noinc" );
			if ( modifiers.consume( "shared" ) )
			{
				value.space = memory_space::shared;
			}
			else if ( modifiers.consume( "shared::cta" ) )
			{
				value.space = memory_space::shared;
				value.cta_qualifier = true;
			}
			if ( !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.address( value.barrier, value.space ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_copy(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			async_copy value{};
			if ( modifiers.empty() )
			{
				return modifiers.missing( "cache operator" );
			}
			value.cache_span = modifiers.modifier().span;
			if ( modifiers.consume( "cg" ) )
			{
				value.global_level = true;
			}
			else if ( !modifiers.consume( "ca" ) )
			{
				return modifiers.required( "cache operator" );
			}
			if ( modifiers.consume( "shared::cta" ) )
			{
				value.cta_qualifier = true;
			}
			else if ( !modifiers.consume( "shared" ) )
			{
				return modifiers.required( "'.shared'" );
			}
			if ( !modifiers.consume( "global" ) )
			{
				return modifiers.required( "'.global'" );
			}
			value.hinted = modifiers.consume( "L2::cache_hint" );
			if ( modifiers.consume( "L2::64B" ) )
			{
				value.prefetch_size = 64;
			}
			else if ( modifiers.consume( "L2::128B" ) )
			{
				value.prefetch_size = 128;
			}
			else if ( modifiers.consume( "L2::256B" ) )
			{
				value.prefetch_size = 256;
			}
			if ( !modifiers.finish()
			    || !input.address( value.destination, memory_space::shared )
			    || !input.comma()
			    || !input.address( value.source, memory_space::global )
			    || !input.comma() || !input.literal( value.copy_size ) )
			{
				return false;
			}
			// With .L2::cache_hint the last operand is the cache policy.
			std::optional<operand> first;
			std::optional<operand> second;
			if ( input.current().kind == token_kind::comma
			    && ( !input.comma() || !input.source( first.emplace() ) ) )
			{
				return false;
			}
			if ( value.hinted && first && input.current().kind == token_kind::comma
			    && ( !input.comma() || !input.source( second.emplace() ) ) )
			{
				return false;
			}
			if ( value.hinted )
			{
				if ( !first )
				{
					return input.fail( input.current().span, "expected ','" );
				}
				value.policy = second ? second : first;
				value.extra = second ? first : std::nullopt;
			}
			else
			{
				value.extra = first;
			}
			result = value;
			return true;
		}
	}

	bool decode_async_copy( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.consume( "reduce" ) )
		{
			return decode_bulk_reduce( modifiers, input, result );
		}
		if ( !modifiers.consume( "async" ) )
		{
			return modifiers.required( "'.async'" );
		}
		if ( modifiers.consume( "bulk" ) )
		{
			return decode_bulk( modifiers, input, result );
		}
		if ( modifiers.consume( "commit_group" ) )
		{
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = async_copy_commit{};
			return true;
		}
		if ( modifiers.consume( "wait_all" ) )
		{
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = async_copy_wait{};
			return true;
		}
		if ( modifiers.consume( "wait_group" ) )
		{
			async_copy_wait value{};
			if ( !modifiers.finish() || !input.literal( value.pending.emplace() ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		if ( modifiers.consume( "mbarrier" ) )
		{
			return decode_arrive( modifiers, input, result );
		}
		return decode_copy( modifiers, input, result );
	}
}
