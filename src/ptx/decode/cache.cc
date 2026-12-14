#include "families.hh"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array<std::string_view, 4> priorities{ "L2::evict_last",
		    "L2::evict_normal", "L2::evict_first", "L2::evict_unchanged" };

		std::optional<eviction_priority> parse_priority( const mnemonic& modifiers )
		{
			if ( modifiers.empty() )
			{
				return std::nullopt;
			}
			const auto text = modifiers.modifier().text;
			for ( std::size_t index = 0; index < priorities.size(); ++index )
			{
				if ( text == priorities[ index ] )
				{
					return static_cast<eviction_priority>( index );
				}
			}
			return std::nullopt;
		}

		bool consume_priority( mnemonic& modifiers, eviction_priority priority )
		{
			return modifiers.consume(
			    priorities[ static_cast<std::size_t>( priority ) ] );
		}

		bool decode_prefetch(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			prefetch value{};
			value.space = memory_space::generic;
			value.uniform = modifiers.base() == "prefetchu";
			if ( !value.uniform )
			{
				if ( modifiers.consume( "global" ) )
				{
					value.space = memory_space::global;
				}
				else if ( modifiers.consume( "local" ) )
				{
					value.space = memory_space::local;
				}
				else if ( modifiers.consume( "const" ) )
				{
					value.space = memory_space::constant;
				}
				else if ( modifiers.consume( "param" ) )
				{
					value.space = memory_space::param;
				}
			}
			const bool tensormap_space = value.space == memory_space::constant
			    || value.space == memory_space::param;
			const bool data_space = !value.uniform && !tensormap_space;
			const bool global_space = value.space == memory_space::global;
			if ( !tensormap_space && modifiers.consume( "L1" ) )
			{
				value.level = prefetch_level::level1;
			}
			else if ( data_space && modifiers.consume( "L2" ) )
			{
				value.level = prefetch_level::level2;
			}
			else if ( data_space && global_space
			    && modifiers.consume( "L2::evict_last" ) )
			{
				value.level = prefetch_level::level2_evict_last;
			}
			else if ( data_space && global_space
			    && modifiers.consume( "L2::evict_normal" ) )
			{
				value.level = prefetch_level::level2_evict_normal;
			}
			else if ( data_space && value.space != memory_space::local
			    && modifiers.consume( "L1::32B" ) )
			{
				if ( !modifiers.consume( "valid_addr" ) )
				{
					return modifiers.required( "'.valid_addr'" );
				}
				value.level = prefetch_level::level1_32_bytes;
			}
			else if ( !value.uniform && !global_space
			    && value.space != memory_space::local
			    && modifiers.consume( "tensormap" ) )
			{
				value.level = prefetch_level::tensormap;
			}
			else
			{
				return modifiers.required( "cache level" );
			}
			if ( !modifiers.finish() || !input.address( value.address, value.space ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_apply_priority(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			apply_priority value{};
			value.space = modifiers.consume( "global" ) ? memory_space::global
			                                            : memory_space::generic;
			if ( !modifiers.consume( "L2::evict_normal" ) )
			{
				return modifiers.required( "eviction priority" );
			}
			if ( !modifiers.finish() || !input.address( value.address, value.space )
			    || !input.comma() || !input.source( value.size ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool expect( context& input, token_kind kind, std::string_view what )
		{
			if ( input.current().kind != kind )
			{
				return input.fail(
				    input.current().span, "expected " + std::string( what ) );
			}
			return input.advance();
		}

		bool decode_priorities( mnemonic& modifiers, create_policy& value )
		{
			const auto primary = parse_priority( modifiers );
			if ( !primary )
			{
				return modifiers.required( "eviction priority" );
			}
			value.primary = *primary;
			consume_priority( modifiers, *primary );
			const auto secondary = parse_priority( modifiers );
			if ( secondary
			    && ( *secondary == eviction_priority::evict_first
			        || *secondary == eviction_priority::evict_unchanged ) )
			{
				value.secondary = secondary;
				consume_priority( modifiers, *secondary );
			}
			return true;
		}

		bool decode_create_policy(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			create_policy value;
			if ( modifiers.consume( "fractional" ) )
			{
				value.kind = policy_kind::fractional;
			}
			else if ( modifiers.consume( "range" ) )
			{
				value.kind = policy_kind::range;
				if ( modifiers.consume( "global" ) )
				{
					value.space = memory_space::global;
				}
				else if ( modifiers.consume( "fabric" ) )
				{
					value.kind = policy_kind::fabric_range;
				}
			}
			else if ( modifiers.consume( "cvt" ) )
			{
				value.kind = policy_kind::convert;
				if ( !modifiers.consume( "L2" ) )
				{
					return modifiers.required( "cache level" );
				}
			}
			else
			{
				return modifiers.required( "policy kind" );
			}
			if ( ( value.kind != policy_kind::convert
			         && !decode_priorities( modifiers, value ) )
			    || !modifiers.type( value.type ) || !modifiers.finish()
			    || !input.reg( value.destination ) )
			{
				return false;
			}
			switch ( value.kind )
			{
			case policy_kind::fractional:
				if ( input.current().kind == token_kind::comma )
				{
					value.fraction.emplace();
					if ( !input.comma() || !input.source( *value.fraction ) )
					{
						return false;
					}
				}
				break;
			case policy_kind::range:
				if ( !input.comma() || !input.address( value.address, value.space )
				    || !input.comma() || !input.source( value.primary_size )
				    || !input.comma() || !input.source( value.total_size ) )
				{
					return false;
				}
				break;
			case policy_kind::fabric_range:
				if ( !input.comma()
				    || !expect( input, token_kind::left_bracket, "'['" )
				    || !input.reg( value.endpoint ) || !input.comma()
				    || !input.reg( value.offset )
				    || !expect( input, token_kind::right_bracket, "']'" )
				    || !input.comma() || !input.source( value.primary_size )
				    || !input.comma() || !input.source( value.total_size ) )
				{
					return false;
				}
				break;
			case policy_kind::convert:
				if ( !input.comma() || !input.source( value.source ) )
				{
					return false;
				}
				break;
			}
			result = value;
			return true;
		}
	}

	bool decode_cache( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "applypriority" )
		{
			return decode_apply_priority( modifiers, input, result );
		}
		if ( base == "createpolicy" )
		{
			return decode_create_policy( modifiers, input, result );
		}
		return decode_prefetch( modifiers, input, result );
	}
}
