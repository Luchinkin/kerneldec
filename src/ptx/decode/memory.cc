#include "memory.hh"

#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx::decode
{
	namespace
	{
		struct access_syntax
		{
			std::span<const std::string_view> cache_operators;
			std::string_view ordering;
			unsigned non_coherent{};
			unsigned non_coherent_cache{};
			unsigned volatile_access{};
			unsigned relaxed{};
			unsigned ordered{};
		};

		constexpr std::array<std::string_view, 5> load_cache_operators{
		    "ca", "cg", "cs", "lu", "cv" };
		constexpr std::array<std::string_view, 4> store_cache_operators{
		    "wb", "cg", "cs", "wt" };
		constexpr std::array<std::string_view, 4> scopes{ "cta", "gpu", "sys", "cluster" };
		constexpr std::array<std::string_view, 5> level1_evictions{ "L1::evict_normal",
		    "L1::evict_first", "L1::evict_last", "L1::no_allocate", "L1::evict_unchanged" };
		constexpr std::array<std::string_view, 3> level2_evictions{
		    "L2::evict_normal", "L2::evict_first", "L2::evict_last" };

		constexpr access_syntax load_syntax{ load_cache_operators, "acquire",
		    std::to_underlying( load_access::non_coherent ),
		    std::to_underlying( load_access::cache_all_non_coherent ),
		    std::to_underlying( load_access::volatile_access ),
		    std::to_underlying( load_access::relaxed_cta ),
		    std::to_underlying( load_access::acquire_cta ) };
		constexpr access_syntax store_syntax{ store_cache_operators, "release", 0, 0,
		    std::to_underlying( store_access::volatile_access ),
		    std::to_underlying( store_access::relaxed_cta ),
		    std::to_underlying( store_access::release_cta ) };

		struct access_result
		{
			memory_space space{ memory_space::generic };
			bool cta_qualifier{};
			parameter_window window{};
			unsigned access{};
			std::uint8_t count{ 1 };
			token space_token{};
			token access_token{};
			level1_eviction level1{};
			level2_eviction level2{};
			token level2_token{};
			bool explicit_weak{};
			bool mmio{};
			bool readonly_proxy{};
			std::uint16_t prefetch_size{};
			bool cache_hint{};
			token hint_token{};

			[[nodiscard]] bool hinted() const noexcept
			{
				return level1 != level1_eviction::none
				    || level2 != level2_eviction::none || prefetch_size != 0
				    || cache_hint;
			}

			void hint( const token& modifier )
			{
				if ( !hinted() )
				{
					hint_token = modifier;
				}
			}
		};

		std::size_t find( std::span<const std::string_view> names, std::string_view text )
		{
			return static_cast<std::size_t>(
			    std::ranges::find( names, text ) - names.begin() );
		}

		bool unsupported( context& input, const token& modifier )
		{
			return input.fail( modifier.span,
			    "unsupported modifier '." + std::string( modifier.text ) + "'" );
		}

		// PTX ISA 9.7.10.8/9/11: .nc requires .global. Cache operators also work
		// on other spaces, but eviction, prefetch and policy hints require global memory.
		bool check_access( context& input, const access_syntax& syntax,
		    const access_result& result, bool store )
		{
			const auto space = result.space;
			const bool global
			    = space == memory_space::global || space == memory_space::generic;
			if ( store && space == memory_space::constant )
			{
				return unsupported( input, result.space_token );
			}
			const bool nc = syntax.non_coherent != 0
			    && result.access >= syntax.non_coherent
			    && result.access < syntax.volatile_access;
			if ( ( nc && space != memory_space::global ) || ( result.mmio && !global )
			    || ( result.access >= syntax.relaxed && !global
			        && space != memory_space::shared )
			    || ( result.access == syntax.volatile_access
			        && space == memory_space::constant ) )
			{
				return unsupported( input, result.access_token );
			}
			if ( !result.hinted() )
			{
				return true;
			}
			const bool cache = result.access > 1
			    && result.access < syntax.volatile_access
			    && result.access != syntax.non_coherent;
			const bool priority = result.level1 != level1_eviction::none
			    || result.level2 != level2_eviction::none;
			if ( !global || result.mmio || ( cache && priority )
			    || ( result.access == syntax.volatile_access
			        && ( priority || result.cache_hint ) ) )
			{
				return unsupported( input, result.hint_token );
			}
			return true;
		}

		bool wide_vector( const access_result& access, scalar_type type )
		{
			return ( access.count == 8 && type.bits == 32 )
			    || ( access.count == 4 && type.bits == 64 );
		}

		bool check_priority( context& input, const access_result& access, scalar_type type )
		{
			return access.level2 == level2_eviction::none || wide_vector( access, type )
			    || unsupported( input, access.level2_token );
		}

		// `.L2::cache_hint` takes the 64-bit cache_policy operand after the others.
		bool cache_policy( context& input, const access_result& access, cache_hints& hints )
		{
			hints.level1 = access.level1;
			hints.level2 = access.level2;
			hints.explicit_weak = access.explicit_weak;
			hints.mmio = access.mmio;
			hints.readonly_proxy = access.readonly_proxy;
			hints.prefetch_size = access.prefetch_size;
			if ( !access.cache_hint )
			{
				return true;
			}
			operand policy;
			if ( !input.comma() || !input.source( policy ) )
			{
				return false;
			}
			hints.policy = policy;
			return true;
		}

		// Explicit .weak can precede a cache operator, but not a non-coherent load.
		bool decode_access( mnemonic& modifiers, context& input,
		    const access_syntax& syntax, bool store, access_result& result )
		{
			bool has_space = false;
			for ( ;; )
			{
				if ( modifiers.empty()
				    || parse_scalar_type( modifiers.modifier().text ) )
				{
					return check_access( input, syntax, result, store );
				}
				const auto modifier = modifiers.modifier();
				const auto text = modifier.text;
				const bool weak_or_plain = result.access <= 1;
				const bool unqualified = result.access == 0 && result.count == 1;
				const bool open
				    = unqualified && result.space != memory_space::param;
				const auto cache = find( syntax.cache_operators, text );
				const auto space = parse_space( text );
				if ( !has_space && weak_or_plain
				    && ( text == "param::func"
				        || ( !store && text == "param::entry" ) ) )
				{
					has_space = true;
					result.space = memory_space::param;
					result.window = text == "param::func"
					    ? parameter_window::function
					    : parameter_window::entry;
					result.space_token = modifier;
				}
				else if ( !has_space && space
				    && ( space->space != memory_space::param || weak_or_plain ) )
				{
					has_space = true;
					result.space = space->space;
					result.cta_qualifier = space->cta_qualifier;
					result.space_token = modifier;
				}
				else if ( unqualified && text == "weak" )
				{
					result.access = 1;
					result.access_token = modifier;
				}
				else if ( open && text == "volatile" )
				{
					result.access = syntax.volatile_access;
					result.access_token = modifier;
				}
				else if ( weak_or_plain && result.count == 1
				    && cache < syntax.cache_operators.size() )
				{
					result.explicit_weak = result.access == 1;
					result.access = 2 + static_cast<unsigned>( cache );
					result.access_token = modifier;
				}
				else if ( open && syntax.non_coherent != 0 && has_space
				    && text == "nc" )
				{
					result.access = syntax.non_coherent;
					result.access_token = modifier;
				}
				// ptxas also accepts .nc before the three .cop operators.
				else if ( syntax.non_coherent_cache != 0 && result.count == 1
				    && result.access == syntax.non_coherent && cache < 3 )
				{
					result.access = syntax.non_coherent_cache
					    + static_cast<unsigned>( cache );
				}
				else if ( syntax.non_coherent_cache != 0 && result.count == 1
				    && !result.explicit_weak && result.access >= 2
				    && result.access <= 4 && text == "nc" )
				{
					result.access
					    = syntax.non_coherent_cache + result.access - 2;
					result.access_token = modifier;
				}
				else if ( open && text == "mmio" )
				{
					modifiers.consume( text );
					if ( modifiers.consume( "relaxed" ) )
					{
						result.access = syntax.relaxed + 2;
					}
					else if ( modifiers.consume( syntax.ordering ) )
					{
						result.access = syntax.ordered + 2;
					}
					else
					{
						return modifiers.required( "memory ordering" );
					}
					if ( !modifiers.consume( "sys" ) )
					{
						return modifiers.required( "'.sys'" );
					}
					result.mmio = true;
					result.access_token = modifier;
					continue;
				}
				else if ( open && ( text == "relaxed" || text == syntax.ordering ) )
				{
					const auto first
					    = text == "relaxed" ? syntax.relaxed : syntax.ordered;
					modifiers.consume( text );
					const auto scope = modifiers.empty()
					    ? scopes.size()
					    : find( scopes, modifiers.modifier().text );
					if ( scope == scopes.size() )
					{
						return modifiers.required( "scope" );
					}
					result.access = first + static_cast<unsigned>( scope );
					result.access_token = modifier;
					modifiers.consume( scopes[ scope ] );
					continue;
				}
				else if ( const auto level1 = find( level1_evictions, text );
				    level1 < level1_evictions.size()
				    && result.level1 == level1_eviction::none )
				{
					result.hint( modifier );
					result.level1 = static_cast<level1_eviction>( level1 + 1 );
				}
				else if ( const auto level2 = find( level2_evictions, text );
				    level2 < level2_evictions.size()
				    && result.level2 == level2_eviction::none )
				{
					result.hint( modifier );
					result.level2 = static_cast<level2_eviction>( level2 + 1 );
					result.level2_token = modifier;
				}
				else if ( text == "L2::cache_hint" && !result.cache_hint )
				{
					result.hint( modifier );
					result.cache_hint = true;
				}
				else if ( !store && result.prefetch_size == 0
				    && ( text == "L2::64B" || text == "L2::128B"
				        || text == "L2::256B" ) )
				{
					result.hint( modifier );
					result.prefetch_size = text == "L2::64B" ? 64
					    : text == "L2::128B"                 ? 128
					                                         : 256;
				}
				else if ( result.count == 1 && !result.mmio
				    && ( text == "v2" || text == "v4" || text == "v8" ) )
				{
					result.count = text == "v2" ? 2 : text == "v4" ? 4 : 8;
				}
				else
				{
					scalar_type unknown;
					return modifiers.type( unknown );
				}
				modifiers.consume( text );
			}
		}

		// ISA 9.7.10.8: .unified qualifies the address, before any policy operand.
		bool load_address( context& input, const access_result& access,
		    address_operand& address, cache_hints& hints )
		{
			if ( !input.address( address, access.space ) )
			{
				return false;
			}
			address.window = access.window;
			if ( input.current().text == ".unified" )
			{
				if ( ( access.space != memory_space::global
				         && access.space != memory_space::generic )
				    || access.access >= load_syntax.non_coherent
				    || access.readonly_proxy )
				{
					return input.fail( input.current().span,
					    "'.unified' requires a weak global or generic load" );
				}
				hints.unified = true;
				if ( !input.advance() )
				{
					return false;
				}
			}
			return cache_policy( input, access, hints );
		}

		bool decode_load(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			access_result access;
			scalar_type type;
			if ( !decode_access( modifiers, input, load_syntax, false, access )
			    || !modifiers.type( type ) || !check_priority( input, access, type ) )
			{
				return false;
			}
			if ( access.access == 0 && !access.hinted() && access.count == 1
			    && ( access.space == memory_space::global
			        || access.space == memory_space::generic ) )
			{
				access.readonly_proxy = modifiers.consume( "proxy::readonly" );
			}
			if ( !modifiers.finish() )
			{
				return false;
			}
			const auto kind = static_cast<load_access>( access.access );
			if ( access.count == 1 )
			{
				load value{ .space = access.space,
				    .cta_qualifier = access.cta_qualifier,
				    .access = kind,
				    .type = type };
				if ( !load_destination( input, value.destination ) || !input.comma()
				    || !load_address( input, access, value.address, value.hints ) )
				{
					return false;
				}
				result = value;
				return true;
			}
			vector_load value{ .space = access.space,
			    .cta_qualifier = access.cta_qualifier,
			    .access = kind,
			    .type = type };
			if ( !input.vector(
			         value.destination, access.count, wide_vector( access, type ) )
			    || !input.comma()
			    || !load_address( input, access, value.address, value.hints ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool store_sources(
		    context& input, store_vector& source, std::uint8_t count, bool allow_sink )
		{
			auto& lanes = source.lanes;
			if ( input.current().kind != token_kind::left_brace )
			{
				return input.vector( lanes, count, false );
			}
			const auto start = input.current().span.offset;
			do
			{
				if ( !input.advance() )
				{
					return false;
				}
				const auto& token = input.current();
				if ( lanes.count == count || token.kind == token_kind::right_brace )
				{
					return input.fail(
					    { start,
					        token.span.offset + token.span.length - start },
					    "expected " + std::to_string( count )
					        + " vector elements" );
				}
				auto& lane = lanes.elements[ lanes.count ];
				if ( token.kind == token_kind::sink
				    || ( token.kind == token_kind::identifier
				        && token.text != "WARP_SZ" ) )
				{
					if ( !input.destination( lane, allow_sink ) )
					{
						return false;
					}
				}
				else
				{
					operand literal;
					if ( !input.literal( literal ) )
					{
						return false;
					}
					lane.span = literal.span;
					source.literals[ lanes.count ]
					    = std::get<immediate>( literal.value );
					source.literal_mask
					    |= static_cast<std::uint8_t>( 1u << lanes.count );
				}
				++lanes.count;
			} while ( input.current().kind == token_kind::comma );
			const auto& end = input.current();
			if ( end.kind != token_kind::right_brace )
			{
				return input.fail( end.span, "expected '}'" );
			}
			lanes.span = { start, end.span.offset + end.span.length - start };
			return lanes.count == count
			    ? input.advance()
			    : input.fail( lanes.span,
			          "expected " + std::to_string( count ) + " vector elements" );
		}

		bool decode_store(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			access_result access;
			scalar_type type;
			if ( !decode_access( modifiers, input, store_syntax, true, access )
			    || !modifiers.type( type ) || !check_priority( input, access, type )
			    || !modifiers.finish() )
			{
				return false;
			}
			const auto kind = static_cast<store_access>( access.access );
			if ( access.count == 1 )
			{
				store value{ .space = access.space,
				    .cta_qualifier = access.cta_qualifier,
				    .access = kind,
				    .type = type };
				if ( !input.address( value.address, value.space ) || !input.comma()
				    || !store_source( input, value.source )
				    || !cache_policy( input, access, value.hints ) )
				{
					return false;
				}
				value.address.window = access.window;
				result = value;
				return true;
			}
			vector_store value{ .space = access.space,
			    .cta_qualifier = access.cta_qualifier,
			    .access = kind,
			    .type = type };
			if ( !input.address( value.address, value.space ) || !input.comma()
			    || !store_sources(
			        input, value.source, access.count, wide_vector( access, type ) )
			    || !cache_policy( input, access, value.hints ) )
			{
				return false;
			}
			value.address.window = access.window;
			result = value;
			return true;
		}

		// .param and .param::entry name the same kernel-parameter window.
		bool decode_window( mnemonic& modifiers, memory_space& space, bool& cta_qualifier,
		    bool& entry_qualifier )
		{
			if ( modifiers.consume( "param::entry" ) )
			{
				space = memory_space::param;
				entry_qualifier = true;
				return true;
			}
			const auto parsed = modifiers.empty()
			    ? std::nullopt
			    : parse_space( modifiers.modifier().text );
			if ( !parsed )
			{
				return modifiers.required( "memory space" );
			}
			space = parsed->space;
			cta_qualifier = parsed->cta_qualifier;
			modifiers.consume( modifiers.modifier().text );
			return true;
		}

		bool decode_address_conversion(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			convert_address value{};
			value.to_generic = !modifiers.consume( "to" );
			if ( !decode_window( modifiers, value.space, value.cta_qualifier,
			         value.entry_qualifier )
			    || !modifiers.type( value.type ) || !modifiers.finish()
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
			space_test value{};
			if ( !decode_window( modifiers, value.space, value.cta_qualifier,
			         value.entry_qualifier )
			    || !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.reg( value.source ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		// Omitting .global selects generic addressing.
		bool decode_uniform_load(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			const auto space = modifiers.consume( "global" ) ? memory_space::global
			                                                 : memory_space::generic;
			std::uint8_t count = 1;
			if ( modifiers.consume( "v2" ) )
			{
				count = 2;
			}
			else if ( modifiers.consume( "v4" ) )
			{
				count = 4;
			}
			scalar_type type;
			if ( !modifiers.type( type ) || !modifiers.finish() )
			{
				return false;
			}
			if ( count == 1 )
			{
				load value{};
				value.space = space;
				value.type = type;
				value.uniform = true;
				if ( !load_destination( input, value.destination ) || !input.comma()
				    || !input.address( value.address, value.space ) )
				{
					return false;
				}
				result = value;
				return true;
			}
			vector_load value{};
			value.space = space;
			value.type = type;
			value.uniform = true;
			if ( !input.vector( value.destination, count, false ) || !input.comma()
			    || !input.address( value.address, value.space ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	// Triton also spells scalar transfers with a one-element register tuple.
	bool load_destination( context& input, register_operand& result )
	{
		if ( input.current().kind != token_kind::left_brace )
		{
			return input.reg( result );
		}
		vector_operand tuple;
		if ( !input.vector( tuple, 1, false ) )
		{
			return false;
		}
		const auto& lane = tuple.elements.front();
		result = { *lane.id, lane.span };
		return true;
	}

	bool store_source( context& input, operand& result )
	{
		if ( input.current().kind != token_kind::left_brace )
		{
			return input.source( result );
		}
		if ( !input.advance() || !input.source( result ) )
		{
			return false;
		}
		if ( input.current().kind != token_kind::right_brace )
		{
			return input.fail( input.current().span, "expected '}'" );
		}
		return input.advance();
	}

	std::optional<space_spelling> parse_space( std::string_view text )
	{
		if ( text == "global" )
		{
			return space_spelling{ memory_space::global };
		}
		if ( text == "shared" || text == "shared::cta" )
		{
			return space_spelling{ memory_space::shared, text != "shared" };
		}
		if ( text == "local" )
		{
			return space_spelling{ memory_space::local };
		}
		if ( text == "const" )
		{
			return space_spelling{ memory_space::constant };
		}
		if ( text == "param" )
		{
			return space_spelling{ memory_space::param };
		}
		return std::nullopt;
	}

	bool decode_memory( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		const auto base = modifiers.base();
		if ( base == "ldu" )
		{
			return decode_uniform_load( modifiers, input, result );
		}
		if ( base == "ld" )
		{
			return decode_load( modifiers, input, result );
		}
		if ( base == "st" && !modifiers.empty() && modifiers.modifier().text == "bulk" )
		{
			return decode_bulk_store( modifiers, input, result );
		}
		if ( base == "st" )
		{
			return decode_store( modifiers, input, result );
		}
		if ( base == "isspacep" )
		{
			return decode_space_test( modifiers, input, result );
		}
		return decode_address_conversion( modifiers, input, result );
	}
}
