#include "memory_matrix.hh"

#include "families.hh"

#include <algorithm>
#include <cstddef>
#include <format>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		using covered_set = std::unordered_set<std::string_view>;

		// PTX ISA 9.7.10.8/9/11. A cache operator replaces both priority slots,
		// but still admits a policy operand and (for loads) a prefetch size.
		constexpr std::string_view load_cache[]{ ".ca", ".cg", ".cs", ".lu", ".cv" };
		constexpr std::string_view store_cache[]{ ".wb", ".cg", ".cs", ".wt" };
		constexpr std::string_view level1[]{ "", ".L1::evict_normal",
		    ".L1::evict_unchanged", ".L1::evict_first", ".L1::evict_last",
		    ".L1::no_allocate" };
		constexpr std::string_view level2[]{
		    "", ".L2::evict_normal", ".L2::evict_first", ".L2::evict_last" };
		constexpr std::string_view prefetch[]{ "", ".L2::64B", ".L2::128B", ".L2::256B" };

		void add_layout( std::vector<memory_batch>& result, const covered_set& covered,
		    const scalar& type, unsigned count, bool store )
		{
			const bool wide = count * type.bits == 256;
			// CUDA 13 starts at sm_75; keep these batches out of legacy warp shards.
			// Scalar .b128 needs sm_70, but 256-bit vectors require sm_100.
			const unsigned minimum = wide ? 100u : 75u;
			const auto suffix = count == 1 ? "." + type.name
			                               : std::format( ".v{}.{}", count, type.name );
			std::map<std::pair<unsigned, bool>, std::size_t> current;
			const auto add = [ & ]( std::string name, unsigned target, bool policy )
			{
				if ( covered.contains( name ) )
				{
					return;
				}
				target = std::max( target, minimum );
				const auto [ slot, inserted ]
				    = current.try_emplace( std::pair{ target, policy } );
				if ( inserted || result[ slot->second ].spellings.size() == 16 )
				{
					slot->second = result.size();
					result.push_back(
					    { type, count, target, store, policy, {} } );
					result.back().spellings.reserve( 16 );
				}
				result[ slot->second ].spellings.push_back( std::move( name ) );
			};

			const auto sizes = std::span<const std::string_view>( prefetch );
			const auto priorities = std::span<const std::string_view>( level2 );
			const auto hinted = [ & ]( std::string_view prefix, unsigned target,
			                        bool volatile_access = false )
			{
				for ( const auto size : store ? sizes.first( 1 ) : sizes )
				{
					const unsigned required = size.empty()
					    ? target
					    : std::max( target, size == ".L2::256B" ? 80u : 75u );
					add( std::format( "{}{}{}", prefix, size, suffix ),
					    required, false );
					if ( !volatile_access )
					{
						add( std::format( "{}.L2::cache_hint{}{}", prefix,
						         size, suffix ),
						    std::max( target, 80u ), true );
					}
				}
			};
			const auto prioritized = [ & ]( std::string_view prefix, unsigned target )
			{
				for ( const auto l1 : level1 )
				{
					for ( const auto l2 :
					    wide ? priorities : priorities.first( 1 ) )
					{
						hinted( std::format( "{}{}{}", prefix, l1, l2 ),
						    l1.empty() ? target : std::max( target, 70u ) );
					}
				}
			};

			const auto cache = store ? std::span<const std::string_view>( store_cache )
			                         : std::span<const std::string_view>( load_cache );
			const std::string_view op = store ? "st" : "ld";
			const std::string_view order = store ? ".release" : ".acquire";
			for ( const std::string_view space : { ".global", "" } )
			{
				const unsigned base = space.empty() ? 20u : 10u;
				for ( const std::string_view weak : { "", ".weak" } )
				{
					const auto prefix
					    = std::format( "{}{}{}", op, weak, space );
					prioritized( prefix, weak.empty() ? base : 70u );
					for ( const auto cop : cache )
					{
						hinted( std::format( "{}{}", prefix, cop ),
						    weak.empty() ? 20u : 70u );
					}
				}
				hinted( std::format( "{}.volatile{}", op, space ), base, true );
				for ( const auto sem : { std::string_view( ".relaxed" ), order } )
				{
					for ( const std::string_view scope :
					    { ".cta", ".cluster", ".gpu", ".sys" } )
					{
						prioritized( std::format( "{}{}{}{}", op, sem,
						                 scope, space ),
						    scope == ".cluster" ? 90u : 70u );
					}
					if ( count == 1 )
					{
						add( std::format( "{}.mmio{}.sys{}{}", op, sem,
						         space, suffix ),
						    sem == order ? 75u : 70u, false );
					}
				}
				if ( !store && count == 1 && type.bits != 128 )
				{
					add( std::format( "ld{}{}.proxy::readonly", space, suffix ),
					    90, false );
				}
			}
			if ( !store )
			{
				prioritized( "ld.global.nc", 32 );
				for ( const auto cop : { ".ca", ".cg", ".cs" } )
				{
					hinted( std::format( "ld.global{}.nc", cop ), 32 );
				}
			}
		}
	}

	std::vector<memory_batch> global_memory_batches( std::span<const form> existing )
	{
		// Primary spellings already canonicalize .nc aliases and omit address suffixes.
		covered_set covered;
		for ( const auto& item : existing )
		{
			covered.insert( item.spelling );
		}
		std::vector<memory_batch> result;
		for ( const bool store : { false, true } )
		{
			add_layout( result, covered, make_scalar( 'b', 128 ), 1, store );
			for ( const char kind : { 'b', 'u', 's', 'f' } )
			{
				for ( const unsigned bits : { 8u, 16u, 32u, 64u } )
				{
					if ( kind == 'f' && bits < 32 )
					{
						continue;
					}
					const auto type = make_scalar( kind, bits );
					for ( const unsigned count : { 1u, 2u, 4u } )
					{
						add_layout( result, covered, type, count, store );
					}
					if ( bits == 32 )
					{
						add_layout( result, covered, type, 8, store );
					}
				}
			}
		}
		return result;
	}
}
