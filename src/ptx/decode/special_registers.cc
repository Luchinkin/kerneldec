#include "families.hh"

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		using enum special_register_kind;

		constexpr std::array vector_registers{ std::pair{ std::string_view( "%tid" ), tid },
		    std::pair{ std::string_view( "%ntid" ), ntid },
		    std::pair{ std::string_view( "%ctaid" ), ctaid },
		    std::pair{ std::string_view( "%nctaid" ), nctaid },
		    std::pair{ std::string_view( "%clusterid" ), clusterid },
		    std::pair{ std::string_view( "%nclusterid" ), nclusterid },
		    std::pair{ std::string_view( "%cluster_ctaid" ), cluster_ctaid },
		    std::pair{ std::string_view( "%cluster_nctaid" ), cluster_nctaid } };

		constexpr std::array components{
		    std::pair{ std::string_view( "x" ), special_register_component::x },
		    std::pair{ std::string_view( "y" ), special_register_component::y },
		    std::pair{ std::string_view( "z" ), special_register_component::z },
		    std::pair{ std::string_view( "w" ), special_register_component::w } };

		constexpr std::array scalar_registers{
		    std::pair{ std::string_view( "%laneid" ), laneid },
		    std::pair{ std::string_view( "%warpid" ), warpid },
		    std::pair{ std::string_view( "%nwarpid" ), nwarpid },
		    std::pair{ std::string_view( "%smid" ), smid },
		    std::pair{ std::string_view( "%nsmid" ), nsmid },
		    std::pair{ std::string_view( "%gridid" ), gridid },
		    std::pair{ std::string_view( "%lanemask_eq" ), lanemask_eq },
		    std::pair{ std::string_view( "%lanemask_le" ), lanemask_le },
		    std::pair{ std::string_view( "%lanemask_lt" ), lanemask_lt },
		    std::pair{ std::string_view( "%lanemask_ge" ), lanemask_ge },
		    std::pair{ std::string_view( "%lanemask_gt" ), lanemask_gt },
		    std::pair{ std::string_view( "%clock" ), clock },
		    std::pair{ std::string_view( "%clock_hi" ), clock_hi },
		    std::pair{ std::string_view( "%clock64" ), clock64 },
		    std::pair{ std::string_view( "%globaltimer" ), globaltimer },
		    std::pair{ std::string_view( "%globaltimer_lo" ), globaltimer_lo },
		    std::pair{ std::string_view( "%globaltimer_hi" ), globaltimer_hi },
		    std::pair{ std::string_view( "%dynamic_smem_size" ), dynamic_smem_size },
		    std::pair{ std::string_view( "%total_smem_size" ), total_smem_size },
		    std::pair{ std::string_view( "%cluster_ctarank" ), cluster_ctarank },
		    std::pair{ std::string_view( "%cluster_nctarank" ), cluster_nctarank },
		    std::pair{ std::string_view( "%is_explicit_cluster" ), is_explicit_cluster },
		    std::pair{ std::string_view( "%reserved_smem_offset_begin" ),
		        reserved_smem_offset_begin },
		    std::pair{
		        std::string_view( "%reserved_smem_offset_end" ), reserved_smem_offset_end },
		    std::pair{
		        std::string_view( "%reserved_smem_offset_cap" ), reserved_smem_offset_cap },
		    std::pair{ std::string_view( "%aggr_smem_size" ), aggr_smem_size },
		    std::pair{ std::string_view( "%current_graph_exec" ), current_graph_exec },
		    std::pair{ std::string_view( "%locality_domain_id" ), locality_domain_id },
		    std::pair{ std::string_view( "%locality_domain_supplemental_sm" ),
		        locality_domain_supplemental_sm } };

		// %perctamemoryoffset and %perctamemorysize require .minperctamemory,
		// which CUDA C++ cannot declare (ISA 10.34, 10.35).
		constexpr std::array<std::string_view, 2> unsupported_registers{
		    "%perctamemoryoffset", "%perctamemorysize" };

		struct indexed_register
		{
			special_register_kind kind{};
			std::uint8_t index{};
		};

		// %pm<0-7>, %pm<0-7>_64 and %reserved_smem_offset_<0-1>.
		std::optional<indexed_register> numbered_register( std::string_view name )
		{
			constexpr std::string_view monitor( "%pm" );
			constexpr std::string_view reserved( "%reserved_smem_offset_" );
			if ( name.size() == reserved.size() + 1 && name.starts_with( reserved )
			    && ( name.back() == '0' || name.back() == '1' ) )
			{
				return indexed_register{ reserved_smem_offset,
				    static_cast<std::uint8_t>( name.back() - '0' ) };
			}
			if ( !name.starts_with( monitor ) || name.size() <= monitor.size()
			    || name[ monitor.size() ] < '0' || name[ monitor.size() ] > '7' )
			{
				return std::nullopt;
			}
			const auto index
			    = static_cast<std::uint8_t>( name[ monitor.size() ] - '0' );
			const auto suffix = name.substr( monitor.size() + 1 );
			if ( suffix.empty() )
			{
				return indexed_register{ performance_monitor, index };
			}
			if ( suffix == "_64" )
			{
				return indexed_register{ performance_monitor64, index };
			}
			return std::nullopt;
		}

		std::optional<std::uint8_t> environment_index( std::string_view name )
		{
			constexpr std::string_view prefix( "%envreg" );
			if ( !name.starts_with( prefix ) )
			{
				return std::nullopt;
			}
			const auto digits = name.substr( prefix.size() );
			if ( digits.empty() || digits.size() > 2
			    || ( digits.size() == 2 && digits[ 0 ] == '0' )
			    || !std::ranges::all_of( digits,
			        []( char value ) { return value >= '0' && value <= '9'; } ) )
			{
				return std::nullopt;
			}
			unsigned index = 0;
			for ( const char digit : digits )
			{
				index = index * 10 + static_cast<unsigned>( digit - '0' );
			}
			if ( index >= environment_register_count )
			{
				return std::nullopt;
			}
			return static_cast<std::uint8_t>( index );
		}

		bool is_unsupported( std::string_view name )
		{
			return std::ranges::contains( unsupported_registers, name );
		}

		std::string_view base_name( std::string_view name )
		{
			return name.substr( 0, name.find( '.' ) );
		}

		std::optional<special_register_kind> scalar_kind( std::string_view name )
		{
			for ( const auto& [ spelling, kind ] : scalar_registers )
			{
				if ( name == spelling )
				{
					return kind;
				}
			}
			return std::nullopt;
		}
	}

	std::optional<special_register_kind> special_vector( std::string_view name )
	{
		for ( const auto& [ spelling, kind ] : vector_registers )
		{
			if ( name == spelling )
			{
				return kind;
			}
		}
		return std::nullopt;
	}

	bool is_special_register( const token& value )
	{
		if ( value.kind != token_kind::identifier )
		{
			return false;
		}
		const auto base = base_name( value.text );
		return base.size() != value.text.size() || special_vector( base )
		    || scalar_kind( base ) || environment_index( base ) || numbered_register( base )
		    || is_unsupported( base );
	}

	bool decode_special_source( context& input, special_register_operand& result )
	{
		const auto& value = input.current();
		const auto name = value.text;
		const auto base = base_name( name );
		const auto accept = [ & ]( special_register_kind kind,
		                        special_register_component component, std::uint8_t index )
		{
			result = { kind, component, index, value.span };
			return input.advance();
		};
		if ( base.size() == name.size() )
		{
			if ( const auto kind = scalar_kind( name ) )
			{
				return accept( *kind, {}, 0 );
			}
			if ( const auto index = environment_index( name ) )
			{
				return accept( envreg, {}, *index );
			}
			if ( const auto numbered = numbered_register( name ) )
			{
				return accept( numbered->kind, {}, numbered->index );
			}
		}
		else if ( scalar_kind( base ) || environment_index( base )
		    || numbered_register( base ) )
		{
			return input.fail( value.span,
			    "special register '" + std::string( base ) + "' has no components" );
		}
		if ( is_unsupported( base ) )
		{
			return input.fail( value.span,
			    "unsupported special register '" + std::string( name ) + "'" );
		}
		if ( const auto kind = special_vector( base ); kind && base.size() != name.size() )
		{
			const auto suffix = name.substr( base.size() + 1 );
			for ( const auto& [ component_name, component ] : components )
			{
				if ( suffix == component_name )
				{
					return accept( *kind, component, 0 );
				}
			}
		}
		return input.fail(
		    value.span, "expected %tid, %ntid, %ctaid or %nctaid with .x, .y, .z or .w" );
	}

	bool decode_special_register_move( scalar_type type, const register_operand& destination,
	    context& input, instruction_operation& result )
	{
		special_register_operand source;
		if ( !decode_special_source( input, source ) )
		{
			return false;
		}
		result = move_special_register{ type, destination, source };
		return true;
	}
}
