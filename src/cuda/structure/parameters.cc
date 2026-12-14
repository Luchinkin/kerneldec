#include "parameters.hh"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

namespace kerneldec::cuda::structure
{
	namespace
	{
		using field_map = std::map<std::uint32_t, ir::width>;
		using footprint = std::pair<std::uint32_t, std::uint32_t>;

		// Zero means no addressable scalar member (predicate or 128-bit read).
		constexpr std::uint32_t field_bytes( ir::width type ) noexcept
		{
			switch ( type )
			{
			case ir::width::b8:
				return 1;
			case ir::width::b16:
				return 2;
			case ir::width::b32:
				return 4;
			case ir::width::b64:
				return 8;
			default:
				return 0;
			}
		}

		struct parameter_state
		{
			field_map fields;
			bool rejected{};
			// Whether any `parameter_load` names this parameter, valid or not.
			bool observed{};
		};

		struct layout_state
		{
			// Union across all parameters sharing this footprint.
			field_map fields;
			field_map largest;
			bool rejected{};
		};

		// Overlap is valid only for identical fields.
		bool merge( field_map& target, const field_map& source )
		{
			for ( const auto& [ offset, type ] : source )
			{
				const auto bytes = field_bytes( type );
				if ( const auto existing = target.find( offset );
				    existing != target.end() )
				{
					if ( existing->second != type )
					{
						return false;
					}
					continue;
				}
				const auto next = target.upper_bound( offset );
				if ( next != target.end() && offset + bytes > next->first )
				{
					return false;
				}
				if ( next != target.begin() )
				{
					const auto previous = std::prev( next );
					if ( previous->first + field_bytes( previous->second )
					    > offset )
					{
						return false;
					}
				}
				target.emplace_hint( next, offset, type );
			}
			return true;
		}
	}

	parameter_layouts recover_parameters( const ir::module& module )
	{
		std::map<footprint, layout_state> layouts;
		for ( const auto& kernel : module.kernels )
		{
			std::vector<parameter_state> states( kernel.parameters.size() );
			for ( const auto& expression : kernel.expressions )
			{
				if ( const auto* address
				    = std::get_if<ir::parameter_address>( &expression.operation ) )
				{
					if ( address->parameter.index < states.size() )
					{
						states[ address->parameter.index ].rejected = true;
					}
					continue;
				}
				const auto* load
				    = std::get_if<ir::parameter_load>( &expression.operation );
				if ( !load || load->parameter.index >= states.size() )
				{
					continue;
				}
				auto& state = states[ load->parameter.index ];
				state.observed = true;
				const auto& parameter = kernel.parameters[ load->parameter.index ];
				const auto bytes = field_bytes( expression.type );
				if ( bytes == 0 || !parameter.aggregate() || parameter.grid_constant
				    || parameter.alignment < bytes || load->offset % bytes != 0
				    || parameter.size_bytes < bytes
				    || load->offset > parameter.size_bytes - bytes )
				{
					state.rejected = true;
					continue;
				}
				if ( const auto existing = state.fields.find( load->offset );
				    existing != state.fields.end() )
				{
					if ( existing->second != expression.type )
					{
						state.rejected = true;
					}
					continue;
				}
				const auto next = state.fields.upper_bound( load->offset );
				if ( next != state.fields.end()
				    && load->offset + bytes > next->first )
				{
					state.rejected = true;
					continue;
				}
				if ( next != state.fields.begin() )
				{
					const auto previous = std::prev( next );
					if ( previous->first + field_bytes( previous->second )
					    > load->offset )
					{
						state.rejected = true;
						continue;
					}
				}
				state.fields.emplace_hint( next, load->offset, expression.type );
			}
			for ( std::size_t index = 0; index < kernel.parameters.size(); ++index )
			{
				const auto& parameter = kernel.parameters[ index ];
				const auto& state = states[ index ];
				if ( !parameter.aggregate() )
				{
					// A scalar read rules out members for the whole shared footprint.
					if ( state.observed )
					{
						layouts[ { parameter.size_bytes,
						             parameter.alignment } ]
						    .rejected = true;
					}
					continue;
				}
				auto& layout
				    = layouts[ { parameter.size_bytes, parameter.alignment } ];
				if ( state.rejected || parameter.grid_constant )
				{
					layout.rejected = true;
					continue;
				}
				if ( state.fields.empty() )
				{
					continue;
				}
				if ( !merge( layout.fields, state.fields ) )
				{
					layout.rejected = true;
					continue;
				}
				if ( state.fields.size() > layout.largest.size() )
				{
					layout.largest = state.fields;
				}
			}
		}
		// External and device array ABIs require `.b` for byte copies.
		const auto reject_array = [ & ]( const ir::parameter& parameter )
		{
			if ( parameter.type != ir::width::b8 )
			{
				return;
			}
			if ( const auto found
			    = layouts.find( { parameter.size_bytes, parameter.alignment } );
			    found != layouts.end() )
			{
				found->second.rejected = true;
			}
		};
		for ( const auto& function : module.functions )
		{
			if ( !function.external_abi )
			{
				continue;
			}
			std::ranges::for_each( function.external_abi->parameters, reject_array );
			if ( function.external_abi->result )
			{
				reject_array( *function.external_abi->result );
			}
		}
		parameter_layouts result;
		for ( const auto& [ key, layout ] : layouts )
		{
			// C++ rounds struct size up to its alignment. Require one parameter
			// to witness the entire layout, not just a union of disjoint reads.
			if ( layout.rejected || layout.fields.size() < 2
			    || layout.fields != layout.largest || !std::has_single_bit( key.second )
			    || key.first % key.second != 0 )
			{
				continue;
			}
			auto& fields = result[ key ];
			fields.reserve( layout.fields.size() );
			for ( const auto& [ offset, type ] : layout.fields )
			{
				fields.push_back( { offset, type } );
			}
		}
		return result;
	}
}
