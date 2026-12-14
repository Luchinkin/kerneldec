// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107a).
#include "families.hh"

#include <array>
#include <ostream>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		constexpr unsigned ceil_div( unsigned value, unsigned divisor )
		{
			return ( value + divisor - 1 ) / divisor;
		}

		// PTX ISA 9.7.10.32 validity conditions.
		constexpr bool valid_decompression( unsigned element, unsigned index,
		    unsigned source, unsigned target, unsigned repeat )
		{
			return source * element <= 32 && ( index != 2 || target <= 4 )
			    && target * element * repeat >= 32 && target * element * repeat <= 4096
			    && ceil_div( target * element * repeat, 32 )
			        + ceil_div( source * index * repeat, 32 )
			        + ceil_div( source * element * repeat, 32 )
			    <= 253;
		}

		std::string registers( std::string_view name, unsigned count )
		{
			std::string text = "{";
			for ( unsigned index = 0; index < count; ++index )
			{
				text += ( index == 0 ? "%" : ", %" ) + std::string( name )
				    + std::to_string( index );
			}
			return text + "}";
		}

		// Fold every output into d so NVCC keeps the asm.
		form sparse_form( const std::string& spelling, std::array<unsigned, 3> sizes,
		    std::array<bool, 3> outputs, bool descriptor )
		{
			constexpr std::array<std::string_view, 3> names{ "u", "v", "w" };
			std::string operands = registers( names[ 0 ], sizes[ 0 ] ) + ", "
			    + registers( names[ 1 ], sizes[ 1 ] ) + ", "
			    + registers( names[ 2 ], sizes[ 2 ] );
			if ( descriptor )
			{
				operands += ", %b";
			}
			auto item = make_form( spelling, make_scalar( 'b', 32 ), operands );
			item.target = 107;
			item.target_variant = 'a';
			item.doc_derived = true;
			for ( unsigned list = 0; list < 3; ++list )
			{
				item.declarations += "\t.reg .b32 %" + std::string( names[ list ] )
				    + "<" + std::to_string( sizes[ list ] ) + ">;\n";
			}
			item.body
			    = [ sizes, outputs, names ]( const form& probe, std::ostream& out )
			{
				for ( unsigned list = 0; list < 3; ++list )
				{
					for ( unsigned index = 0; index < sizes[ list ]; ++index )
					{
						out << ( outputs[ list ] ? "\tmov.b32 %"
						                         : "\tadd.u32 %" )
						    << names[ list ] << index
						    << ( outputs[ list ]
						               ? ", 0;\n"
						               : ", %a, " + std::to_string( index )
						                   + ";\n" );
					}
				}
				write_dispatch( out, probe.instruction );
				out << "done:\n";
				for ( unsigned list = 0; list < 3; ++list )
				{
					for ( unsigned index = 0;
					    outputs[ list ] && index < sizes[ list ]; ++index )
					{
						out << "\txor.b32 %d, %d, %" << names[ list ]
						    << index << ";\n";
					}
				}
				write_value( out, probe );
				out << "\tst.global.u64 [%out], %value;\n";
			};
			return item;
		}
	}

	std::vector<form> sparse_forms()
	{
		std::vector<form> result;
		for ( const unsigned element : { 8u, 16u } )
		{
			for ( const unsigned index : { 2u, 4u } )
			{
				for ( unsigned repeat = 1; repeat <= 64; repeat *= 2 )
				{
					result.push_back(
					    sparse_form( "spcompress.b" + std::to_string( element )
					            + ".b" + std::to_string( index ) + ".sp::2:4.x"
					            + std::to_string( repeat ),
					        { ceil_div( repeat * index, element ), repeat,
					            2 * repeat },
					        { true, true, false }, true ) );
				}
			}
		}
		constexpr std::array<std::array<unsigned, 2>, 9> factors{ { { 1, 2 }, { 1, 4 },
		    { 1, 8 }, { 1, 16 }, { 2, 4 }, { 2, 8 }, { 2, 16 }, { 4, 8 }, { 4, 16 } } };
		for ( const unsigned element : { 8u, 16u } )
		{
			for ( const unsigned index : { 2u, 4u } )
			{
				for ( const auto& [ source, target ] : factors )
				{
					for ( unsigned repeat = 1; repeat <= 64; repeat *= 2 )
					{
						if ( !valid_decompression(
						         element, index, source, target, repeat ) )
						{
							continue;
						}
						result.push_back( sparse_form( "spdecompress.b"
						        + std::to_string( element ) + ".b"
						        + std::to_string( index )
						        + ".sp::" + std::to_string( source ) + ":"
						        + std::to_string( target ) + ".x"
						        + std::to_string( repeat ),
						    { ceil_div( target * element * repeat, 32 ),
						        ceil_div( source * index * repeat, 32 ),
						        ceil_div( source * element * repeat, 32 ) },
						    { true, false, false }, false ) );
					}
				}
			}
		}
		return result;
	}
}
