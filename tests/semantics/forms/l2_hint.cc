#include "bulk.hh"
#include "families.hh"

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		std::string payload_address( std::string_view offset )
		{
			return std::string( "\tld.param.u64 %generic, [payload];\n\tadd.u64 "
			                    "%generic, %generic, " )
			    + std::string( offset )
			    + ";\n\tcvta.to.global.u64 %global, %generic;\n";
		}

		// Only even threads access scratch: each 128-byte line spans two rows.
		// Discard leaves the line indeterminate, so rewrite before reading (PTX ISA 9.7.10.20).
		void add_discard_forms( std::vector<form>& result )
		{
			for ( const bool global : { true, false } )
			{
				const std::string spelling
				    = global ? "discard.global.L2" : "discard.L2";
				const std::string address = global ? "%global" : "%generic";
				auto& item = result.emplace_back( make_form(
				    spelling, make_scalar( 'b', 64 ), "[" + address + "], 128" ) );
				item.bulk_scratch = true;
				item.declarations = "\t.reg .b32 %parity;\n\t.reg .pred "
				                    "%odd;\n\t.reg .b64 %line;\n";
				const auto space = global ? ".global" : "";
				item.body
				    = [ address, space ]( const form& probe, std::ostream& out )
				{
					out << "\tmul.wide.u32 %line, %index, " << bulk::row_bytes
					    << ";\n"
					    << "\tadd.u64 %line, %line, " << bulk::scratch_offset
					    << ";\n"
					    << payload_address( "%line" )
					    << "\tmov.b64 %d, %raw_b;\n"
					    << "\tand.b32 %parity, %index, 1;\n\tsetp.ne.u32 %odd, "
					       "%parity, 0;\n"
					    << "\t@%odd bra done;\n\tst" << space << ".u64 ["
					    << address << "], %raw_a;\n";
					write_dispatch( out, probe.instruction,
					    "\tst" + std::string( space ) + ".u64 [" + address
					        + "], %raw_b;\n\tld" + std::string( space )
					        + ".u64 %d, [" + address + "];\n" );
					write_result( out, probe );
				};
				std::vector<input> values;
				for ( std::uint64_t index = 0; index < thread_count / 2; ++index )
				{
					values.push_back( { index * 0x9e3779b97f4a7c15ull,
					    ~index * 0x2545f4914f6cdd1dull, 0, 0 } );
					values.push_back( { index * 0x9e3779b97f4a7c15ull,
					    ~index * 0x2545f4914f6cdd1dull, 0, 1 } );
				}
				item.boundaries = values;
				item.reference = []( const form&, std::span<const input> inputs,
				                     std::size_t thread, unsigned )
				{ return inputs[ thread ].b; };
			}
		}

		// applypriority.async.bulk{.tensor} on sm_107f: compile-only.
		void add_priority_forms( std::vector<form>& result )
		{
			for ( const bool global : { true, false } )
			{
				auto& item = result.emplace_back( make_form( global
				        ? "applypriority.async.bulk.global.bulk_group.L2::evict_"
				          "normal"
				        : "applypriority.async.bulk.bulk_group.L2::evict_normal",
				    make_scalar( 'b', 32 ),
				    global ? "[%global], %a" : "[%generic], 128" ) );
				item.target = 107;
				item.target_variant = 'f';
				item.doc_derived = true;
				item.body = []( const form& probe, std::ostream& out )
				{
					out << payload_address( "0" );
					write_standard_body( probe, out );
				};
			}
			// .tile::gather4 requires a 2D map and five coordinates; im2col needs rank 3–5.
			const std::pair<std::string_view, unsigned> modes[]{ { "", 0 },
			    { ".tile", 0 }, { ".tile::gather4", 0 }, { ".im2col", 1 },
			    { ".im2col::w", 2 }, { ".im2col::w::128", 2 } };
			const auto list = []( std::string_view prefix, unsigned count )
			{
				std::string text = "{";
				for ( unsigned index = 0; index < count; ++index )
				{
					text += ( index == 0 ? "" : ", " ) + std::string( prefix )
					    + std::to_string( index );
				}
				return text + "}";
			};
			for ( unsigned dimensions = 1; dimensions <= 5; ++dimensions )
			{
				for ( const bool global : { false, true } )
				{
					for ( const auto& [ mode, offset_kind ] : modes )
					{
						const bool gather = mode == ".tile::gather4";
						const bool tile = mode.empty() || mode == ".tile";
						if ( gather ? dimensions != 2
						            : !tile && dimensions < 3 )
						{
							continue;
						}
						const unsigned coordinates
						    = gather ? 5 : dimensions;
						const unsigned offsets = offset_kind == 1
						    ? dimensions - 2
						    : offset_kind == 2 ? 2
						                       : 0;
						for ( unsigned override_kind = 0;
						    override_kind < ( tile ? 3u : 2u );
						    ++override_kind )
						{
							std::string spelling
							    = "applypriority.async.bulk.tensor."
							    + std::to_string( dimensions ) + "d"
							    + ( global ? ".global" : "" )
							    + ".bulk_group" + std::string( mode )
							    + ".L2::evict_normal";
							std::string operands = "[%generic, ";
							if ( override_kind != 0 )
							{
								spelling
								    += ".override::global_address";
								operands += "%global, ";
							}
							const bool narrow = dimensions % 2 == 1;
							if ( override_kind == 2 && dimensions == 1 )
							{
								spelling += ".override::global_dim";
								operands += list( "%z", 1 ) + ", ";
							}
							else if ( override_kind == 2 )
							{
								spelling += ".override::global_dim_"
								            "stride";
								operands
								    += list( narrow ? "%z" : "%zh",
								           dimensions )
								    + ", "
								    + list( "%ls", dimensions - 1 )
								    + ", %us, ";
							}
							operands += list( "%k", coordinates ) + "]";
							if ( offsets != 0 )
							{
								operands
								    += ", " + list( "%w", offsets );
							}
							auto& item = result.emplace_back( make_form(
							    spelling, make_scalar( 'b', 32 ),
							    operands ) );
							item.target = 107;
							item.target_variant = 'f';
							item.doc_derived = true;
							item.declarations
							    = "\t.reg .b32 %k<5>, %ls<4>;\n\t.reg "
							      ".b16 %w<3>, "
							      "%zh<5>, %us;\n\t.reg .b8 %z<5>;\n";
							item.body = []( const form& probe,
							                std::ostream& out )
							{
								out << payload_address( "0" );
								for ( unsigned index = 0; index < 5;
								    ++index )
								{
									out << "\tadd.u32 %k"
									    << index << ", %a, "
									    << index << ";\n"
									    << "\tcvt.u16.u32 %zh"
									    << index << ", %k"
									    << index << ";\n"
									    << "\tcvt.u8.u32 %z"
									    << index << ", %k"
									    << index << ";\n";
								}
								for ( unsigned index = 0; index < 4;
								    ++index )
								{
									out << "\tshl.b32 %ls"
									    << index << ", %k"
									    << index << ", 4;\n";
								}
								for ( unsigned index = 0; index < 3;
								    ++index )
								{
									out << "\tcvt.u16.u32 %w"
									    << index << ", %k"
									    << index << ";\n";
								}
								out << "\tcvt.u16.u32 %us, %a;\n";
								write_standard_body( probe, out );
							};
						}
					}
				}
			}
		}
	}

	std::vector<form> l2_hint_forms()
	{
		std::vector<form> result;
		add_discard_forms( result );
		add_priority_forms( result );
		return result;
	}
}
