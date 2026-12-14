#include "entry_opcodes.hh"
#include "inventory.hh"
#include "machine.hh"
#include "memory_roundtrip.hh"
#include "probes.hh"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace
{
	namespace semantics = kerneldec::semantics;

	std::optional<std::string> read_text( const std::filesystem::path& path )
	{
		std::ifstream input( path, std::ios::binary );
		if ( !input )
		{
			return std::nullopt;
		}
		std::ostringstream text;
		text << input.rdbuf();
		return std::move( text ).str();
	}

	int check_memory( const char* manifest, const char* original, const char* recompiled )
	{
		const auto entries = read_text( manifest );
		const auto before = read_text( original );
		const auto after = read_text( recompiled );
		if ( !entries || !before || !after )
		{
			std::cerr << "cannot read " << manifest << ", " << original << " or "
			          << recompiled << '\n';
			return 1;
		}
		return semantics::check_memory_roundtrip(
		           *entries, *before, *after, std::cerr, std::cout )
		    ? 0
		    : 1;
	}

	constexpr std::string_view unified_attribute = ".attribute(.unified(";

	// Neither the UUID pair nor the address qualifier is part of the ld opcode.
	// Compare their multiplicities too: one surviving load must not mask a lost qualifier.
	std::vector<std::string_view> unified_spellings( std::string_view text )
	{
		std::vector<std::string_view> result;
		for ( auto at = text.find( unified_attribute ); at != text.npos;
		    at = text.find( unified_attribute, at + unified_attribute.size() ) )
		{
			const auto end = text.find( "))", at );
			if ( end != text.npos )
			{
				result.push_back( text.substr( at, end + 2 - at ) );
			}
		}
		constexpr std::string_view address = "].unified";
		for ( auto at = text.find( address ); at != text.npos;
		    at = text.find( address, at + address.size() ) )
		{
			result.push_back( address );
		}
		std::sort( result.begin(), result.end() );
		return result;
	}

	// Missing expected opcodes fail the check; other differences in the same family are diagnostic.
	int check_opcodes( const char* manifest, const char* original, const char* recompiled )
	{
		std::filesystem::path entries_path( manifest );
		entries_path.replace_extension( ".entries" );
		const auto entries = read_text( entries_path );
		if ( !entries )
		{
			std::cerr << "cannot read " << entries_path.string() << '\n';
			return 1;
		}
		const auto expected_text = read_text( manifest );
		const auto original_text = read_text( original );
		const auto recompiled_text = read_text( recompiled );
		if ( !expected_text || !original_text || !recompiled_text )
		{
			std::cerr << "cannot read " << manifest << ", " << original << " or "
			          << recompiled << '\n';
			return 1;
		}
		int result = 0;
		if ( original_text->find( unified_attribute ) != std::string::npos )
		{
			const auto expected_unified = unified_spellings( *original_text );
			if ( unified_spellings( *recompiled_text ) != expected_unified )
			{
				std::cerr << "unified declarations or load addresses changed in "
				             "recompiled PTX\n";
				result = 1;
			}
			else
			{
				std::cout << "preserved in recompiled PTX:";
				for ( const auto spelling : expected_unified )
				{
					std::cout << ' ' << spelling;
				}
				std::cout << '\n';
			}
		}
		if ( !semantics::check_entry_opcodes( *entries, *expected_text, *original_text,
		         *recompiled_text, std::cerr, std::cout ) )
		{
			std::cerr << "opcode check failed for " << entries_path.string() << '\n';
			return 1;
		}
		return result;
	}
}

int main( int argc, char** argv )
{
	if ( argc == 5 && std::string_view( argv[ 1 ] ) == "--check-machine" )
	{
		return semantics::check_machine( argv[ 2 ], argv[ 3 ], argv[ 4 ] );
	}
	if ( argc == 5 && std::string_view( argv[ 1 ] ) == "--check-opcodes" )
	{
		return check_opcodes( argv[ 2 ], argv[ 3 ], argv[ 4 ] );
	}
	if ( argc == 5 && std::string_view( argv[ 1 ] ) == "--check-memory" )
	{
		return check_memory( argv[ 2 ], argv[ 3 ], argv[ 4 ] );
	}
	if ( argc == 2 && std::string_view( argv[ 1 ] ) == "--inventory" )
	{
		return semantics::print_inventory( std::cout, std::cerr );
	}
	if ( argc != 2 )
	{
		std::cerr << "usage: kerneldec_generate_probes <output-directory>\n"
		          << "       kerneldec_generate_probes --check-machine <stem.entries> "
		             "<original.sass> <recompiled.sass>\n"
		          << "       kerneldec_generate_probes --check-opcodes <stem.opcodes> "
		             "<original.ptx> <recompiled.ptx>\n"
		          << "       kerneldec_generate_probes --check-memory <stem.entries> "
		             "<original.ptx> <recompiled.ptx>\n"
		          << "       kerneldec_generate_probes --inventory\n"
		          << "Writes generated_probes_sm<target>[_doc]_<index>.ptx and .entries\n"
		          << "plus .opcodes for doc-derived and legacy warp modules.\n";
		return 2;
	}
	const std::filesystem::path directory( argv[ 1 ] );
	std::map<std::string, std::size_t> counts;
	std::size_t total = 0;
	for ( const auto& shard : semantics::probe_modules( semantics::forms() ) )
	{
		const auto path = directory / ( shard.stem + ".ptx" );
		std::ofstream output( path, std::ios::binary | std::ios::trunc );
		const auto module = semantics::generate_module( shard.forms );
		output << module;
		output.close();
		if ( !output )
		{
			std::cerr << "cannot write generated probes: " << path.string() << '\n';
			return 1;
		}
		const auto entries_path = directory / ( shard.stem + ".entries" );
		std::ofstream entries( entries_path, std::ios::binary | std::ios::trunc );
		semantics::write_entry_opcodes( entries, shard );
		entries.close();
		if ( !entries )
		{
			std::cerr << "cannot write expected entry opcodes: "
			          << entries_path.string() << '\n';
			return 1;
		}
		const bool legacy = shard.legacy_warp();
		bool machine = false;
		if ( shard.doc_derived || legacy )
		{
			const auto manifest = directory / ( shard.stem + ".opcodes" );
			std::ofstream opcodes( manifest, std::ios::binary | std::ios::trunc );
			for ( const auto& opcode : semantics::expected_opcodes( shard ) )
			{
				machine = machine || semantics::machine_opcode( opcode );
				opcodes << opcode << ";\n";
			}
			opcodes.close();
			if ( !opcodes )
			{
				std::cerr << "cannot write expected opcodes: " << manifest.string()
				          << '\n';
				return 1;
			}
		}
		std::cout << "module " << shard.stem << ": " << shard.forms.size() << " forms"
		          << ( shard.doc_derived ? " (compile only)" : "" )
		          << ( module.find( unified_attribute ) != std::string::npos ? " [rdc]"
		                                                                     : "" )
		          << ( legacy ? " [legacy]" : "" ) << ( machine ? " [machine]" : "" )
		          << '\n';
		for ( const auto& item : shard.forms )
		{
			++counts[ item.spelling.substr( 0, item.spelling.find( '.' ) ) ];
		}
		total += shard.forms.size();
	}
	for ( const auto& [ family, count ] : counts )
	{
		std::cout << family << ": " << count << '\n';
	}
	std::cout << "total: " << total << '\n';
	return 0;
}
