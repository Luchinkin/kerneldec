#include "command.hh"
#include "io.hh"

#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>
#include <kerneldec/ptx/module_header.hh>

#include <ostream>
#include <string_view>

namespace kerneldec::cli
{
	namespace
	{
		constexpr std::string_view usage
		    = "Usage: kerneldec inspect <file.ptx>\n"
		      "       kerneldec decompile [--flat] <file.ptx>\n"
		      "       kerneldec --help\n"
		      "\nInspect module headers only; kernel bodies are not validated.\n"
		      "Decompile supported complete modules to CUDA C++17 on stdout: structured\n"
		      "control flow with folded expressions, or with --flat one statement per\n"
		      "PTX operation under labels.\n";
	}

	int run( std::span<const char* const> arguments, std::ostream& out, std::ostream& err )
	{
		if ( arguments.size() == 1 && std::string_view{ arguments.front() } == "--help" )
		{
			out << usage;
			return 0;
		}

		const std::string_view command{ arguments.empty() ? "" : arguments.front() };
		const bool flat = command == "decompile" && arguments.size() == 3
		    && std::string_view{ arguments[ 1 ] } == "--flat";
		if ( ( arguments.size() != 2 && !flat )
		    || ( command != "inspect" && command != "decompile" ) )
		{
			err << usage;
			return 2;
		}

		const auto* const path = arguments.back();
		const auto text = read_source( path );
		if ( !text )
		{
			report( err, path, text.error() );
			return 1;
		}

		if ( command == "decompile" )
		{
			const auto module = ptx::parse_module( *text );
			if ( !module )
			{
				report( err, path, *text, module.error() );
				return 1;
			}

			const auto lifted = ptx::lift( *module );
			if ( !lifted )
			{
				report( err, path, *text, lifted.error() );
				return 1;
			}

			const auto source = cuda::emit_cuda( *lifted, { .readable = !flat } );
			if ( !source )
			{
				report( err, path, *text, source.error() );
				return 1;
			}

			out << *source;
			return 0;
		}

		const auto header = ptx::parse_module_header( *text );
		if ( !header )
		{
			report( err, path, *text, header.error() );
			return 1;
		}

		out << "PTX version: " << header->version_major << '.' << header->version_minor
		    << "\nTarget: " << header->target;
		for ( const auto& option : header->target_options )
		{
			out << ", " << option.name;
		}
		out << "\nAddress size: " << header->address_size << '\n';
		return 0;
	}
}
