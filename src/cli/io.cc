#include "io.hh"

#include <filesystem>
#include <fstream>
#include <ostream>
#include <system_error>
#include <utility>

namespace kerneldec::cli
{
	std::expected<std::string, std::string> read_source( std::string_view path )
	{
		try
		{
			const std::filesystem::path input_path{ path };
			std::error_code error;
			const auto status = std::filesystem::status( input_path, error );
			if ( error || !std::filesystem::exists( status ) )
			{
				return std::unexpected{ "cannot open file" };
			}
			if ( !std::filesystem::is_regular_file( status ) )
			{
				return std::unexpected{ "input is not a regular file" };
			}

			std::ifstream input{ input_path, std::ios::binary | std::ios::ate };
			if ( !input )
			{
				return std::unexpected{ "cannot open file" };
			}

			const auto position = input.tellg();
			if ( position == std::streampos{ -1 } )
			{
				return std::unexpected{ "cannot determine file size" };
			}
			const auto length = static_cast<std::streamoff>( position );
			std::string source;
			if ( !std::in_range<std::size_t>( length )
			    || !std::in_range<std::streamsize>( length )
			    || static_cast<std::size_t>( length ) > source.max_size() )
			{
				return std::unexpected{ "file is too large to read" };
			}

			source.resize( static_cast<std::size_t>( length ) );
			input.seekg( 0, std::ios::beg );
			if ( !input.read( source.data(), static_cast<std::streamsize>( length ) ) )
			{
				return std::unexpected{ "cannot read file" };
			}
			return source;
		}
		catch ( const std::filesystem::filesystem_error& error )
		{
			return std::unexpected{ "cannot access file: " + error.code().message() };
		}
		catch ( const std::ios_base::failure& error )
		{
			return std::unexpected{ "cannot read file: " + error.code().message() };
		}
	}

	void report( std::ostream& err, std::string_view path, std::string_view message )
	{
		err << path << ": error: " << message << '\n';
	}

	void report( std::ostream& err, std::string_view path, std::string_view source,
	    const diagnostic& error )
	{
		const auto location = locate( source, error.span.offset );
		err << path << ':' << location.line << ':' << location.column
		    << ": error: " << error.message << '\n';
	}
}
