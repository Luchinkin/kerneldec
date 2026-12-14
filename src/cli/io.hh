#pragma once

#include <kerneldec/support/diagnostic.hh>

#include <expected>
#include <iosfwd>
#include <string>
#include <string_view>

namespace kerneldec::cli
{
	std::expected<std::string, std::string> read_source( std::string_view path );

	void report( std::ostream& err, std::string_view path, std::string_view message );
	void report( std::ostream& err, std::string_view path, std::string_view source,
	    const diagnostic& error );
}
