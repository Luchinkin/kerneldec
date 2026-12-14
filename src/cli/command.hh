#pragma once

#include <iosfwd>
#include <span>

namespace kerneldec::cli
{
	int run( std::span<const char* const> arguments, std::ostream& out, std::ostream& err );
}
