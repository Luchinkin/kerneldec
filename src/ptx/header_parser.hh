#pragma once

#include <kerneldec/ptx/module_header.hh>

namespace kerneldec::ptx
{
	class lexer;

	[[nodiscard]] std::expected<module_header, diagnostic> parse_module_header( lexer& input );
}
