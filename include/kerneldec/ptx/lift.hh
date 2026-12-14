#pragma once

#include <kerneldec/ir/module.hh>
#include <kerneldec/ptx/module.hh>
#include <kerneldec/support/diagnostic.hh>

#include <expected>

namespace kerneldec::ptx
{
	[[nodiscard]] std::expected<ir::module, diagnostic> lift( const module& input );
}
