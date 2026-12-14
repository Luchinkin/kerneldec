#pragma once

#include <kerneldec/support/source.hh>

#include <string>

namespace kerneldec
{
	struct diagnostic
	{
		source_span span;
		std::string message;
	};
}
