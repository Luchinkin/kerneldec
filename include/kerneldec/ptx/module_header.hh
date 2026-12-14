#pragma once

#include <kerneldec/support/diagnostic.hh>

#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::ptx
{
	struct target_option
	{
		std::string name;
		source_span span;
	};

	// Keep all architectures across consecutive `.target` lists. As in ptxas,
	// the last architecture wins; non-architecture entries are options.
	struct module_header
	{
		unsigned version_major{};
		unsigned version_minor{};
		std::string target;
		std::vector<target_option> architectures;
		std::vector<target_option> target_options;
		unsigned address_size{ 32 };
		source_span span;
		source_span version_span;
		source_span target_span;
		std::optional<source_span> address_size_span;
	};

	[[nodiscard]] std::expected<module_header, diagnostic> parse_module_header(
	    std::string_view text );
}
