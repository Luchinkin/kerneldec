#pragma once

#include <compare>
#include <span>
#include <string>
#include <string_view>

namespace kerneldec::ptx
{
	struct isa_version
	{
		unsigned major{};
		unsigned minor{};

		auto operator<=>( const isa_version& ) const = default;
	};

	struct target
	{
		std::string_view name;
		isa_version introduced;
		unsigned architecture{};
		std::string_view renamed_to;
	};

	[[nodiscard]] const target* find_target( std::string_view name ) noexcept;

	// Match any listed target, or all if the list is empty. sm_<n>a requires
	// an exact match; sm_<n>f accepts f/a targets in the same family at sm_<n> or later.
	[[nodiscard]] bool provides_target_features(
	    std::string_view name, std::span<const std::string_view> required ) noexcept;
	[[nodiscard]] std::string target_list( std::span<const std::string_view> targets );
}
