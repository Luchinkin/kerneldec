#pragma once

#include <cstddef>
#include <string_view>

namespace kerneldec
{
	struct source_span
	{
		std::size_t offset{};
		std::size_t length{};
	};

	struct source_location
	{
		std::size_t line{};
		std::size_t column{};
	};

	[[nodiscard]] source_location locate( std::string_view text, std::size_t offset ) noexcept;
}
