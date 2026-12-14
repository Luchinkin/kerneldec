#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace kerneldec::ptx
{
	enum class type_class : std::uint8_t
	{
		bit,
		unsigned_integer,
		signed_integer,
		floating_point,
		predicate,
		brain_float,
		half_pair,
		brain_float_pair,
	};

	struct scalar_type
	{
		type_class kind{};
		std::uint8_t bits{};

		bool operator==( const scalar_type& ) const = default;
	};

	[[nodiscard]] std::optional<scalar_type> parse_scalar_type(
	    std::string_view name ) noexcept;
}
