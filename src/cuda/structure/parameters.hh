#pragma once

#include <kerneldec/ir/module.hh>

#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace kerneldec::cuda::structure
{
	struct parameter_field
	{
		std::uint32_t offset{};
		ir::width type{};

		bool operator==( const parameter_field& ) const = default;
	};

	// The emitted struct is shared by (size, alignment). Fields are sorted
	// by byte offset; missing keys retain the byte-array representation.
	using parameter_layouts
	    = std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<parameter_field>>;

	// One parameter must expose the full layout of at least two aligned fields.
	// Every user of the footprint must agree; address-taken parameters, grid
	// constants and external array ABIs require byte arrays.
	[[nodiscard]] parameter_layouts recover_parameters( const ir::module& module );
}
