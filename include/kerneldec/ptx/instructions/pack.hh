#pragma once

#include <kerneldec/ptx/operands.hh>
#include <kerneldec/ptx/types.hh>

#include <cstdint>
#include <optional>

namespace kerneldec::ptx
{
	// cvt.pack.sat.convertType.abType{.cType} d, a, b{, c} (PTX ISA 9.7.10.25); the
	// convert type is 2, 4, 8 or 16 bits wide and `c` fills the bits above both results.
	struct convert_pack
	{
		std::uint8_t bits{};
		bool is_signed{};
		scalar_type source_type;
		std::optional<scalar_type> fill_type;
		register_operand destination;
		operand first;
		operand second;
		std::optional<operand> fill;
	};
}
