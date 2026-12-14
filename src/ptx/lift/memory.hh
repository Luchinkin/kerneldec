#pragma once

#include "context.hh"

#include <string_view>

namespace kerneldec::ptx
{
	// Cached calls use a function pointer even when the source target is direct.
	[[nodiscard]] const address_operand* cached_call_access( const instruction_operation& op );

	[[nodiscard]] ir::address_space lower_space( memory_space space );
	[[nodiscard]] std::string_view space_spelling( memory_space space );

	// The .shared, .local and .const windows also accept 32-bit integer or bit-size address
	// registers, zero-extended per PTX ISA 6.4.1; their address operands are checked here
	// instead of by an operand role.
	[[nodiscard]] constexpr bool window_space( memory_space space ) noexcept
	{
		return space == memory_space::shared || space == memory_space::local
		    || space == memory_space::constant;
	}

	// Reads the address operand of an access in `space`, which is not .param. A variable
	// base must be declared in `space`; generic accesses take registers only.
	// Only ld with a .unified address qualifier can access a .unified variable.
	[[nodiscard]] read_result read_memory_address( lift_context& context,
	    const address_operand& address, memory_space space, bool unified_load = false );
}
