#pragma once

#include "decode/context.hh"

namespace kerneldec::ptx
{
	bool decode_instruction(
	    const token& opcode, decode::context& input, instruction_operation& result );
}
