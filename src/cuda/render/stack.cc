#include "nodes.hh"

#include <string>
#include <string_view>

namespace kerneldec::cuda::render
{
	namespace
	{
		void write_alloca_include( ir::width, std::string_view, std::string& output )
		{
			output += "\n#if defined(_MSC_VER)\n#include <malloc.h>\n#else\n#include "
			          "<alloca.h>\n#endif\n";
		}
	}

	// CUDA `alloca` compiles to `alloca.u64 ptr, size, 16`; converting its generic result
	// back to the local window folds away.
	void emit( context& renderer, const ir::stack_allocate& operation, ir::width type )
	{
		renderer.require_helper( write_alloca_include, ir::width::b8 );
		auto& output = renderer.output();
		output += "static_cast<";
		output += type_name( type );
		output += ">(__cvta_generic_to_local(alloca(";
		renderer.argument( operation.size );
		output += ")))";
	}

	// Alignments above 16 bytes need PTX alloca, which returns a .local address.
	void emit( context& renderer, const ir::stack_allocate_aligned& operation )
	{
		auto& output = renderer.output();
		const bool wide = operation.type == ir::width::b64;
		output += wide ? "asm volatile(\"alloca.u64 %0, %1, "
		               : "asm volatile(\"alloca.u32 %0, %1, ";
		output += decimal( operation.alignment );
		output += wide ? ";\" : \"=l\"(" : ";\" : \"=r\"(";
		renderer.name( 'r', operation.destination.index );
		output += wide ? ") : \"l\"(" : ") : \"r\"(";
		renderer.expression( operation.size );
		output += ") : \"memory\")";
	}

	// NVCC rejects __builtin_stack_save/__builtin_stack_restore. The "memory"
	// clobber prevents stack accesses from moving across either instruction.
	void emit( context& renderer, const ir::stack_save& operation )
	{
		auto& output = renderer.output();
		const bool wide = operation.type == ir::width::b64;
		output += wide ? "asm volatile(\"stacksave.u64 %0;\" : \"=l\"("
		               : "asm volatile(\"stacksave.u32 %0;\" : \"=r\"(";
		renderer.name( 'r', operation.destination.index );
		output += ") : : \"memory\")";
	}

	void emit( context& renderer, const ir::stack_restore& operation )
	{
		auto& output = renderer.output();
		const bool wide = operation.type == ir::width::b64;
		output += wide ? "asm volatile(\"stackrestore.u64 %0;\" : : \"l\"("
		               : "asm volatile(\"stackrestore.u32 %0;\" : : \"r\"(";
		renderer.cast( operation.value, operation.type );
		output += ") : \"memory\")";
	}
}
