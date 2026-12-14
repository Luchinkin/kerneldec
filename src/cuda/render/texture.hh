#pragma once

#include "context.hh"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::cuda::render
{
	// `<prefix>s32(std::uint32_t)`: the 32 bits as `int`, for texture and surface function
	// integer coordinates.
	void write_signed_bits( ir::width type, std::string_view prefix, std::string& output );

	// Number operands in text order: destinations, residency flag, inputs.
	// Export the scoped residency predicate with selp. Byte operands use
	// 16-bit registers.
	class resource_asm
	{
	public:
		resource_asm( context& renderer, std::size_t outputs, bool resident );

		void text( std::string_view value );
		void output( ir::variable_id destination );
		void resident_marker();
		void input( ir::expression_id value );
		// `{a, b, ...}` of `count` inputs, repeating the last one up to `padded` elements
		// (ignored padding).
		void vector(
		    const ir::expression_id* values, std::size_t count, std::size_t padded );
		// Ends the instruction and writes the statement; `resident` receives the predicate.
		void finish( std::optional<ir::variable_id> resident, bool memory );

	private:
		context& renderer_;
		std::string instruction_;
		std::vector<ir::variable_id> outputs_;
		std::vector<ir::expression_id> inputs_;
		std::size_t output_count_{};
		bool resident_{};
	};
}
