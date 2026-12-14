#pragma once

#include "context.hh"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::cuda::render
{
	// Bind operands in layout order, outputs first. Inline asm has no byte
	// constraint, so .b8 registers use 16-bit bindings.
	class inline_asm
	{
	public:
		explicit inline_asm( std::string_view opcode );

		void text( std::string_view value );
		void output( std::uint32_t variable, ir::width type );
		void input( ir::expression_id value, ir::width type );
		void immediate( std::uint64_t value );
		void write( context& renderer ) const;

	private:
		enum class piece_kind : std::uint8_t
		{
			text,
			output,
			input,
			immediate,
		};

		struct piece
		{
			piece_kind kind{};
			std::string text;
			ir::width type{};
			std::uint64_t value{};
		};

		std::string opcode_;
		std::vector<piece> pieces_;
	};

	// `std::uint32_t` etc. for the integer multimem elements; empty for the others.
	[[nodiscard]] std::string_view integer_element_type( ir::multimem_element element );
	[[nodiscard]] std::string_view reduction_tag( ir::multimem_reduction reduction );
	// The value of `value` as `std::int32_t`/`std::int64_t` without implementation-defined
	// conversions.
	void signed_value( context& renderer, ir::expression_id value, ir::width type );
}
