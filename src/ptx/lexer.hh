#pragma once

#include <kerneldec/support/diagnostic.hh>

#include <cstddef>
#include <expected>
#include <locale>
#include <optional>
#include <string_view>

namespace kerneldec::ptx
{
	enum class token_kind
	{
		end,
		identifier,
		integer,
		floating,
		sink,
		dot,
		comma,
		semicolon,
		colon,
		left_paren,
		right_paren,
		left_brace,
		right_brace,
		left_bracket,
		right_bracket,
		less,
		greater,
		at,
		bang,
		pipe,
		plus,
		minus,
		equals,
		star,
		slash,
		percent,
		tilde,
		ampersand,
		caret,
		question,
		shift_left,
		shift_right,
		less_equal,
		greater_equal,
		equal_equal,
		not_equal,
		logical_and,
		logical_or,
		string
	};

	struct token
	{
		token_kind kind;
		std::string_view text;
		source_span span;
	};

	class lexer
	{
	public:
		explicit lexer( std::string_view source );

		[[nodiscard]] std::expected<token, diagnostic> next();
		[[nodiscard]] std::expected<token, diagnostic> peek();
		[[nodiscard]] std::size_t offset() const noexcept;
		[[nodiscard]] std::string_view source() const noexcept;
		void begin_module_body() noexcept;
		// Called immediately after consuming .source_begin, before any lookahead.
		void skip_intermediate_source( source_span opening );

	private:
		std::expected<token, diagnostic> scan();
		std::expected<token, diagnostic> scan_number();
		std::expected<token, diagnostic> scan_string();
		[[nodiscard]] bool follows( std::size_t position ) const;

		std::string_view source_;
		const std::ctype<char>& characters_;
		std::size_t offset_{};
		bool module_body_{};
		std::optional<diagnostic> failure_;
		std::optional<token> lookahead_;
	};
}
