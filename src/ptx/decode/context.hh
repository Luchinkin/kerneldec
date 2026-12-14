#pragma once

#include "../lexer.hh"

#include <kerneldec/ptx/instruction.hh>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace kerneldec::ptx
{
	// Rounds IEEE binary64 bits to binary32 bits to nearest, ties to even.
	[[nodiscard]] std::uint32_t round_to_single( std::uint64_t double_bits );
}

namespace kerneldec::ptx::decode
{
	using label_locator = label_operand& ( * )( instruction_operation& operation );

	class context
	{
	public:
		context() = default;
		context( const context& ) = delete;
		context( context&& ) = delete;
		context& operator=( const context& ) = delete;
		context& operator=( context&& ) = delete;

		virtual bool fail( source_span span, std::string message ) = 0;
		[[nodiscard]] virtual const token& current() const = 0;
		[[nodiscard]] virtual std::expected<token, diagnostic> peek() = 0;
		virtual bool advance() = 0;
		virtual bool comma() = 0;
		virtual bool reg( register_operand& result ) = 0;
		// The selector includes its leading dot and is empty if absent.
		virtual bool selected_register( register_operand& result, token& selector ) = 0;
		virtual bool destination( register_or_sink& result, bool allow_sink ) = 0;
		virtual bool second_destination(
		    std::optional<register_or_sink>& result, bool allow_sink ) = 0;
		// Accept a braced register list or expand a matching .v2/.v4 in lane order.
		virtual bool vector( vector_operand& result, std::size_t count, bool allow_sink )
		    = 0;
		[[nodiscard]] virtual bool vector_ahead() const = 0;
		virtual bool vector_register( vector_operand& result ) = 0;
		// Unlike vector(), the braced list may also contain literals.
		virtual bool source_vector( ptx::source_vector& result, std::size_t count ) = 0;
		virtual bool literal( operand& result ) = 0;
		virtual bool source( operand& result ) = 0;
		virtual bool address( address_operand& result, memory_space space ) = 0;
		virtual bool label( label_operand& result, label_locator locate ) = 0;
		// Call and branch directive labels resolve at the end of the body.
		virtual bool directive_reference( source_span& span ) = 0;

	protected:
		~context() = default;
	};

	class mnemonic
	{
	public:
		mnemonic( const token& opcode, context& input );

		[[nodiscard]] std::string_view base() const;
		[[nodiscard]] source_span span() const
		{
			return opcode_.span;
		}
		[[nodiscard]] bool empty() const;
		[[nodiscard]] token modifier() const;
		bool consume( std::string_view name );
		bool type( scalar_type& result, std::string_view what = "type" );
		bool finish();
		bool missing( std::string_view what );
		bool unsupported();
		bool required( std::string_view what );

	private:
		void advance();

		const token& opcode_;
		context& input_;
		std::size_t position_;
	};
}
