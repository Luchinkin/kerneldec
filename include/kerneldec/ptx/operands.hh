#pragma once

#include <kerneldec/support/source.hh>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	struct register_id
	{
		std::uint32_t index{};

		bool operator==( const register_id& ) const = default;
	};

	struct parameter_id
	{
		std::uint32_t index{};

		bool operator==( const parameter_id& ) const = default;
	};

	struct label_id
	{
		std::uint32_t index{};

		bool operator==( const label_id& ) const = default;
	};

	struct symbol_id
	{
		std::uint32_t index{};

		bool operator==( const symbol_id& ) const = default;
	};

	// Indexes the module's entries; as an operand value it is the function's address.
	struct function_id
	{
		std::uint32_t index{};

		bool operator==( const function_id& ) const = default;
	};

	struct register_operand
	{
		register_id id;
		source_span span;
	};

	struct register_or_sink
	{
		std::optional<register_id> id;
		source_span span;

		[[nodiscard]] bool sink() const noexcept
		{
			return !id;
		}
	};

	struct vector_operand
	{
		static constexpr std::size_t capacity = 8;

		std::array<register_or_sink, capacity> elements{};
		std::uint8_t count{};
		source_span span;

		[[nodiscard]] std::span<const register_or_sink> items() const noexcept
		{
			return { elements.data(), count };
		}
	};

	struct label_operand
	{
		label_id id;
		source_span span;
	};

	enum class literal_kind : std::uint8_t
	{
		integer,
		single_precision_bits,
		double_precision,
	};

	struct immediate
	{
		std::uint64_t value{};
		literal_kind kind{};
	};

	// The register index of an array element `var[%r{+k}]` (ISA 6.4.2). ptxas adds the
	// zero-extended low 32 bits of `(index + addend) * scale` to the array's address,
	// where `scale` is the element type's size and the index register is sign-extended
	// (`.s` types), zero-extended, or truncated to 32 bits (measured on sm_120).
	struct array_index
	{
		register_operand index;
		std::uint32_t addend{};
		std::uint32_t scale{};
	};

	enum class parameter_window : std::uint8_t
	{
		implicit,
		function,
		entry,
	};

	// `[base{+offset}]`, or an array element `var[index]` whose constant index (times
	// the element size, modulo 2^32) is `offset`, or whose register index is `element`.
	struct address_operand
	{
		std::variant<register_id, parameter_id, symbol_id> base;
		source_span base_span;
		std::int64_t offset{};
		source_span span;
		std::optional<array_index> element;
		parameter_window window{};
	};

	// A variable or parameter used as a value is its address in its own state space;
	// an array element `var[index]` (mov and cvta) is the address of that element.
	struct operand
	{
		std::variant<register_id, immediate, symbol_id, function_id, parameter_id,
		    address_operand>
		    value;
		source_span span;
	};

	// Keep the lanes out of line: a texture fetch has four such groups and
	// determines the size of every instruction when they are stored inline.
	struct source_vector
	{
		static constexpr std::size_t capacity = 4;

		std::vector<operand> elements;
		source_span span;
	};
}
