#pragma once

#include "../structure/parameters.hh"

#include <kerneldec/ir/module.hh>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::cuda::structure
{
	struct record_plan;
}

namespace kerneldec::cuda::render
{
	[[nodiscard]] std::string decimal( std::uint64_t value );
	[[nodiscard]] std::string_view type_name( ir::width type );
	[[nodiscard]] bool small_integer( ir::width type );
	[[nodiscard]] ir::width computation_width( ir::width type );
	// Multiple results use `<prefix>t<bits>_<bits>...` with members v0, v1, ...
	void result_type(
	    std::string& output, std::string_view prefix, std::span<const ir::width> types );
	void result_struct(
	    std::string& output, std::string_view prefix, std::span<const ir::width> types );

	template <typename Node> inline constexpr bool atomic_expression = false;

	using helper_writer
	    = void ( * )( ir::width type, std::string_view prefix, std::string& output );

	class helper_registry
	{
	public:
		void require( helper_writer writer, ir::width type );
		void write( std::string_view prefix, std::string& output ) const;

	private:
		struct entry
		{
			helper_writer writer{};
			std::array<bool, 5> widths{};
		};

		std::vector<entry> entries_;
	};

	// Module memory variables come first in symbol_address numbering; entry-scope ones
	// get generated names numbered from `local_base`.
	struct symbol_table
	{
		std::span<const ir::memory_variable> module_variables;
		std::span<const std::string> module_names;
		std::size_t local_base{};
		// Callable symbols, including native-layout wrappers for addressed local functions.
		std::span<const std::string> function_names;
		std::span<const std::string> kernel_names;
		std::span<const ir::kernel> functions;
		// Recovered fixed-offset field layouts of by-value kernel parameter aggregates,
		// keyed by (size_bytes, alignment); null when none are eligible.
		const structure::parameter_layouts* parameters{};
	};

	// Guards and returned results identify reads by statement, not expression.
	struct read_site
	{
		std::size_t statement{};
		std::uint32_t variable{};
		ir::expression_id value;
	};

	struct renamed_write
	{
		std::size_t statement{};
		std::uint32_t from{};
		std::uint32_t to{};
	};

	enum class local_kind : std::uint8_t
	{
		bits,
		floating,
		// A write or implicit access requires integer storage.
		fixed_bits,
	};

	// A select needs same-width native arms and at least one read of float
	// storage. Two literals alone do not establish a floating type.
	[[nodiscard]] bool native_scalar( const ir::expression& value,
	    std::span<const ir::expression> expressions, std::span<const local_kind> locals );
	// Only CUDA object functions produce separate channel copies instead of asm outputs.
	[[nodiscard]] bool texture_function( const ir::texture_fetch& operation ) noexcept;

	struct readable_view
	{
		// Read substitutions indexed by expression, variable, or statement and variable.
		std::span<const std::optional<ir::expression_id>> at_read;
		std::span<const std::optional<ir::expression_id>> at_variable;
		std::span<const read_site> at_statement;
		// Empty entries use generated names.
		std::span<const std::string> names;
		std::span<const renamed_write> renamed;
		std::span<const local_kind> locals;
		// Sorted unused texture channels. Omit their declarations and copies, not the fetch.
		std::span<const std::uint32_t> elided;
		bool measuring{};
		// Null until the body has observed record layouts.
		const structure::record_plan* records{};
	};

	class context
	{
	public:
		// Kernels with demangled signatures name their C++ parameters `a<n>` and copy
		// bit reads into `p<n>` values. A readable declaration of an explicit `.param`
		// float scalar names it `float`/`double` directly.
		context( const ir::kernel& kernel, std::string_view prefix, std::string& output,
		    helper_registry& helpers, symbol_table symbols = {},
		    std::span<const std::string> parameter_types = {},
		    bool readable_parameters = false );

		[[nodiscard]] std::string& output();
		void set_output( std::string& output );
		void set_readable( readable_view view );
		[[nodiscard]] bool readable() const noexcept
		{
			return !readable_.at_read.empty();
		}
		[[nodiscard]] bool elided( std::uint32_t variable ) const
		{
			return std::ranges::binary_search( readable_.elided, variable );
		}
		[[nodiscard]] bool compact_addresses() const;
		[[nodiscard]] const structure::record_plan* records() const noexcept
		{
			return readable_.records;
		}
		[[nodiscard]] const structure::parameter_layouts* parameter_layouts() const noexcept
		{
			return symbols_.parameters;
		}
		[[nodiscard]] std::span<const std::optional<ir::expression_id>>
		at_read() const noexcept
		{
			return readable_.at_read;
		}
		[[nodiscard]] std::span<const std::optional<ir::expression_id>>
		at_variable() const noexcept
		{
			return readable_.at_variable;
		}
		// A complete native float or double expression; false emits nothing.
		[[nodiscard]] bool try_float( ir::expression_id id );
		void assigned_value( const ir::assign& operation );
		// The statement being rendered, for its guard, result, and renamed writes.
		void set_statement( std::optional<std::size_t> statement );
		[[nodiscard]] const ir::kernel& kernel() const;
		[[nodiscard]] const ir::expression& at( ir::expression_id id ) const;
		[[nodiscard]] std::string_view prefix() const;
		[[nodiscard]] const ir::memory_variable& memory_variable(
		    std::uint32_t index ) const;
		void require_helper( helper_writer writer, ir::width type );
		void name( char category, std::size_t index );
		// Unlike name('f', index), use the native ABI for addresses and staged calls.
		void function_symbol( std::size_t index );
		void variable_name( std::uint32_t index );
		// Name the addressable parameter object, not its bit representation.
		void parameter_name( std::size_t index );
		// Native float/double from a demangled signature or readable .param declaration.
		[[nodiscard]] bool floating_parameter( std::uint32_t index ) const;
		// Only generic/global .ptr scalars become void*. Never infer pointee
		// type, constness or alignment.
		[[nodiscard]] bool pointer_parameter( std::uint32_t index ) const;
		void parameter_bits( std::uint32_t index );
		[[nodiscard]] bool readable_parameters() const noexcept
		{
			return readable_parameters_;
		}
		void expression( ir::expression_id id );
		// Call or cast argument: keep the folded type without extra parentheses.
		void argument( ir::expression_id id );
		// Unrestricted expression context, e.g. an assignment RHS.
		void value( ir::expression_id id );
		// Guard or returned result of the current statement.
		void read( std::uint32_t variable );
		[[nodiscard]] std::optional<ir::expression_id> replacement(
		    std::uint32_t variable ) const;
		[[nodiscard]] std::optional<ir::expression_id> replaced(
		    ir::expression_id id ) const;
		// The value `id` renders as a literal once active substitutions are applied.
		[[nodiscard]] std::optional<std::uint64_t> literal( ir::expression_id id ) const;
		void operand( ir::expression_id id );
		void binary(
		    ir::expression_id left, std::string_view symbol, ir::expression_id right );
		void begin_cast( ir::width type );
		void cast( ir::expression_id value, ir::width type );
		void arithmetic_operand( ir::expression_id value, ir::width type );
		void integer_binary( ir::expression_id left, std::string_view symbol,
		    ir::expression_id right, ir::width type );

	private:
		void substitute( ir::expression_id value, ir::width type, bool delimited = false );
		[[nodiscard]] bool try_float_conversion( ir::expression_id id );
		[[nodiscard]] bool try_float_select( const ir::select& operation, ir::width type );
		[[nodiscard]] bool floating( std::uint32_t variable ) const;
		void register_read( std::uint32_t variable, bool bits );

		const ir::kernel& kernel_;
		std::string_view prefix_;
		std::string* output_;
		helper_registry& helpers_;
		symbol_table symbols_;
		std::span<const std::string> parameter_types_;
		bool readable_parameters_{};
		std::vector<bool> pointer_parameters_;
		mutable std::optional<bool> compact_addresses_;
		readable_view readable_;
		std::optional<std::size_t> statement_;
	};
}
