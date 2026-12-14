#pragma once

#include "../instruction_table.hh"

#include <kerneldec/ir/module.hh>
#include <kerneldec/ptx/module.hh>
#include <kerneldec/support/diagnostic.hh>

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace kerneldec::ptx
{
	using check_result = std::expected<void, diagnostic>;
	using lower_result = std::expected<ir::statement_operation, diagnostic>;
	using read_result = std::expected<ir::expression_id, diagnostic>;

	[[nodiscard]] ir::width width_of( unsigned bits );

	// Total bytes across all lanes or array elements. An unsized input omitted
	// at every call has zero bytes and no IR chunks.
	[[nodiscard]] std::uint64_t parameter_bytes( const parameter_declaration& value );
	// The IR values holding `bytes` of a `.param` parameter or variable (little-endian):
	// 8-byte values, the last one rounded up to a power of two. Byte `n` lives in value
	// `n / 8`. Naturally aligned scalars up to 64 bits stay inside one value; a `.b128`
	// store spans two whole values. Native ABI bridges pack and unpack these chunks.
	[[nodiscard]] std::vector<ir::width> parameter_chunks( std::uint64_t bytes );

	[[nodiscard]] constexpr bool is_signed( scalar_type type ) noexcept
	{
		return type.kind == type_class::signed_integer;
	}

	enum class hidden_kind : std::uint8_t
	{
		carry_flag,
	};

	class lift_context
	{
	public:
		// Both maps are indexed by module entry.
		lift_context( const module& program, const entry& input, ir::kernel& output,
		    std::span<const std::optional<std::uint32_t>> functions = {},
		    std::span<const std::optional<std::uint32_t>> kernels = {},
		    bool parameter_copies = false ) noexcept;

		[[nodiscard]] check_result check_register(
		    register_operand operand, operand_role role, scalar_type expected ) const;
		[[nodiscard]] check_result check_operand(
		    const register_operand& value, operand_role role, scalar_type expected ) const;
		[[nodiscard]] check_result check_operand(
		    const operand& value, operand_role role, scalar_type expected ) const;
		[[nodiscard]] check_result check_operand(
		    const address_operand& value, operand_role role, scalar_type expected ) const;
		[[nodiscard]] check_result check_operand(
		    const label_operand& value, operand_role role, scalar_type expected ) const;
		[[nodiscard]] check_result check_operand( const special_register_operand& value,
		    operand_role role, scalar_type expected ) const;
		// The access of `size` bytes lies inside its `.param` variable or parameter;
		// register addresses must be 64-bit and refer to the kernel window.
		[[nodiscard]] check_result check_parameter_range(
		    const address_operand& value, std::uint64_t size ) const;
		[[nodiscard]] static check_result check_literal(
		    const operand& value, scalar_type expected );

		[[nodiscard]] scalar_type register_type( register_id id ) const;
		[[nodiscard]] ir::width expression_width( ir::expression_id id ) const;
		[[nodiscard]] const module& program() const noexcept;
		[[nodiscard]] const entry& scope() const noexcept;
		[[nodiscard]] const variable_declaration& symbol_declaration( symbol_id id ) const;
		[[nodiscard]] memory_space symbol_space( symbol_id id ) const;
		[[nodiscard]] std::uint64_t symbol_bytes( symbol_id id ) const;
		// First IR chunk of a .param variable.
		[[nodiscard]] std::optional<ir::variable_id> parameter_variable(
		    symbol_id id ) const;
		[[nodiscard]] std::optional<std::uint32_t> function_index( function_id id ) const;
		[[nodiscard]] std::optional<std::uint32_t> kernel_index( function_id id ) const;

		// Symbols map to memory variable indexes or, for `.param` variables, their first
		// IR variable; parameters map to their first IR parameter.
		void bind_symbols( std::vector<std::uint32_t> bindings );
		void bind_parameters( std::vector<std::uint32_t> bases );
		[[nodiscard]] std::uint32_t parameter_base( parameter_id id ) const;
		// Device formals whose addresses escape share local storage with direct
		// ld.param/st.param. Only the call boundary uses the by-value chunks.
		void materialize_formals();
		void collect_local_result();
		// Only mov may read a variable's address as a value; cvta uses the address role.
		void allow_symbol_values( bool allowed ) noexcept;

		ir::expression_id append( ir::width type, ir::expression_operation operation );
		ir::expression_id constant( unsigned bits, std::uint64_t value );
		ir::expression_id resize(
		    ir::expression_id value, unsigned bits, bool signed_type = false );
		ir::expression_id read_register( register_id id );
		ir::expression_id read_variable( ir::variable_id id );
		ir::expression_id read_operand( const operand& operand, unsigned bits );
		read_result read_operand( const operand& operand, scalar_type type );
		ir::expression_id read_address( const address_operand& address );
		[[nodiscard]] read_result read_tensor_map_parameter(
		    const address_operand& address );
		// Reads one element of at most 64 bits at the address offset plus `extra_offset`
		// of an input parameter or `.param` variable; the access must lie inside it.
		ir::expression_id read_parameter(
		    const address_operand& address, std::int64_t extra_offset, unsigned bits );
		// Stores consecutive values, each as wide as its expression, into a `.param`
		// variable starting at the address offset.
		lower_result store_parameter(
		    const address_operand& address, std::span<const ir::expression_id> values );
		// Caller-slot cache modifiers require a corresponding lowered call.
		[[nodiscard]] check_result defer_call_cache( const address_operand& address );
		[[nodiscard]] check_result attach_call_staging(
		    std::span<ir::statement> body ) const;
		[[nodiscard]] bool parameter_copies() const noexcept;
		ir::variable_id hidden_variable( hidden_kind kind );

		[[nodiscard]] static ir::statement_operation assign(
		    register_id destination, ir::expression_id value );
		ir::statement_operation assign_relaxed(
		    register_id destination, ir::expression_id value, scalar_type type );

		[[nodiscard]] static std::unexpected<diagnostic> failure(
		    source_span span, std::string message );

	private:
		[[nodiscard]] check_result check_index( const array_index& element ) const;
		ir::expression_id local_formal( const parameter_declaration& formal );
		ir::expression_id chunk_address( ir::expression_id base, std::uint32_t chunk );
		ir::expression_id symbol_address( symbol_id id );
		ir::expression_id function_address( function_id id );
		ir::expression_id parameter_address( parameter_id id );

		const module& program_;
		const entry& input_;
		ir::kernel& output_;
		std::span<const std::optional<std::uint32_t>> functions_;
		std::span<const std::optional<std::uint32_t>> kernels_;
		std::vector<std::uint32_t> bindings_;
		std::vector<std::uint32_t> parameter_bases_;
		std::vector<std::optional<ir::expression_id>> local_inputs_;
		std::optional<ir::expression_id> local_result_;
		bool symbol_values_{};
		bool cached_call_slots_{};
		std::array<std::optional<ir::variable_id>, 1> hidden_{};
		bool parameter_copies_;
	};
}
