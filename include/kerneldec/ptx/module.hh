#pragma once

#include <kerneldec/ptx/instruction.hh>
#include <kerneldec/ptx/module_header.hh>
#include <kerneldec/support/diagnostic.hh>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	enum class linkage_kind : std::uint8_t
	{
		none,
		visible,
		weak,
		external,
		common,
	};

	// Kernel parameters retain their declared layout. Device functions and
	// prototypes flatten small `.param` arrays; `.reg` binds a body register.
	struct parameter_declaration
	{
		std::string name;
		source_span span;
		scalar_type type;
		bool reg{};
		register_id binding{};
		// Element count, zero for scalars and flattened arrays.
		std::uint64_t count{};
		std::uint32_t alignment{};
		// Device-function `.param` arrays of 1, 2, 4 or 8 bytes become bit types.
		// Unsized inputs stay byte arrays sized to the largest direct argument (0 if omitted).
		bool flattened{};
		// A vector `.reg` binds consecutive registers starting at `binding`.
		std::uint8_t lanes{ 1 };
		bool variadic{};
		// Absent without `.ptr`; generic if `.ptr` omits the space.
		// `.ptr .align` constrains the pointee, not the parameter.
		std::optional<memory_space> pointer_space{};
		std::uint32_t pointer_alignment{};
	};

	struct register_declaration
	{
		std::string name;
		source_span span;
		scalar_type type;
	};

	// An initializer element of pointer size at byte `offset`: the generic address of an
	// earlier module `.global`/`.const` variable plus `addend` (`generic(var)+addend`, or
	// the eight `mask()` bytes of it), or the address of a device function.
	struct initializer_address
	{
		std::uint64_t offset{};
		std::variant<symbol_id, function_id> target;
		std::uint64_t addend{};
		source_span span;
		bool masked{};
	};

	// `count` includes all lanes and array extents (0 for scalars or unsized arrays).
	// `vector` counts lanes per element (0 for scalars). Initializers are zero-padded.
	struct variable_declaration
	{
		std::string name;
		source_span span;
		memory_space space;
		scalar_type type;
		std::uint64_t count{};
		std::uint32_t alignment{};
		bool external{};
		std::vector<std::uint8_t> initializer;
		linkage_kind linkage{};
		source_span linkage_span;
		std::uint8_t vector{};
		// Dynamic for `.extern .shared`; sized by the defining module for `.global`/`.const`.
		bool unsized{};
		std::vector<initializer_address> addresses;
		// Declared with array extents (`name[n]...`), so `name[index]` operands apply.
		bool array{};
		std::optional<std::array<std::uint64_t, 2>> unified{};
		source_span attribute_span{};
		bool managed{};
		bool multidimensional{};
	};

	struct label_declaration
	{
		std::string name;
		source_span span;
		std::size_t instruction_index{};
	};

	// `label: .callprototype (results) _ (parameters) {.noreturn};`
	struct call_prototype
	{
		std::string name;
		source_span span;
		std::vector<parameter_declaration> results;
		std::vector<parameter_declaration> parameters;
	};

	// `label: .calltargets f, ...;` or a function address array used as a call table.
	struct call_target_list
	{
		std::string name;
		source_span span;
		std::vector<function_id> functions;
		std::vector<source_span> function_spans;
	};

	// `label: .branchtargets l, ...;`
	struct branch_target_list
	{
		std::string name;
		source_span span;
		std::vector<label_operand> labels;
	};

	template <typename Value> struct directive_value
	{
		Value value{};
		source_span span;
	};

	struct performance_directives
	{
		std::optional<directive_value<std::array<std::uint32_t, 3>>> max_threads;
		std::optional<directive_value<std::array<std::uint32_t, 3>>> required_threads;
		std::optional<directive_value<std::uint32_t>> min_blocks;
		std::optional<directive_value<std::uint32_t>> max_registers;
		std::optional<source_span> noreturn;
		// `.reqnctapercluster`, `.explicitcluster` and `.maxclusterrank`.
		std::optional<directive_value<std::array<std::uint32_t, 3>>> cluster_shape;
		std::optional<source_span> explicit_cluster;
		std::optional<directive_value<std::uint32_t>> max_cluster_rank;
		std::optional<source_span> blocks_are_clusters;
	};

	enum class entry_kind : std::uint8_t
	{
		kernel,
		function,
	};

	// `.param` results are the first `results.size()` entry-scope variables.
	struct entry
	{
		std::string name;
		source_span span;
		source_span name_span;
		entry_kind kind{};
		bool defined{ true };
		linkage_kind linkage{};
		source_span linkage_span;
		std::uint32_t module_variables{};
		std::vector<parameter_declaration> results;
		std::vector<parameter_declaration> parameters;
		performance_directives performance;
		std::vector<register_declaration> registers;
		std::vector<variable_declaration> variables;
		std::vector<label_declaration> labels;
		std::vector<call_prototype> prototypes;
		std::vector<call_target_list> call_targets;
		std::vector<branch_target_list> branch_targets;
		std::vector<instruction> instructions;
		// First use for ISA checks; the byte mask itself belongs to each load.
		std::optional<source_span> frequency;
		std::optional<source_span> used_bytes_mask;
		std::optional<source_span> mma_throughput;
		std::optional<source_span> enable_smem_spilling;
	};

	struct module
	{
		module_header header;
		std::vector<variable_declaration> variables;
		std::vector<entry> entries;
		// Only the first use of each source annotation is needed for ISA checks.
		std::optional<source_span> language{};
		std::optional<source_span> loc_intermediate{};
		std::optional<source_span> intermediate_source_section{};
	};

	[[nodiscard]] const variable_declaration& symbol_declaration(
	    const module& input, const entry& scope, symbol_id symbol ) noexcept;
	[[nodiscard]] std::uint64_t variable_bytes( const variable_declaration& value ) noexcept;

	[[nodiscard]] std::expected<module, diagnostic> parse_module( std::string_view text );
}
