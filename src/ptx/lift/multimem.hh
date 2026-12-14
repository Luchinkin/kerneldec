#pragma once

#include "context.hh"

#include <kerneldec/ptx/instructions/multimem.hh>

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kerneldec::ptx
{
	// Spellings include the leading dot; absent qualifiers yield an empty string.
	[[nodiscard]] std::string_view element_spelling( multimem_element value );
	[[nodiscard]] std::string_view reduction_spelling( multimem_reduction value );
	[[nodiscard]] std::string_view accumulator_spelling( multimem_accumulator value );
	[[nodiscard]] std::string_view scope_spelling( multimem_scope value );
	[[nodiscard]] bool is_fp8( multimem_element value ) noexcept;
	// Only fp8 uses bit-size registers (8 bits per element).
	[[nodiscard]] scalar_type element_register_type( multimem_element value ) noexcept;

	struct spelling_requirement
	{
		isa_version version{ 1, 0 };
		unsigned architecture{ 10 };
		std::span<const std::string_view> targets{};
	};

	// One doc-derived rule per complete spelling.
	class spelling_catalog
	{
	public:
		void add( std::string name, spelling_requirement required );
		// Builds the rules once every spelling is added.
		void finish();
		[[nodiscard]] std::span<const instruction_rule> rules() const noexcept;
		[[nodiscard]] const instruction_rule* find( std::string_view name ) const;

	private:
		std::vector<std::string> names_;
		std::vector<spelling_requirement> requirements_;
		std::vector<instruction_rule> rules_;
		std::unordered_map<std::string_view, std::size_t> index_;
	};

	[[nodiscard]] read_result read_multimem_address(
	    lift_context& context, const address_operand& address, memory_space space );
}
