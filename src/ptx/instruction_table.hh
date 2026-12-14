#pragma once

#include "target.hh"

#include <kerneldec/ptx/instruction.hh>

#include <array>
#include <span>
#include <string>
#include <string_view>

namespace kerneldec::ptx
{
	enum class operand_role
	{
		exact,
		wide,
		predicate,
		shift_amount,
		relaxed_destination,
		relaxed_source,
		conversion_source,
		address,
		parameter,
		special,
		label,
	};

	struct type_set
	{
		unsigned classes{};
		unsigned minimum_bits{};
		unsigned maximum_bits{};

		[[nodiscard]] bool contains( scalar_type type ) const noexcept;
	};

	[[nodiscard]] constexpr unsigned class_bit( type_class kind ) noexcept
	{
		return 1u << static_cast<unsigned>( kind );
	}

	namespace type_sets
	{
		inline constexpr auto integer_classes = class_bit( type_class::unsigned_integer )
		    | class_bit( type_class::signed_integer );
		inline constexpr auto data_classes = integer_classes | class_bit( type_class::bit );
		inline constexpr type_set integers{ integer_classes, 16, 64 };
		inline constexpr type_set signed_integers{
		    class_bit( type_class::signed_integer ), 16, 64 };
		inline constexpr type_set unsigned_integers{
		    class_bit( type_class::unsigned_integer ), 16, 64 };
		inline constexpr type_set bits{ class_bit( type_class::bit ), 16, 64 };
		inline constexpr type_set data_types{ data_classes, 16, 64 };
		inline constexpr type_set memory_types{ data_classes, 8, 64 };
	}

	struct instruction_rule
	{
		std::string_view mnemonic;
		type_set types;
		std::span<const operand_role> roles;
		isa_version version{ 1, 0 };
		unsigned architecture{ 10 };
		// Architecture- or family-specific targets (provides_target_features); empty = any.
		std::span<const std::string_view> targets{};
		// Recreated from the PTX ISA documentation for targets the test GPU cannot run;
		// validated by compile-only probes (form::doc_derived), never executed.
		bool doc_derived{};
	};

	using operand_reference = std::variant<const register_operand*, const operand*,
	    const address_operand*, const special_register_operand*, const label_operand*>;

	struct instruction_view
	{
		const instruction_rule* rule{};
		std::array<scalar_type, 3> types{};
		unsigned type_count{};
		std::array<operand_reference, 8> operands{};
		const instruction_rule* memory_base{};
		const cache_hints* memory_hints{};
	};

	[[nodiscard]] std::span<const std::span<const instruction_rule>> instruction_rules();
	[[nodiscard]] instruction_view describe_instruction(
	    const instruction_operation& operation );
	[[nodiscard]] std::string type_name( scalar_type type );
	[[nodiscard]] std::string mnemonic_name( const instruction_view& instruction );
	[[nodiscard]] bool is_integer_or_bit( scalar_type type ) noexcept;
}
