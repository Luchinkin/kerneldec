#pragma once

#include "analysis.hh"

#include <kerneldec/ir/module.hh>

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace kerneldec::cuda::structure
{
	struct record_field
	{
		std::uint32_t offset{};
		ir::width type{};
		ir::memory_type element{};

		bool operator==( const record_field& ) const = default;
	};

	// At least two naturally aligned, non-overlapping fields sorted by byte offset.
	struct record_layout
	{
		std::vector<record_field> fields;
	};

	struct record_access
	{
		ir::expression_id base;
		std::uint32_t layout{};
		std::uint32_t offset{};
	};

	// Layouts follow first access order. Lookup uses the exact address
	// expression so member access preserves its evaluation.
	struct record_plan
	{
		[[nodiscard]] std::optional<record_access> lookup(
		    ir::expression_id address, ir::address_space space, ir::width type ) const;

		std::vector<record_layout> layouts;

	private:
		friend record_plan records( const ir::kernel& kernel, const fold_plan& plan );

		struct access
		{
			ir::expression_id address;
			ir::address_space space{};
			ir::width type{};

			[[nodiscard]] auto key() const
			{
				return std::tuple( address.index, std::to_underlying( space ),
				    std::to_underlying( type ) );
			}
		};

		struct entry
		{
			access observed;
			record_access record;
		};

		std::vector<entry> entries_;
	};

	// Group unhinted weak scalar accesses by stable base and address space
	// (global or generic). Dynamic aliases, overlapping fields or conflicting
	// types disqualify the base.
	[[nodiscard]] record_plan records( const ir::kernel& kernel, const fold_plan& plan );
}
