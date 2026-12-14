#pragma once

#include <kerneldec/ir/module.hh>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace kerneldec::cuda::structure
{
	// Excludes the guard. Writes may include variable 0 from unused destination
	// slots. `reads` covers only operands read by name, not through expressions.
	// `opaque` means at least one field could not be classified.
	struct statement_effects
	{
		std::vector<ir::expression_id> roots;
		std::vector<std::uint32_t> writes;
		std::vector<std::uint32_t> reads;
		std::vector<ir::label_id> targets;
		bool opaque{};
	};

	[[nodiscard]] statement_effects effects( const ir::statement& statement );

	// Appends operands; returns false for unclassified fields.
	[[nodiscard]] bool children(
	    const ir::expression& value, std::vector<ir::expression_id>& output );

	// Consult only substitutions still active at this rendering site. Unfolding a
	// definition for line length must also stop simplification through that read.
	struct unsigned_expressions
	{
		const ir::kernel& kernel;
		std::span<const std::optional<ir::expression_id>> at_read;
		std::span<const std::optional<ir::expression_id>> at_variable;

		struct result
		{
			ir::expression_id source;
			std::optional<std::uint64_t> literal;
		};

		[[nodiscard]] result simplify( ir::expression_id id ) const;
		[[nodiscard]] result convert( ir::expression_id id, ir::width target ) const;
		// The value of an expression made only of literals, masked to its width.
		[[nodiscard]] std::optional<std::uint64_t> literal( ir::expression_id id ) const;

	private:
		[[nodiscard]] ir::expression_id forwarded( ir::expression_id id ) const;
	};

	// Single-use folds move evaluation to the read. Launch-invariant values
	// can replace multiple reads if their definition dominates all uses.
	struct fold_plan
	{
		struct redirect
		{
			std::size_t statement{};
			std::uint32_t from{};
			std::uint32_t to{};
		};

		struct site
		{
			std::size_t statement{};
			std::uint32_t variable{};
			ir::expression_id value;
		};

		// An assignment rendered at its single read: a variable_read node, or the guard
		// or returned result of statement `use`.
		struct fold
		{
			std::size_t definition{};
			std::size_t use{};
			std::uint32_t variable{};
			std::optional<ir::expression_id> read;
		};

		// Expressions rendered at a variable_read node, indexed by expression.
		std::vector<std::optional<ir::expression_id>> at_read;
		// Expressions rendered for every read of a variable, indexed by variable.
		std::vector<std::optional<ir::expression_id>> at_variable;
		// Guard and returned-result reads that render an expression.
		std::vector<site> at_statement;
		// Statements that render nothing.
		std::vector<bool> removed;
		std::vector<redirect> redirects;
		std::vector<fold> folds;
		std::vector<statement_effects> effects;
	};

	// Unclassified operations force flat output.
	[[nodiscard]] std::optional<fold_plan> plan( const ir::kernel& kernel );

	// Restores the assignment at its original position.
	void unfold( fold_plan& plan, std::size_t index );
}
