#pragma once

#include "analysis.hh"

#include <kerneldec/ir/module.hh>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kerneldec::cuda::structure
{
	enum class node_kind : std::uint8_t
	{
		statement,
		label,
		// `if (test) first else second`.
		conditional,
		// `for`, `while`, or `do ... while` with body `first`.
		loop,
		break_loop,
		continue_loop,
		jump,
		// Falling off the end of the function: returns its results.
		exit,
	};

	enum class loop_kind : std::uint8_t
	{
		infinite,
		pre_test,
		post_test,
		// `for (statement; test; step)`.
		counted,
	};

	// Negation is relative to the original branch guard.
	struct condition
	{
		std::size_t statement{};
		bool negated{};
	};

	struct node
	{
		node_kind kind{};
		std::size_t statement{};
		ir::label_id label;
		condition test;
		loop_kind loop{};
		std::size_t step{};
		std::vector<node> first;
		std::vector<node> second;
	};

	// Only reachable statements remain. Synthetic labels start at the kernel's
	// original label count.
	struct structured_body
	{
		std::vector<node> nodes;
		std::vector<ir::label_id> targets;
		// Whether a jump goes backwards outside a loop.
		bool irreducible{};
	};

	[[nodiscard]] ir::comparison inverse( ir::comparison relation );

	[[nodiscard]] structured_body structure( const ir::kernel& kernel, const fold_plan& plan );
}
