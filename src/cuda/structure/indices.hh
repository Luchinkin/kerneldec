#pragma once

#include "analysis.hh"

#include <kerneldec/ir/module.hh>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>

namespace kerneldec::cuda::structure
{
	namespace indices
	{
		inline ir::expression_id resolved(
		    const ir::kernel& kernel, const fold_plan& plan, ir::expression_id value )
		{
			for ( ;; )
			{
				const auto* read = std::get_if<ir::variable_read>(
				    &kernel.expressions[ value.index ].operation );
				if ( !read )
				{
					return value;
				}
				std::optional<ir::expression_id> next;
				if ( value.index < plan.at_read.size() )
				{
					next = plan.at_read[ value.index ];
				}
				if ( !next && read->variable.index < plan.at_variable.size() )
				{
					next = plan.at_variable[ read->variable.index ];
				}
				if ( !next )
				{
					return value;
				}
				value = *next;
			}
		}

		struct launch_register
		{
			ir::builtin kind{};
			ir::dimension axis{};
		};

		// Only zero extension preserves every unsigned launch coordinate.
		inline std::optional<launch_register> launch_register_of( const ir::kernel& kernel,
		    const fold_plan& plan, ir::expression_id value, ir::width width )
		{
			value = resolved( kernel, plan, value );
			const auto& expression = kernel.expressions[ value.index ];
			if ( const auto* extension
			    = std::get_if<ir::zero_extend>( &expression.operation ) )
			{
				if ( width != ir::width::b64 || expression.type != ir::width::b64 )
				{
					return std::nullopt;
				}
				value = resolved( kernel, plan, extension->value );
				if ( kernel.expressions[ value.index ].type != ir::width::b32 )
				{
					return std::nullopt;
				}
			}
			else if ( expression.type != width )
			{
				return std::nullopt;
			}
			const auto* read = std::get_if<ir::builtin_read>(
			    &kernel.expressions[ value.index ].operation );
			if ( !read )
			{
				return std::nullopt;
			}
			return launch_register{ read->kind, read->component };
		}
	}

	// Match blockIdx * blockDim + threadIdx on one axis, allowing either
	// operand order but no extra offset.
	inline std::optional<ir::dimension> linear_index_axis(
	    const ir::kernel& kernel, const fold_plan& plan, ir::expression_id value )
	{
		const auto root = indices::resolved( kernel, plan, value );
		const auto& expression = kernel.expressions[ root.index ];
		const auto width = expression.type;
		if ( width != ir::width::b32 && width != ir::width::b64 )
		{
			return std::nullopt;
		}
		const auto* sum = std::get_if<ir::add>( &expression.operation );
		if ( !sum )
		{
			return std::nullopt;
		}
		for ( const auto side : { sum->left, sum->right } )
		{
			const auto thread
			    = indices::launch_register_of( kernel, plan, side, width );
			if ( !thread || thread->kind != ir::builtin::thread_index )
			{
				continue;
			}
			const auto other = side.index == sum->left.index ? sum->right : sum->left;
			const auto product = indices::resolved( kernel, plan, other );
			const auto& scaled = kernel.expressions[ product.index ];
			const auto* multiply = std::get_if<ir::multiply>( &scaled.operation );
			if ( !multiply || scaled.type != width )
			{
				continue;
			}
			const auto block
			    = indices::launch_register_of( kernel, plan, multiply->left, width );
			const auto extent
			    = indices::launch_register_of( kernel, plan, multiply->right, width );
			if ( !block || !extent || block->axis != thread->axis
			    || extent->axis != thread->axis )
			{
				continue;
			}
			const bool ordered = block->kind == ir::builtin::block_index
			    && extent->kind == ir::builtin::block_dimension;
			const bool commuted = block->kind == ir::builtin::block_dimension
			    && extent->kind == ir::builtin::block_index;
			if ( ordered || commuted )
			{
				return thread->axis;
			}
		}
		return std::nullopt;
	}

	struct stored_linear_index
	{
		ir::dimension axis{};
		std::size_t statement{};
	};

	// A unique unguarded write need not execute on every path.
	// The caller checks control flow before renaming the register.
	inline std::optional<stored_linear_index> stored_linear_index_of(
	    const ir::kernel& kernel, const fold_plan& plan, std::uint32_t variable )
	{
		if ( variable < plan.at_variable.size() && plan.at_variable[ variable ] )
		{
			return std::nullopt;
		}
		std::optional<std::size_t> definition;
		for ( std::size_t index = 0; index < plan.effects.size(); ++index )
		{
			const auto& writes = plan.effects[ index ].writes;
			if ( std::ranges::find( writes, variable ) == writes.end() )
			{
				continue;
			}
			if ( definition || plan.removed[ index ] )
			{
				return std::nullopt;
			}
			definition = index;
		}
		if ( !definition )
		{
			return std::nullopt;
		}
		const auto& statement = kernel.statements[ *definition ];
		const auto* assign = std::get_if<ir::assign>( &statement.operation );
		if ( !assign || statement.guard || assign->destination.index != variable )
		{
			return std::nullopt;
		}
		if ( kernel.expressions[ assign->value.index ].type
		    != kernel.variables[ variable ] )
		{
			return std::nullopt;
		}
		const auto axis = linear_index_axis( kernel, plan, assign->value );
		if ( !axis )
		{
			return std::nullopt;
		}
		return stored_linear_index{ *axis, *definition };
	}
}
