#pragma once

#include "analysis.hh"

#include <kerneldec/ir/module.hh>

#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>

namespace kerneldec::cuda::structure
{
	// `index` counts elements, not bytes.
	struct indexed_access
	{
		ir::expression_id base;
		ir::expression_id index;
	};

	namespace indexed_detail
	{
		// Follow only substitutions still active at this use.
		inline ir::expression_id resolved( const ir::kernel& kernel,
		    std::span<const std::optional<ir::expression_id>> at_read,
		    std::span<const std::optional<ir::expression_id>> at_variable,
		    ir::expression_id value )
		{
			for ( ;; )
			{
				const auto& expression = kernel.expressions[ value.index ];
				const auto* read
				    = std::get_if<ir::variable_read>( &expression.operation );
				if ( !read )
				{
					return value;
				}
				std::optional<ir::expression_id> next;
				if ( value.index < at_read.size() )
				{
					next = at_read[ value.index ];
				}
				if ( !next && read->variable.index < at_variable.size() )
				{
					next = at_variable[ read->variable.index ];
				}
				if ( !next )
				{
					return value;
				}
				value = *next;
			}
		}

		// Without complete substitution tables, trust only explicit constants.
		inline std::optional<std::uint64_t> literal( const ir::kernel& kernel,
		    std::span<const std::optional<ir::expression_id>> at_read,
		    std::span<const std::optional<ir::expression_id>> at_variable,
		    ir::expression_id value )
		{
			if ( value.index >= kernel.expressions.size() )
			{
				return std::nullopt;
			}
			if ( at_read.size() < kernel.expressions.size()
			    || at_variable.size() < kernel.variables.size() )
			{
				value = resolved( kernel, at_read, at_variable, value );
				const auto* constant = std::get_if<ir::constant>(
				    &kernel.expressions[ value.index ].operation );
				return constant ? std::optional{ constant->value } : std::nullopt;
			}
			return unsigned_expressions{ kernel, at_read, at_variable }.literal(
			    value );
		}

		// The helper's std::uint64_t index already zero-extends 32-bit values.
		// Keep sign extension explicit for negative indices.
		inline std::optional<ir::expression_id> index_operand( const ir::kernel& kernel,
		    std::span<const std::optional<ir::expression_id>> at_read,
		    std::span<const std::optional<ir::expression_id>> at_variable,
		    ir::expression_id value )
		{
			value = resolved( kernel, at_read, at_variable, value );
			const auto& expression = kernel.expressions[ value.index ];
			if ( expression.type != ir::width::b64 )
			{
				return std::nullopt;
			}
			if ( const auto* extension
			    = std::get_if<ir::zero_extend>( &expression.operation ) )
			{
				const auto inner
				    = resolved( kernel, at_read, at_variable, extension->value );
				if ( kernel.expressions[ inner.index ].type == ir::width::b32 )
				{
					return inner;
				}
				return std::nullopt;
			}
			return value;
		}

		// Never factor the element size out of narrower arithmetic: the byte
		// offset may have wrapped before widening.
		inline std::optional<ir::expression_id> index_term( const ir::kernel& kernel,
		    std::span<const std::optional<ir::expression_id>> at_read,
		    std::span<const std::optional<ir::expression_id>> at_variable,
		    ir::expression_id value, std::uint32_t bytes )
		{
			value = resolved( kernel, at_read, at_variable, value );
			const auto& expression = kernel.expressions[ value.index ];
			if ( expression.type != ir::width::b64 )
			{
				return std::nullopt;
			}
			if ( const auto* product
			    = std::get_if<ir::multiply>( &expression.operation ) )
			{
				const auto left
				    = literal( kernel, at_read, at_variable, product->left );
				const auto right
				    = literal( kernel, at_read, at_variable, product->right );
				if ( left && right )
				{
					return std::nullopt;
				}
				if ( left )
				{
					return *left == bytes ? index_operand( kernel, at_read,
					                            at_variable, product->right )
					                      : std::nullopt;
				}
				if ( right )
				{
					return *right == bytes ? index_operand( kernel, at_read,
					                             at_variable, product->left )
					                       : std::nullopt;
				}
				return std::nullopt;
			}
			if ( const auto* shift
			    = std::get_if<ir::shift_left>( &expression.operation ) )
			{
				const auto amount
				    = literal( kernel, at_read, at_variable, shift->amount );
				if ( !amount || *amount >= 32
				    || ( std::uint32_t{ 1 } << *amount ) != bytes )
				{
					return std::nullopt;
				}
				return index_operand( kernel, at_read, at_variable, shift->value );
			}
			return std::nullopt;
		}
	}

	// If both addends have element scale, the pointer is ambiguous.
	[[nodiscard]] inline std::optional<indexed_access> indexed( const ir::kernel& kernel,
	    std::span<const std::optional<ir::expression_id>> at_read,
	    std::span<const std::optional<ir::expression_id>> at_variable,
	    ir::expression_id address, ir::width width )
	{
		const auto bits = ir::bit_count( width );
		if ( bits < 8 || bits % 8 != 0 )
		{
			return std::nullopt;
		}
		const auto bytes = static_cast<std::uint32_t>( bits / 8 );
		if ( !std::has_single_bit( bytes ) )
		{
			return std::nullopt;
		}
		if ( address.index >= kernel.expressions.size() )
		{
			return std::nullopt;
		}
		const auto root = indexed_detail::resolved( kernel, at_read, at_variable, address );
		const auto& expression = kernel.expressions[ root.index ];
		if ( expression.type != ir::width::b64 )
		{
			return std::nullopt;
		}
		const auto* sum = std::get_if<ir::add>( &expression.operation );
		if ( !sum )
		{
			return std::nullopt;
		}
		const auto left
		    = indexed_detail::index_term( kernel, at_read, at_variable, sum->left, bytes );
		const auto right
		    = indexed_detail::index_term( kernel, at_read, at_variable, sum->right, bytes );
		if ( left && right )
		{
			return std::nullopt;
		}
		if ( !left && !right )
		{
			return std::nullopt;
		}
		const auto base = left ? sum->right : sum->left;
		if ( kernel.expressions[ base.index ].type != ir::width::b64 )
		{
			return std::nullopt;
		}
		return indexed_access{ base, left ? *left : *right };
	}
}
