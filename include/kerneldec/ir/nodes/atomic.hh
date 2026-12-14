#pragma once

#include <kerneldec/ir/vocabulary.hh>

#include <array>
#include <cstdint>
#include <optional>

namespace kerneldec::ir
{
	enum class atomic_operation : std::uint8_t
	{
		bitwise_and,
		bitwise_or,
		bitwise_xor,
		exchange,
		add,
		floating_add,
		increment,
		decrement,
		unsigned_minimum,
		unsigned_maximum,
		signed_minimum,
		signed_maximum,
		// IEEE binary16 (b16) or a packed pair of them (b32), without flushing.
		half_add,
		// bfloat16 (b16) or a packed pair of them (b32), without flushing.
		brain_float_add,
		// binary32 add that keeps subnormals in every space (`.noftz.f32`).
		unflushed_float_add,
		// Vector-only half-precision extrema (`.min.noftz`/`.max.noftz`), as min/max.f16{x2}
		// and min/max.bf16{x2}.
		half_minimum,
		half_maximum,
		brain_float_minimum,
		brain_float_maximum,
	};

	enum class atomic_order : std::uint8_t
	{
		relaxed,
		acquire,
		release,
		acquire_release,
	};

	enum class atomic_scope : std::uint8_t
	{
		device,
		block,
		cluster,
		system,
	};

	struct atomic_update
	{
		atomic_operation operation{};
		std::optional<variable_id> destination;
		address_space space{};
		expression_id address;
		expression_id value;
		atomic_order order{};
		atomic_scope scope{};
		// Preserve explicit `.relaxed` and `.gpu` even though they are defaults.
		bool order_spelled{ true };
		bool scope_spelled{ true };
		// A sink `atom` is distinct from `red`. Preserve `.sN` on add and the b64 L2 policy.
		bool reduction{};
		bool signed_spelling{};
		std::optional<expression_id> cache_policy;
	};

	struct atomic_compare_exchange
	{
		std::optional<variable_id> destination;
		address_space space{};
		expression_id address;
		expression_id expected;
		expression_id desired;
		atomic_order order{};
		atomic_scope scope{};
		// b128 assembly preserves explicit `.relaxed` and `.gpu` defaults.
		bool order_spelled{ true };
		bool scope_spelled{ true };
	};

	// Vector atom/red is atomic per element, not per vector. Absent destinations are sinks.
	struct atomic_vector_update
	{
		atomic_operation operation{};
		width element{};
		std::uint8_t count{};
		std::array<std::optional<variable_id>, 8> destinations{};
		address_space space{};
		expression_id address;
		std::array<std::optional<expression_id>, 8> values{};
		atomic_order order{};
		atomic_scope scope{};
		bool order_spelled{ true };
		bool scope_spelled{ true };
		bool reduction{};
		std::optional<expression_id> cache_policy;
	};
}
