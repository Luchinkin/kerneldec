#include "memory.hh"
#include "nodes.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		enum class representation : std::uint8_t
		{
			unsigned_integer,
			signed_integer,
			floating_point,
			half,
			brain_float,
		};

		representation representation_of( ir::atomic_operation operation )
		{
			switch ( operation )
			{
			case ir::atomic_operation::signed_minimum:
			case ir::atomic_operation::signed_maximum:
				return representation::signed_integer;
			case ir::atomic_operation::floating_add:
				return representation::floating_point;
			case ir::atomic_operation::half_add:
				return representation::half;
			case ir::atomic_operation::brain_float_add:
				return representation::brain_float;
			default:
				return representation::unsigned_integer;
			}
		}

		std::string_view function_name( ir::atomic_operation operation )
		{
			switch ( operation )
			{
			case ir::atomic_operation::bitwise_and:
				return "atomicAnd";
			case ir::atomic_operation::bitwise_or:
				return "atomicOr";
			case ir::atomic_operation::bitwise_xor:
				return "atomicXor";
			case ir::atomic_operation::exchange:
				return "atomicExch";
			case ir::atomic_operation::add:
			case ir::atomic_operation::floating_add:
			case ir::atomic_operation::half_add:
			case ir::atomic_operation::brain_float_add:
				return "atomicAdd";
			case ir::atomic_operation::increment:
				return "atomicInc";
			case ir::atomic_operation::decrement:
				return "atomicDec";
			case ir::atomic_operation::unsigned_minimum:
			case ir::atomic_operation::signed_minimum:
				return "atomicMin";
			case ir::atomic_operation::unsigned_maximum:
			case ir::atomic_operation::signed_maximum:
				return "atomicMax";
			case ir::atomic_operation::unflushed_float_add:
			case ir::atomic_operation::half_minimum:
			case ir::atomic_operation::half_maximum:
			case ir::atomic_operation::brain_float_minimum:
			case ir::atomic_operation::brain_float_maximum:
				break;
			}
			std::unreachable();
		}

		std::string_view ordered_name( ir::atomic_operation operation )
		{
			switch ( operation )
			{
			case ir::atomic_operation::bitwise_and:
				return "__nv_atomic_fetch_and";
			case ir::atomic_operation::bitwise_or:
				return "__nv_atomic_fetch_or";
			case ir::atomic_operation::bitwise_xor:
				return "__nv_atomic_fetch_xor";
			case ir::atomic_operation::exchange:
				return "__nv_atomic_exchange_n";
			case ir::atomic_operation::add:
			case ir::atomic_operation::floating_add:
				return "__nv_atomic_fetch_add";
			case ir::atomic_operation::unsigned_minimum:
			case ir::atomic_operation::signed_minimum:
				return "__nv_atomic_fetch_min";
			case ir::atomic_operation::unsigned_maximum:
			case ir::atomic_operation::signed_maximum:
				return "__nv_atomic_fetch_max";
			case ir::atomic_operation::increment:
			case ir::atomic_operation::decrement:
			case ir::atomic_operation::half_add:
			case ir::atomic_operation::brain_float_add:
			case ir::atomic_operation::unflushed_float_add:
			case ir::atomic_operation::half_minimum:
			case ir::atomic_operation::half_maximum:
			case ir::atomic_operation::brain_float_minimum:
			case ir::atomic_operation::brain_float_maximum:
				break;
			}
			std::unreachable();
		}

		std::string_view order_name( ir::atomic_order order )
		{
			switch ( order )
			{
			case ir::atomic_order::relaxed:
				return "__NV_ATOMIC_RELAXED";
			case ir::atomic_order::acquire:
				return "__NV_ATOMIC_ACQUIRE";
			case ir::atomic_order::release:
				return "__NV_ATOMIC_RELEASE";
			case ir::atomic_order::acquire_release:
				return "__NV_ATOMIC_ACQ_REL";
			}
			std::unreachable();
		}

		std::string_view scope_name( ir::atomic_scope scope )
		{
			switch ( scope )
			{
			case ir::atomic_scope::device:
				return "__NV_THREAD_SCOPE_DEVICE";
			case ir::atomic_scope::block:
				return "__NV_THREAD_SCOPE_BLOCK";
			case ir::atomic_scope::cluster:
				return "__NV_THREAD_SCOPE_CLUSTER";
			case ir::atomic_scope::system:
				return "__NV_THREAD_SCOPE_SYSTEM";
			}
			std::unreachable();
		}

		// atomicX, atomicX_block and atomicX_system are relaxed at device, block and system
		// scope; every other order and scope uses the __nv_atomic built-ins (no suffix),
		// which emit the same `atom.sem.scope` instruction.
		std::optional<std::string_view> scope_suffix(
		    ir::atomic_order order, ir::atomic_scope scope, bool has_scoped_variants )
		{
			if ( order != ir::atomic_order::relaxed )
			{
				return std::nullopt;
			}
			switch ( scope )
			{
			case ir::atomic_scope::device:
				return "";
			case ir::atomic_scope::block:
				return has_scoped_variants
				    ? std::optional<std::string_view>( "_block" )
				    : std::nullopt;
			case ir::atomic_scope::system:
				return has_scoped_variants
				    ? std::optional<std::string_view>( "_system" )
				    : std::nullopt;
			case ir::atomic_scope::cluster:
				return std::nullopt;
			}
			std::unreachable();
		}

		std::string_view value_type( representation kind, ir::width type )
		{
			const bool wide = type == ir::width::b64;
			switch ( kind )
			{
			case representation::unsigned_integer:
				return wide                  ? "unsigned long long"
				    : type == ir::width::b16 ? "unsigned short"
				                             : "unsigned int";
			case representation::signed_integer:
				return wide ? "long long" : "int";
			case representation::floating_point:
				return wide ? "double" : "float";
			case representation::half:
				return type == ir::width::b16 ? "__half" : "__half2";
			case representation::brain_float:
				return type == ir::width::b16 ? "__nv_bfloat16" : "__nv_bfloat162";
			}
			std::unreachable();
		}

		// The first element of a packed pair occupies the low half.
		template <representation Kind>
		void write_half_support(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			constexpr bool brain = Kind == representation::brain_float;
			const std::string_view pair = brain ? "__nv_bfloat162" : "__half2";
			const std::string_view name = brain ? "bfloat162" : "half2";
			if ( type == ir::width::b16 )
			{
				output += brain ? "\n#include <cuda_bf16.h>\n"
				                : "\n#include <cuda_fp16.h>\n";
				return;
			}
			output += "\nstatic __device__ inline ";
			output += pair;
			output += ' ';
			output += prefix;
			output += "atomic_";
			output += name;
			output += "(std::uint32_t x)\n{\n    return ";
			output += brain
			    ? "__halves2bfloat162(__ushort_as_bfloat16(static_cast<unsigned "
			      "short>(x)), __ushort_as_bfloat16(static_cast<unsigned "
			      "short>(x >> 16)));\n}\n"
			    : "__halves2half2(__ushort_as_half(static_cast<unsigned "
			      "short>(x)), __ushort_as_half(static_cast<unsigned short>(x "
			      ">> 16)));\n}\n";
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += "atomic_";
			output += name;
			output += "_bits(";
			output += pair;
			output += " x)\n{\n    return ";
			output += brain
			    ? "static_cast<std::uint32_t>(__bfloat16_as_ushort(__low2bfloat16(x))) "
			      "| "
			      "static_cast<std::uint32_t>(__bfloat16_as_ushort(__high2bfloat16(x)))"
			      " "
			      "<< 16;\n}\n"
			    : "static_cast<std::uint32_t>(__half_as_ushort(__low2half(x))) | "
			      "static_cast<std::uint32_t>(__half_as_ushort(__high2half(x))) << "
			      "16;\n}\n";
		}

		void require_half_support( context& renderer, representation kind, ir::width type )
		{
			const auto writer = kind == representation::half
			    ? write_half_support<representation::half>
			    : write_half_support<representation::brain_float>;
			renderer.require_helper( writer, ir::width::b16 );
			if ( type == ir::width::b32 )
			{
				renderer.require_helper( writer, ir::width::b32 );
			}
		}

		void write_signed_view(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const bool wide = type == ir::width::b64;
			output += "\nstatic __device__ inline ";
			output += wide ? "long long " : "int ";
			output += prefix;
			output += wide
			    ? "atomic_signed64(std::uint64_t x)\n{\n    return x <= "
			      "0x7fffffffffffffffull ? static_cast<long long>(x) : "
			      "-static_cast<long long>(~x) - 1;\n}\n"
			    : "atomic_signed32(std::uint32_t x)\n{\n    return x <= "
			      "0x7fffffffu ? static_cast<int>(x) : -static_cast<int>(~x) - "
			      "1;\n}\n";
		}

		void signed_view( context& renderer, ir::expression_id value, ir::width type )
		{
			renderer.require_helper( write_signed_view, type );
			auto& output = renderer.output();
			output += renderer.prefix();
			output += type == ir::width::b64 ? "atomic_signed64(" : "atomic_signed32(";
			renderer.argument( value );
			output += ')';
		}

		void argument( context& renderer, representation kind, ir::expression_id value,
		    ir::width type )
		{
			auto& output = renderer.output();
			output += ", ";
			switch ( kind )
			{
			case representation::unsigned_integer:
				if ( type == ir::width::b64 )
				{
					output += "static_cast<unsigned long long>(";
					renderer.argument( value );
					output += ')';
				}
				else
				{
					renderer.argument( value );
				}
				break;
			case representation::signed_integer:
				signed_view( renderer, value, type );
				break;
			case representation::floating_point:
				if ( type == ir::width::b64 )
				{
					output += "__longlong_as_double(";
					signed_view( renderer, value, type );
					output += ')';
				}
				else
				{
					output += "__uint_as_float(";
					renderer.argument( value );
					output += ')';
				}
				break;
			case representation::half:
			case representation::brain_float:
				if ( type == ir::width::b16 )
				{
					output += kind == representation::half
					    ? "__ushort_as_half("
					    : "__ushort_as_bfloat16(";
				}
				else
				{
					output += renderer.prefix();
					output += kind == representation::half
					    ? "atomic_half2("
					    : "atomic_bfloat162(";
				}
				renderer.argument( value );
				output += ')';
				break;
			}
		}

		std::string_view begin_result( context& renderer,
		    const std::optional<ir::variable_id>& destination, representation kind,
		    ir::width type )
		{
			if ( !destination )
			{
				return {};
			}
			auto& output = renderer.output();
			renderer.name( 'r', destination->index );
			output += " = ";
			switch ( kind )
			{
			case representation::unsigned_integer:
				return {};
			case representation::signed_integer:
				renderer.begin_cast( type );
				return ")";
			case representation::floating_point:
				if ( type == ir::width::b64 )
				{
					renderer.begin_cast( type );
					output += "__double_as_longlong(";
					return "))";
				}
				output += "__float_as_uint(";
				return ")";
			case representation::half:
			case representation::brain_float:
				if ( type == ir::width::b16 )
				{
					output += kind == representation::half
					    ? "__half_as_ushort("
					    : "__bfloat16_as_ushort(";
				}
				else
				{
					output += renderer.prefix();
					output += kind == representation::half
					    ? "atomic_half2_bits("
					    : "atomic_bfloat162_bits(";
				}
				return ")";
			}
			std::unreachable();
		}

		void ordering_arguments(
		    context& renderer, ir::atomic_order order, ir::atomic_scope scope )
		{
			auto& output = renderer.output();
			output += ", ";
			output += order_name( order );
			output += ", ";
			output += scope_name( scope );
		}

		// atomicCAS has no 16-bit _block/_system variants.
		bool has_scoped_variants( ir::width type )
		{
			return type != ir::width::b16;
		}

		std::string_view asm_order( std::optional<ir::atomic_order> order )
		{
			constexpr std::string_view names[]{
			    ".relaxed", ".acquire", ".release", ".acq_rel" };
			return order ? names[ std::to_underlying( *order ) ] : "";
		}

		std::string_view asm_scope( std::optional<ir::atomic_scope> scope )
		{
			constexpr std::string_view names[]{ ".gpu", ".cta", ".cluster", ".sys" };
			return scope ? names[ std::to_underlying( *scope ) ] : "";
		}

		std::string_view asm_space( ir::address_space space )
		{
			return space == ir::address_space::global ? ".global"
			    : space == ir::address_space::shared  ? ".shared"
			                                          : "";
		}

		struct wide_atomic
		{
			std::optional<ir::variable_id> destination;
			std::string_view space;
			ir::expression_id address;
			std::optional<ir::expression_id> expected;
			ir::expression_id value;
			std::string_view order;
			std::string_view scope;
			std::optional<ir::expression_id> policy;
		};

		// CUDA rejects 128-bit atomic intrinsics on Windows hosts.
		void emit_wide( context& renderer, const wide_atomic& operation )
		{
			auto& output = renderer.output();
			const auto prefix = renderer.prefix();
			const auto temporary
			    = [ & ]( std::string_view name, ir::expression_id value )
			{
				output += "const ulonglong2 ";
				output += prefix;
				output += name;
				output += " = ";
				renderer.argument( value );
				output += "; ";
			};
			output += "{ ";
			if ( operation.expected )
			{
				temporary( "expected", *operation.expected );
			}
			temporary( "value", operation.value );
			const bool returning = operation.destination.has_value();
			if ( returning )
			{
				output += "ulonglong2 ";
				output += prefix;
				output += "result; ";
			}
			const std::size_t first = returning ? 2 : 0;
			const auto number = [ & ]( std::size_t offset )
			{ return "%" + std::to_string( first + offset ); };
			output += "asm volatile(\"{ .reg .b128 b128_value";
			output += operation.expected ? ", b128_expected" : "";
			output += returning ? ", b128_result; " : "; ";
			std::size_t next = 1;
			if ( operation.expected )
			{
				output += "mov.b128 b128_expected, {" + number( next ) + ", "
				    + number( next + 1 ) + "}; ";
				next += 2;
			}
			output += "mov.b128 b128_value, {" + number( next ) + ", "
			    + number( next + 1 ) + "}; atom";
			output += operation.order;
			output += operation.scope;
			output += operation.space;
			output += operation.expected ? ".cas" : ".exch";
			output += operation.policy ? ".L2::cache_hint.b128 " : ".b128 ";
			output += returning ? "b128_result" : "_";
			output += ", [" + number( 0 ) + "]";
			output += operation.expected ? ", b128_expected" : "";
			output += ", b128_value";
			output += operation.policy ? ", " + number( next + 2 ) + "; " : "; ";
			if ( returning )
			{
				output += "mov.b128 {%0, %1}, b128_result; ";
			}
			output += "}\" : ";
			if ( returning )
			{
				output += "\"=l\"(";
				output += prefix;
				output += "result.x), \"=l\"(";
				output += prefix;
				output += "result.y)";
			}
			output += " : \"l\"(";
			renderer.expression( operation.address );
			output += ')';
			for ( const std::string_view name : { "expected", "value" } )
			{
				if ( name == "expected" && !operation.expected )
				{
					continue;
				}
				for ( const std::string_view half : { ".x", ".y" } )
				{
					output += ", \"l\"(";
					output += prefix;
					output += name;
					output += half;
					output += ')';
				}
			}
			if ( operation.policy )
			{
				output += ", \"l\"(";
				renderer.expression( *operation.policy );
				output += ')';
			}
			output += " : \"memory\"); ";
			if ( returning )
			{
				renderer.name( 'r', operation.destination->index );
				output += " = ";
				output += prefix;
				output += "result; ";
			}
			output += '}';
		}

		template <typename Operation>
		std::optional<ir::atomic_order> spelled_order( const Operation& operation )
		{
			return operation.order_spelled ? std::optional( operation.order )
			                               : std::nullopt;
		}

		template <typename Operation>
		std::optional<ir::atomic_scope> spelled_scope( const Operation& operation )
		{
			return operation.scope_spelled ? std::optional( operation.scope )
			                               : std::nullopt;
		}

		std::string_view constraint( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b64:
				return "l";
			case ir::width::b32:
				return "r";
			default:
				return "h";
			}
		}

		struct asm_spelling
		{
			std::string_view operation;
			std::string type;
		};

		asm_spelling spell(
		    ir::atomic_operation operation, ir::width element, bool signed_add )
		{
			const auto bits = std::to_string( ir::bit_count( element ) );
			const bool pair = element == ir::width::b32;
			switch ( operation )
			{
			case ir::atomic_operation::bitwise_and:
				return { ".and", "b" + bits };
			case ir::atomic_operation::bitwise_or:
				return { ".or", "b" + bits };
			case ir::atomic_operation::bitwise_xor:
				return { ".xor", "b" + bits };
			case ir::atomic_operation::exchange:
				return { ".exch", "b" + bits };
			case ir::atomic_operation::add:
				return { ".add", ( signed_add ? "s" : "u" ) + bits };
			case ir::atomic_operation::floating_add:
				return { ".add", "f" + bits };
			case ir::atomic_operation::unflushed_float_add:
				return { ".add.noftz", "f" + bits };
			case ir::atomic_operation::increment:
				return { ".inc", "u" + bits };
			case ir::atomic_operation::decrement:
				return { ".dec", "u" + bits };
			case ir::atomic_operation::unsigned_minimum:
				return { ".min", "u" + bits };
			case ir::atomic_operation::unsigned_maximum:
				return { ".max", "u" + bits };
			case ir::atomic_operation::signed_minimum:
				return { ".min", "s" + bits };
			case ir::atomic_operation::signed_maximum:
				return { ".max", "s" + bits };
			case ir::atomic_operation::half_add:
				return { ".add.noftz", pair ? "f16x2" : "f16" };
			case ir::atomic_operation::brain_float_add:
				return { ".add.noftz", pair ? "bf16x2" : "bf16" };
			case ir::atomic_operation::half_minimum:
				return { ".min.noftz", pair ? "f16x2" : "f16" };
			case ir::atomic_operation::half_maximum:
				return { ".max.noftz", pair ? "f16x2" : "f16" };
			case ir::atomic_operation::brain_float_minimum:
				return { ".min.noftz", pair ? "bf16x2" : "bf16" };
			case ir::atomic_operation::brain_float_maximum:
				return { ".max.noftz", pair ? "bf16x2" : "bf16" };
			}
			std::unreachable();
		}

		struct asm_atomic
		{
			ir::atomic_operation operation{};
			ir::width element{};
			bool signed_add{};
			bool reduction{};
			ir::address_space space{};
			std::optional<ir::atomic_order> order;
			std::optional<ir::atomic_scope> scope;
			std::optional<ir::expression_id> policy;
		};

		std::string opcode( const asm_atomic& operation, std::uint8_t count )
		{
			const auto spelled
			    = spell( operation.operation, operation.element, operation.signed_add );
			std::string text( operation.reduction ? "red" : "atom" );
			text += asm_order( operation.order );
			text += asm_scope( operation.scope );
			text += asm_space( operation.space );
			text += spelled.operation;
			if ( operation.policy )
			{
				text += ".L2::cache_hint";
			}
			if ( count > 1 )
			{
				text += ".v" + std::to_string( count );
			}
			text += '.';
			text += spelled.type;
			return text;
		}

		void asm_input( context& renderer, ir::expression_id value, ir::width type )
		{
			auto& output = renderer.output();
			output += ", \"";
			output += constraint( type );
			output += "\"(";
			renderer.cast( value, type );
			output += ')';
		}

		// Missing lanes are sinks; a wholly discarded result uses a single `_`.
		void emit_asm( context& renderer, const asm_atomic& operation,
		    std::span<const std::optional<ir::variable_id>> destinations,
		    ir::expression_id address, std::span<const ir::expression_id> values )
		{
			auto& output = renderer.output();
			const auto count = static_cast<std::uint8_t>( values.size() );
			std::size_t outputs = 0;
			for ( const auto& destination : destinations )
			{
				outputs += destination ? 1 : 0;
			}
			const auto number
			    = []( std::size_t index ) { return "%" + std::to_string( index ); };
			output += "asm volatile(\"";
			output += opcode( operation, count );
			output += ' ';
			if ( !operation.reduction )
			{
				if ( outputs == 0 )
				{
					output += '_';
				}
				else
				{
					output += count > 1 ? "{" : "";
					std::size_t next = 0;
					for ( std::size_t index = 0; index < destinations.size();
					    ++index )
					{
						output += index == 0 ? "" : ", ";
						output += destinations[ index ] ? number( next++ )
						                                : "_";
					}
					output += count > 1 ? "}" : "";
				}
				output += ", ";
			}
			output += "[" + number( outputs ) + "], ";
			output += count > 1 ? "{" : "";
			for ( std::size_t index = 0; index < values.size(); ++index )
			{
				output += index == 0 ? "" : ", ";
				output += number( outputs + 1 + index );
			}
			output += count > 1 ? "}" : "";
			if ( operation.policy )
			{
				output += ", " + number( outputs + 1 + values.size() );
			}
			output += ";\" : ";
			bool first = true;
			for ( const auto& destination : destinations )
			{
				if ( !destination )
				{
					continue;
				}
				output += first ? "\"=" : ", \"=";
				first = false;
				output += constraint( operation.element );
				output += "\"(";
				renderer.name( 'r', destination->index );
				output += ')';
			}
			const auto address_type = renderer.at( address ).type;
			output += " : \"";
			output += constraint( address_type );
			output += "\"(";
			renderer.expression( address );
			output += ')';
			for ( const auto value : values )
			{
				asm_input( renderer, value, operation.element );
			}
			if ( operation.policy )
			{
				asm_input( renderer, *operation.policy, ir::width::b64 );
			}
			output += " : \"memory\")";
		}

		// CUDA has relaxed device-scope atomicAdd for half precision, relaxed
		// atomicInc/atomicDec{,_block,_system}, and no cache-hinted or `.noftz.f32` atomics.
		bool has_cuda_api( const ir::atomic_update& operation )
		{
			if ( operation.cache_policy
			    || operation.operation == ir::atomic_operation::unflushed_float_add )
			{
				return false;
			}
			const bool relaxed = operation.order == ir::atomic_order::relaxed;
			switch ( operation.operation )
			{
			case ir::atomic_operation::half_add:
			case ir::atomic_operation::brain_float_add:
				return relaxed && operation.scope == ir::atomic_scope::device;
			case ir::atomic_operation::increment:
			case ir::atomic_operation::decrement:
				return relaxed && operation.scope != ir::atomic_scope::cluster;
			default:
				return true;
			}
		}

		// atomicAdd{,_block,_system} on float2/float4 (sm_90) spells relaxed f32 vector adds
		// that return their old values.
		bool has_cuda_api( const ir::atomic_vector_update& operation )
		{
			return operation.operation == ir::atomic_operation::floating_add
			    && operation.count != 8 && !operation.cache_policy
			    && !operation.reduction
			    && scope_suffix( operation.order, operation.scope, true ).has_value();
		}
	}

	void emit_wide_cluster( context& renderer, const ir::cluster_atomic& operation,
	    std::string_view order, std::string_view scope )
	{
		emit_wide( renderer,
		    { operation.destination, ".shared::cluster", operation.address,
		        operation.compare, operation.value, order, scope, std::nullopt } );
	}

	void emit( context& renderer, const ir::atomic_update& operation )
	{
		auto& output = renderer.output();
		const auto type = renderer.at( operation.value ).type;
		if ( type == ir::width::b128 )
		{
			emit_wide( renderer,
			    { operation.destination, asm_space( operation.space ),
			        operation.address, std::nullopt, operation.value,
			        asm_order( spelled_order( operation ) ),
			        asm_scope( spelled_scope( operation ) ), operation.cache_policy } );
			return;
		}
		if ( !has_cuda_api( operation ) )
		{
			const std::array values{ operation.value };
			emit_asm( renderer,
			    { operation.operation, type, operation.signed_spelling,
			        operation.reduction, operation.space, spelled_order( operation ),
			        spelled_scope( operation ), operation.cache_policy },
			    std::span( &operation.destination, 1 ), operation.address, values );
			return;
		}
		const auto kind = representation_of( operation.operation );
		if ( kind == representation::half || kind == representation::brain_float )
		{
			require_half_support( renderer, kind, type );
		}
		const auto variant = scope_suffix( operation.order, operation.scope, true );
		const auto suffix = begin_result( renderer, operation.destination, kind, type );
		if ( variant )
		{
			output += function_name( operation.operation );
			output += *variant;
		}
		else
		{
			output += ordered_name( operation.operation );
		}
		output += '(';
		space_pointer(
		    renderer, "", value_type( kind, type ), operation.space, operation.address );
		argument( renderer, kind, operation.value, type );
		if ( !variant )
		{
			ordering_arguments( renderer, operation.order, operation.scope );
		}
		output += ')';
		output += suffix;
	}

	void emit( context& renderer, const ir::atomic_compare_exchange& operation )
	{
		auto& output = renderer.output();
		const auto type = renderer.at( operation.expected ).type;
		if ( type == ir::width::b128 )
		{
			emit_wide( renderer,
			    { operation.destination, asm_space( operation.space ),
			        operation.address, operation.expected, operation.desired,
			        asm_order( spelled_order( operation ) ),
			        asm_scope( spelled_scope( operation ) ), std::nullopt } );
			return;
		}
		constexpr auto kind = representation::unsigned_integer;
		const auto variant
		    = scope_suffix( operation.order, operation.scope, has_scoped_variants( type ) );
		if ( variant )
		{
			const auto suffix
			    = begin_result( renderer, operation.destination, kind, type );
			output += "atomicCAS";
			output += *variant;
			output += '(';
			space_pointer( renderer, "", value_type( kind, type ), operation.space,
			    operation.address );
			argument( renderer, kind, operation.expected, type );
			argument( renderer, kind, operation.desired, type );
			output += ')';
			output += suffix;
			return;
		}
		// `expected` holds the old value even on success. Use the strongest legal
		// failure order: NVCC emits one atom.sem.cas with the success order.
		output += "{ ";
		output += value_type( kind, type );
		output += ' ';
		output += renderer.prefix();
		output += "expected = ";
		renderer.argument( operation.expected );
		output += "; __nv_atomic_compare_exchange_n(";
		space_pointer(
		    renderer, "", value_type( kind, type ), operation.space, operation.address );
		output += ", &";
		output += renderer.prefix();
		output += "expected";
		argument( renderer, kind, operation.desired, type );
		output += ", false, ";
		output += order_name( operation.order );
		output += ", ";
		output += order_name( operation.order == ir::atomic_order::acquire
		            || operation.order == ir::atomic_order::acquire_release
		        ? ir::atomic_order::acquire
		        : ir::atomic_order::relaxed );
		output += ", ";
		output += scope_name( operation.scope );
		output += "); ";
		if ( operation.destination )
		{
			renderer.name( 'r', operation.destination->index );
			output += " = ";
			output += renderer.prefix();
			output += "expected; ";
		}
		output += '}';
	}

	void emit( context& renderer, const ir::atomic_vector_update& operation )
	{
		auto& output = renderer.output();
		std::array<ir::expression_id, 8> values{};
		for ( std::size_t index = 0; index < operation.count; ++index )
		{
			values[ index ] = *operation.values[ index ];
		}
		const auto elements = std::span( values ).first( operation.count );
		const auto destinations
		    = std::span( operation.destinations ).first( operation.count );
		if ( !has_cuda_api( operation ) )
		{
			emit_asm( renderer,
			    { operation.operation, operation.element, false, operation.reduction,
			        operation.space, spelled_order( operation ),
			        spelled_scope( operation ), operation.cache_policy },
			    destinations, operation.address, elements );
			return;
		}
		const std::string_view vector = operation.count == 4 ? "float4" : "float2";
		const auto prefix = renderer.prefix();
		const bool returning = std::ranges::any_of( destinations,
		    []( const auto& destination ) { return destination.has_value(); } );
		output += "{ ";
		if ( returning )
		{
			output += "const ";
			output += vector;
			output += ' ';
			output += prefix;
			output += "old = ";
		}
		output += "atomicAdd";
		output += *scope_suffix( operation.order, operation.scope, true );
		output += '(';
		space_pointer( renderer, "", vector, operation.space, operation.address );
		output += ", make_";
		output += vector;
		output += '(';
		for ( std::size_t index = 0; index < elements.size(); ++index )
		{
			output += index == 0 ? "__uint_as_float(" : ", __uint_as_float(";
			renderer.argument( elements[ index ] );
			output += ')';
		}
		output += ")); ";
		for ( std::size_t index = 0; index < destinations.size(); ++index )
		{
			if ( !destinations[ index ] )
			{
				continue;
			}
			renderer.name( 'r', destinations[ index ]->index );
			output += " = __float_as_uint(";
			output += prefix;
			output += "old.";
			output += "xyzw"[ index ];
			output += "); ";
		}
		output += '}';
	}
}
