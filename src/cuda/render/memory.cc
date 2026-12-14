#include "memory.hh"

#include "../structure/indexed.hh"
#include "../structure/records.hh"

#include "nodes.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view cache_intrinsic( ir::memory_access access )
		{
			switch ( access )
			{
			case ir::memory_access::cache_all:
				return "__ldca";
			case ir::memory_access::cache_global:
				return "__ldcg";
			case ir::memory_access::cache_streaming:
				return "__ldcs";
			case ir::memory_access::last_use:
				return "__ldlu";
			case ir::memory_access::cache_volatile:
				return "__ldcv";
			case ir::memory_access::non_coherent:
				return "__ldg";
			default:
				std::unreachable();
			}
		}

		std::string_view store_intrinsic( ir::memory_access access )
		{
			switch ( access )
			{
			case ir::memory_access::write_back:
				return "__stwb";
			case ir::memory_access::cache_global:
				return "__stcg";
			case ir::memory_access::cache_streaming:
				return "__stcs";
			case ir::memory_access::write_through:
				return "__stwt";
			default:
				std::unreachable();
			}
		}

		std::string_view atomic_order( ir::memory_access access )
		{
			switch ( access )
			{
			case ir::memory_access::relaxed:
				return "__NV_ATOMIC_RELAXED";
			case ir::memory_access::acquire:
				return "__NV_ATOMIC_ACQUIRE";
			case ir::memory_access::release:
				return "__NV_ATOMIC_RELEASE";
			default:
				std::unreachable();
			}
		}

		std::string_view atomic_scope( ir::memory_scope scope )
		{
			switch ( scope )
			{
			case ir::memory_scope::block:
				return "__NV_THREAD_SCOPE_BLOCK";
			case ir::memory_scope::device:
				return "__NV_THREAD_SCOPE_DEVICE";
			case ir::memory_scope::system:
				return "__NV_THREAD_SCOPE_SYSTEM";
			case ir::memory_scope::cluster:
				return "__NV_THREAD_SCOPE_CLUSTER";
			}
			std::unreachable();
		}

		bool ordered( ir::memory_access access )
		{
			return access == ir::memory_access::relaxed
			    || access == ir::memory_access::acquire
			    || access == ir::memory_access::release;
		}

		std::string_view vector_type( ir::width element, std::size_t count )
		{
			switch ( element )
			{
			case ir::width::b8:
				return count == 2 ? "uchar2" : "uchar4";
			case ir::width::b16:
				return count == 2 ? "ushort2" : "ushort4";
			case ir::width::b32:
				return count == 2 ? "uint2" : "uint4";
			case ir::width::b64:
				return count == 2 ? "ulonglong2" : "ulonglong4_32a";
			case ir::width::b128:
				return "ulonglong2";
			case ir::width::b1:
				break;
			}
			std::unreachable();
		}

		// Byte lanes use 16-bit operands. Lanes past the fourth need a second temporary.
		std::string_view operand_vector( ir::width operand, std::size_t count )
		{
			if ( count == 3 )
			{
				return operand == ir::width::b64 ? "ulonglong3" : "uint3";
			}
			if ( operand == ir::width::b128 || count >= 2 )
			{
				return vector_type( operand, std::min<std::size_t>( count, 4 ) );
			}
			switch ( operand )
			{
			case ir::width::b16:
				return "ushort1";
			case ir::width::b32:
				return "uint1";
			case ir::width::b64:
				return "ulonglong1";
			default:
				std::unreachable();
			}
		}

		std::string_view constraint( ir::width operand )
		{
			switch ( operand )
			{
			case ir::width::b16:
				return "h";
			case ir::width::b32:
				return "r";
			case ir::width::b64:
			case ir::width::b128:
				return "l";
			default:
				std::unreachable();
			}
		}

		bool non_coherent_cache( ir::memory_access access )
		{
			return access == ir::memory_access::cache_all_non_coherent
			    || access == ir::memory_access::cache_global_non_coherent
			    || access == ir::memory_access::cache_streaming_non_coherent;
		}

		std::string_view cache_operator( ir::memory_access access )
		{
			constexpr std::pair<ir::memory_access, std::string_view> operators[]{
			    { ir::memory_access::cache_all, ".ca" },
			    { ir::memory_access::cache_global, ".cg" },
			    { ir::memory_access::cache_streaming, ".cs" },
			    { ir::memory_access::last_use, ".lu" },
			    { ir::memory_access::cache_volatile, ".cv" },
			    { ir::memory_access::write_back, ".wb" },
			    { ir::memory_access::write_through, ".wt" },
			    { ir::memory_access::non_coherent, ".nc" },
			    { ir::memory_access::cache_all_non_coherent, ".ca.nc" },
			    { ir::memory_access::cache_global_non_coherent, ".cg.nc" },
			    { ir::memory_access::cache_streaming_non_coherent, ".cs.nc" } };
			for ( const auto& [ kind, name ] : operators )
			{
				if ( kind == access )
				{
					return name;
				}
			}
			return {};
		}

		void element_type( std::string& output, ir::memory_type type, ir::width element )
		{
			constexpr char kinds[]{ 'b', 'u', 's', 'f' };
			output += '.';
			output += kinds[ std::to_underlying( type ) ];
			output += decimal( ir::bit_count( element ) );
		}

		std::string opcode( std::string_view base, ir::memory_access access,
		    ir::memory_scope scope, ir::address_space space, std::size_t count,
		    ir::memory_type type, ir::width element, const ir::cache_hints& hints )
		{
			std::string result( base );
			if ( hints.mmio )
			{
				result += ".mmio";
			}
			if ( hints.explicit_weak )
			{
				result += ".weak";
			}
			const auto scope_name = scope == ir::memory_scope::block ? ".cta"
			    : scope == ir::memory_scope::device                  ? ".gpu"
			    : scope == ir::memory_scope::cluster                 ? ".cluster"
			                                                         : ".sys";
			switch ( access )
			{
			case ir::memory_access::volatile_access:
				result += ".volatile";
				break;
			case ir::memory_access::relaxed:
				result += ".relaxed";
				result += scope_name;
				break;
			case ir::memory_access::acquire:
				result += ".acquire";
				result += scope_name;
				break;
			case ir::memory_access::release:
				result += ".release";
				result += scope_name;
				break;
			default:
				break;
			}
			switch ( space )
			{
			case ir::address_space::global:
				result += ".global";
				break;
			case ir::address_space::shared:
				result += hints.cta_qualifier ? ".shared::cta" : ".shared";
				break;
			case ir::address_space::local:
				result += ".local";
				break;
			case ir::address_space::constant:
				result += ".const";
				break;
			case ir::address_space::generic:
				break;
			case ir::address_space::param:
				result += hints.entry_qualifier ? ".param::entry" : ".param";
				break;
			}
			result += cache_operator( access );
			constexpr std::string_view l1[]{ "", ".L1::evict_first", ".L1::evict_last",
			    ".L1::no_allocate", ".L1::evict_normal", ".L1::evict_unchanged" };
			constexpr std::string_view l2[]{
			    "", ".L2::evict_normal", ".L2::evict_first", ".L2::evict_last" };
			result += l1[ std::to_underlying( hints.level1 ) ];
			result += l2[ std::to_underlying( hints.level2 ) ];
			if ( hints.policy )
			{
				result += ".L2::cache_hint";
			}
			if ( hints.prefetch_size != 0 )
			{
				result += ".L2::" + std::to_string( hints.prefetch_size ) + "B";
			}
			if ( count > 1 )
			{
				result += ".v";
				result += std::to_string( count );
			}
			element_type( result, type, element );
			if ( hints.readonly_proxy )
			{
				result += ".proxy::readonly";
			}
			return result;
		}

		// Sink lanes keep their physical position but consume no asm operand.
		void operand_list(
		    std::string& output, std::size_t first, std::size_t count, std::uint8_t sinks )
		{
			if ( count > 1 )
			{
				output += '{';
			}
			for ( std::size_t item = 0; item < count; ++item )
			{
				if ( item != 0 )
				{
					output += ", ";
				}
				if ( ( sinks & ( 1u << item ) ) != 0 )
				{
					output += '_';
				}
				else
				{
					output += '%';
					output += std::to_string( first++ );
				}
			}
			if ( count > 1 )
			{
				output += '}';
			}
		}

		void member( context& renderer, std::string_view name, std::size_t index )
		{
			auto& output = renderer.output();
			output += renderer.prefix();
			output += name;
			output += index >= 4 ? "_high." : ".";
			output += "xyzw"[ index % 4 ];
		}

		// Each direction has its own registry key; a typed pointer helper is
		// shared by every element type and cv-qualification in the same window.
		template <ir::address_space Space>
		void write_pointer( ir::width, std::string_view prefix, std::string& output );

		template <ir::address_space Space>
		void write_to_space( ir::width, std::string_view prefix, std::string& output );

		struct window
		{
			std::string_view name;
			helper_writer pointer;
			helper_writer to_space;
		};

		template <ir::address_space Space>
		constexpr window named_window( std::string_view name )
		{
			return { name, write_pointer<Space>, write_to_space<Space> };
		}

		window window_of( ir::address_space space )
		{
			switch ( space )
			{
			case ir::address_space::global:
				return named_window<ir::address_space::global>( "global" );
			case ir::address_space::shared:
				return named_window<ir::address_space::shared>( "shared" );
			case ir::address_space::local:
				return named_window<ir::address_space::local>( "local" );
			case ir::address_space::constant:
				return named_window<ir::address_space::constant>( "constant" );
			case ir::address_space::param:
				return named_window<ir::address_space::param>( "grid_constant" );
			case ir::address_space::generic:
				break;
			}
			std::unreachable();
		}

		template <ir::address_space Space>
		void write_pointer( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = window_of( Space ).name;
			output += "\ntemplate <typename T>\nstatic __device__ inline T* ";
			output += prefix;
			output += name;
			output += "(std::uint64_t address)\n{\n    return static_cast<T*>(__cvta_";
			output += name;
			output += "_to_generic(address));\n}\n";
		}

		template <ir::address_space Space>
		void write_to_space( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = window_of( Space ).name;
			output += "\nstatic __device__ inline std::uint64_t ";
			output += prefix;
			output += "to_";
			output += name;
			output += "(std::uint64_t address)\n{\n"
			          "    return static_cast<std::uint64_t>(__cvta_generic_to_";
			output += name;
			output += "(reinterpret_cast<const void*>(address)));\n}\n";
		}

		std::string_view floating_type( ir::width type )
		{
			return type == ir::width::b64 ? "double" : "float";
		}

		// Copy bytes to avoid type punning. Global addresses require an explicit
		// conversion to generic pointers even when their bits coincide.
		void write_load_global( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T>\nstatic __device__ inline T ";
			output += prefix;
			output += "load_global(std::uint64_t address)\n{\n    T value;\n"
			          "    memcpy(&value, static_cast<const "
			          "void*>(__cvta_global_to_generic(address)), sizeof(value));\n"
			          "    return value;\n}\n";
		}

		void write_load_generic( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T>\nstatic __device__ inline T ";
			output += prefix;
			output += "load_generic(std::uint64_t address)\n{\n    T value;\n"
			          "    memcpy(&value, reinterpret_cast<const void*>(address), "
			          "sizeof(value));\n"
			          "    return value;\n}\n";
		}

		void write_store_global( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T>\nstatic __device__ inline void ";
			output += prefix;
			output
			    += "store_global(std::uint64_t address, T value)\n{\n"
			       "    memcpy(static_cast<void*>(__cvta_global_to_generic(address)), "
			       "&value, sizeof(value));\n}\n";
		}

		void write_store_generic( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T>\nstatic __device__ inline void ";
			output += prefix;
			output += "store_generic(std::uint64_t address, T value)\n{\n"
			          "    memcpy(reinterpret_cast<void*>(address), &value, "
			          "sizeof(value));\n}\n";
		}

		// Compute the address in unsigned 64-bit arithmetic, not pointer arithmetic.
		void write_global_array( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T>\nstruct ";
			output += prefix;
			output
			    += "global_array\n{\n    std::uint64_t base;\n"
			       "    __device__ inline T operator[](std::uint64_t index) const\n"
			       "    {\n"
			       "        const std::uint64_t address = base + index * sizeof(T);\n"
			       "        T value;\n"
			       "        memcpy(&value, static_cast<const "
			       "void*>(__cvta_global_to_generic(address)), sizeof(value));\n"
			       "        return value;\n"
			       "    }\n"
			       "    __device__ inline void store(std::uint64_t index, T value) "
			       "const\n"
			       "    {\n"
			       "        const std::uint64_t address = base + index * sizeof(T);\n"
			       "        "
			       "memcpy(static_cast<void*>(__cvta_global_to_generic(address)), "
			       "&value, sizeof(value));\n"
			       "    }\n};\n";
		}

		void write_generic_array( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T>\nstruct ";
			output += prefix;
			output
			    += "generic_array\n{\n    std::uint64_t base;\n"
			       "    __device__ inline T operator[](std::uint64_t index) const\n"
			       "    {\n"
			       "        const std::uint64_t address = base + index * sizeof(T);\n"
			       "        T value;\n"
			       "        memcpy(&value, reinterpret_cast<const void*>(address), "
			       "sizeof(value));\n"
			       "        return value;\n"
			       "    }\n"
			       "    __device__ inline void store(std::uint64_t index, T value) "
			       "const\n"
			       "    {\n"
			       "        const std::uint64_t address = base + index * sizeof(T);\n"
			       "        memcpy(reinterpret_cast<void*>(address), &value, "
			       "sizeof(value));\n"
			       "    }\n};\n";
		}

		bool native_scalar_access( ir::address_space space, ir::memory_access access,
		    ir::memory_type element, const ir::cache_hints& hints, ir::width type ) noexcept
		{
			return ( type == ir::width::b32 || type == ir::width::b64 )
			    && element == ir::memory_type::floating_point
			    && access == ir::memory_access::weak && !hints.any()
			    && !hints.explicit_weak
			    && ( space == ir::address_space::global
			        || space == ir::address_space::generic );
		}

		struct scalar_access
		{
			enum class form : std::uint8_t
			{
				record,
				indexed,
			};

			form kind{};
			ir::expression_id base{};
			std::uint32_t layout{};
			std::uint32_t offset{};
			ir::expression_id index{};
		};

		std::optional<scalar_access> structured_access( context& renderer,
		    ir::address_space space, ir::expression_id address, ir::width type )
		{
			if ( !renderer.readable() )
			{
				return std::nullopt;
			}
			if ( const auto* records = renderer.records() )
			{
				if ( const auto record = records->lookup( address, space, type ) )
				{
					return scalar_access{ scalar_access::form::record,
					    record->base, record->layout, record->offset, {} };
				}
			}
			if ( const auto indexed = structure::indexed( renderer.kernel(),
			         renderer.at_read(), renderer.at_variable(), address, type ) )
			{
				return scalar_access{ scalar_access::form::indexed, indexed->base,
				    0, 0, indexed->index };
			}
			return std::nullopt;
		}

		// The base is evaluated once; the observed member offset stands in for the byte
		// constant, and the base is never reinterpreted as a record pointer.
		void write_record_address( context& renderer, const scalar_access& access )
		{
			auto& output = renderer.output();
			renderer.operand( access.base );
			output += " + offsetof(";
			output += renderer.prefix();
			output += "record";
			output += decimal( access.layout );
			output += ", field_";
			output += decimal( access.offset );
			output += ')';
		}

		bool structured_load( context& renderer, const ir::load& operation, ir::width type,
		    std::string_view element )
		{
			if ( operation.access != ir::memory_access::weak || operation.hints.any()
			    || operation.hints.explicit_weak
			    || ( operation.space != ir::address_space::global
			        && operation.space != ir::address_space::generic ) )
			{
				return false;
			}
			const auto access = structured_access(
			    renderer, operation.space, operation.address, type );
			if ( !access )
			{
				return false;
			}
			const bool global = operation.space == ir::address_space::global;
			auto& output = renderer.output();
			renderer.require_helper( write_cstring_include, ir::width::b8 );
			if ( access->kind == scalar_access::form::record )
			{
				renderer.require_helper(
				    global ? write_load_global : write_load_generic,
				    ir::width::b1 );
				output += renderer.prefix();
				output += global ? "load_global<" : "load_generic<";
				output += element;
				output += ">(";
				write_record_address( renderer, *access );
				output += ')';
				return true;
			}
			renderer.require_helper(
			    global ? write_global_array : write_generic_array, ir::width::b1 );
			output += renderer.prefix();
			output += global ? "global_array<" : "generic_array<";
			output += element;
			output += ">{";
			renderer.argument( access->base );
			output += "}[";
			renderer.argument( access->index );
			output += ']';
			return true;
		}

		// Leave the value to the caller. Request helpers only after the float
		// rendering succeeds so rollback leaves no unused definitions.
		void begin_structured_store( context& renderer, const scalar_access& access,
		    ir::address_space space, std::string_view element )
		{
			const bool global = space == ir::address_space::global;
			auto& output = renderer.output();
			output += renderer.prefix();
			if ( access.kind == scalar_access::form::record )
			{
				output += global ? "store_global<" : "store_generic<";
				output += element;
				output += ">(";
				write_record_address( renderer, access );
			}
			else
			{
				output += global ? "global_array<" : "generic_array<";
				output += element;
				output += ">{";
				renderer.argument( access.base );
				output += "}.store(";
				renderer.argument( access.index );
			}
			output += ", ";
		}

		void require_structured_store(
		    context& renderer, const scalar_access& access, ir::address_space space )
		{
			const bool global = space == ir::address_space::global;
			renderer.require_helper( write_cstring_include, ir::width::b8 );
			if ( access.kind == scalar_access::form::record )
			{
				renderer.require_helper(
				    global ? write_store_global : write_store_generic,
				    ir::width::b1 );
				return;
			}
			renderer.require_helper(
			    global ? write_global_array : write_generic_array, ir::width::b1 );
		}

		template <typename Operation> bool uses_window( const auto& operation )
		{
			const auto* access = std::get_if<Operation>( &operation );
			return access && access->space != ir::address_space::generic;
		}

		// Estimate when a helper definition pays for itself. Count common window
		// uses once per kernel, not at every address or per vector lane.
		bool repeated_windows( const ir::kernel& kernel )
		{
			constexpr unsigned threshold = 5;
			unsigned count = 0;
			for ( const auto& expression : kernel.expressions )
			{
				const auto& op = expression.operation;
				if ( ( uses_window<ir::load>( op )
				         || uses_window<ir::generic_to_space>( op ) )
				    && ++count == threshold )
				{
					return true;
				}
			}
			for ( const auto& statement : kernel.statements )
			{
				const auto& op = statement.operation;
				if ( ( uses_window<ir::store>( op )
				         || uses_window<ir::vector_load>( op )
				         || uses_window<ir::vector_store>( op )
				         || uses_window<ir::atomic_update>( op )
				         || uses_window<ir::atomic_compare_exchange>( op )
				         || uses_window<ir::atomic_vector_update>( op ) )
				    && ++count == threshold )
				{
					return true;
				}
			}
			return false;
		}

		void read( context& renderer, ir::memory_access access, ir::memory_scope scope,
		    std::string_view type, ir::address_space space, ir::expression_id address )
		{
			auto& output = renderer.output();
			switch ( access )
			{
			case ir::memory_access::weak:
				output += '*';
				space_pointer( renderer, "const ", type, space, address );
				break;
			case ir::memory_access::volatile_access:
				output += '*';
				space_pointer( renderer, "const volatile ", type, space, address );
				break;
			case ir::memory_access::relaxed:
			case ir::memory_access::acquire:
				output += "__nv_atomic_load_n(";
				space_pointer( renderer, "", type, space, address );
				output += ", ";
				output += atomic_order( access );
				output += ", ";
				output += atomic_scope( scope );
				output += ')';
				break;
			default:
				output += cache_intrinsic( access );
				output += '(';
				space_pointer( renderer, "const ", type, space, address );
				output += ')';
				break;
			}
		}

		template <typename Value>
		void write( context& renderer, ir::memory_access access, ir::memory_scope scope,
		    std::string_view type, ir::address_space space, ir::expression_id address,
		    Value value )
		{
			auto& output = renderer.output();
			if ( access == ir::memory_access::weak
			    || access == ir::memory_access::volatile_access )
			{
				output += '*';
				space_pointer( renderer,
				    access == ir::memory_access::weak ? "" : "volatile ", type,
				    space, address );
				output += " = ";
				value();
				return;
			}
			output += ordered( access ) ? "__nv_atomic_store_n"
			                            : store_intrinsic( access );
			output += '(';
			space_pointer( renderer, "", type, space, address );
			output += ", ";
			value();
			if ( ordered( access ) )
			{
				output += ", ";
				output += atomic_order( access );
				output += ", ";
				output += atomic_scope( scope );
			}
			output += ')';
		}

		void begin_hinted( context& renderer, std::string_view base, bool non_coherent,
		    const ir::cache_hints& hints )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			auto& output = renderer.output();
			output += "cuda::ptx::";
			output += base;
			if ( non_coherent )
			{
				output += "_nc";
			}
			switch ( hints.level1 )
			{
			case ir::level1_eviction::normal:
				break;
			case ir::level1_eviction::evict_first:
				output += "_L1_evict_first";
				break;
			case ir::level1_eviction::evict_last:
				output += "_L1_evict_last";
				break;
			case ir::level1_eviction::no_allocate:
				output += "_L1_no_allocate";
				break;
			case ir::level1_eviction::evict_normal:
			case ir::level1_eviction::evict_unchanged:
				std::unreachable();
			}
			if ( hints.policy )
			{
				output += "_L2_cache_hint";
			}
			if ( hints.prefetch_size == 256 )
			{
				output += "_L2_256B";
			}
			output += "(cuda::ptx::space_global, ";
		}

		void end_hinted( context& renderer, const ir::cache_hints& hints )
		{
			if ( hints.policy )
			{
				renderer.output() += ", ";
				renderer.argument( *hints.policy );
			}
			renderer.output() += ')';
		}
	}

	void parameter_suffix( std::string& output, const ir::call_transfer& transfer )
	{
		if ( transfer.explicit_weak )
		{
			output += ".weak";
		}
		output += transfer.function_qualifier ? ".param::func" : ".param";
		output += cache_operator( transfer.access );
		if ( transfer.count > 1 )
		{
			output += ".v";
			output += decimal( transfer.count );
		}
		element_type( output, transfer.type, transfer.bits );
	}

	void write_cuda_ptx_include( ir::width, std::string_view, std::string& output )
	{
		output += "\n#include <cuda/ptx>\n";
	}

	bool context::compact_addresses() const
	{
		if ( !readable() )
		{
			return false;
		}
		if ( !compact_addresses_ )
		{
			compact_addresses_ = repeated_windows( kernel_ );
		}
		return *compact_addresses_;
	}

	void space_pointer( context& renderer, std::string_view qualifiers, std::string_view type,
	    ir::address_space space, ir::expression_id address )
	{
		auto& output = renderer.output();
		if ( space == ir::address_space::generic )
		{
			output += "reinterpret_cast<";
			output += qualifiers;
			output += type;
			output += "*>(";
			renderer.argument( address );
			output += ')';
			return;
		}
		const auto window = window_of( space );
		if ( renderer.compact_addresses() )
		{
			renderer.require_helper( window.pointer, ir::width::b64 );
			output += renderer.prefix();
			output += window.name;
			output += '<';
			output += qualifiers;
			output += type;
			output += ">(";
			renderer.argument( address );
			output += ')';
			return;
		}
		output += "static_cast<";
		output += qualifiers;
		output += type;
		output += "*>(__cvta_";
		output += window.name;
		output += "_to_generic(";
		renderer.argument( address );
		output += "))";
	}

	bool native_load( const ir::load& operation, ir::width type ) noexcept
	{
		return native_scalar_access(
		    operation.space, operation.access, operation.element, operation.hints, type );
	}

	void float_load( context& renderer, const ir::load& operation, ir::width type )
	{
		if ( structured_load( renderer, operation, type, floating_type( type ) ) )
		{
			return;
		}
		const bool global = operation.space == ir::address_space::global;
		renderer.require_helper( write_cstring_include, ir::width::b8 );
		renderer.require_helper(
		    global ? write_load_global : write_load_generic, ir::width::b1 );
		auto& output = renderer.output();
		output += renderer.prefix();
		output += global ? "load_global<" : "load_generic<";
		output += floating_type( type );
		output += ">(";
		renderer.argument( operation.address );
		output += ')';
	}

	void emit( context& renderer, const ir::load& operation, ir::width type )
	{
		if ( operation.hints.any() )
		{
			begin_hinted( renderer, "ld",
			    operation.access == ir::memory_access::non_coherent, operation.hints );
			space_pointer( renderer, "const ", type_name( type ), operation.space,
			    operation.address );
			end_hinted( renderer, operation.hints );
			return;
		}
		if ( structured_load( renderer, operation, type, type_name( type ) ) )
		{
			return;
		}
		read( renderer, operation.access, operation.scope, type_name( type ),
		    operation.space, operation.address );
	}

	void emit( context& renderer, const ir::generic_to_space& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto window = window_of( operation.space );
		if ( renderer.compact_addresses() )
		{
			renderer.require_helper( window.to_space, ir::width::b64 );
			output += renderer.prefix();
			output += "to_";
			output += window.name;
			output += '(';
			renderer.argument( operation.address );
			output += ')';
			return;
		}
		output += "static_cast<std::uint64_t>(__cvta_generic_to_";
		output += window.name;
		output += "(reinterpret_cast<const void*>(";
		renderer.argument( operation.address );
		output += ")))";
	}

	void emit( context& renderer, const ir::space_to_generic& operation, ir::width )
	{
		auto& output = renderer.output();
		output += "reinterpret_cast<std::uint64_t>(__cvta_";
		output += window_of( operation.space ).name;
		output += "_to_generic(";
		renderer.argument( operation.address );
		output += "))";
	}

	void emit( context& renderer, const ir::space_test& operation, ir::width )
	{
		auto& output = renderer.output();
		switch ( operation.space )
		{
		case ir::address_space::global:
			output += "(__isGlobal(";
			break;
		case ir::address_space::shared:
			output += "(__isShared(";
			break;
		case ir::address_space::local:
			output += "(__isLocal(";
			break;
		case ir::address_space::constant:
			output += "(__isConstant(";
			break;
		case ir::address_space::param:
			output += "(__isGridConstant(";
			break;
		case ir::address_space::generic:
			std::unreachable();
		}
		output += "reinterpret_cast<const void*>(";
		renderer.argument( operation.address );
		output += ")) != 0u)";
	}

	void emit( context& renderer, const ir::store& operation )
	{
		const auto type = renderer.at( operation.value ).type;
		if ( operation.hints.any() )
		{
			begin_hinted( renderer, "st", false, operation.hints );
			space_pointer(
			    renderer, "", type_name( type ), operation.space, operation.address );
			renderer.output() += ", ";
			renderer.cast( operation.value, type );
			end_hinted( renderer, operation.hints );
			return;
		}
		// A failed float rendering must also rewind the address: the fallback
		// emits the entire store.
		if ( renderer.readable()
		    && native_scalar_access( operation.space, operation.access, operation.element,
		        operation.hints, type ) )
		{
			auto& output = renderer.output();
			const auto checkpoint = output.size();
			const bool global = operation.space == ir::address_space::global;
			const auto access = structured_access(
			    renderer, operation.space, operation.address, type );
			if ( access )
			{
				begin_structured_store(
				    renderer, *access, operation.space, floating_type( type ) );
			}
			else
			{
				output += renderer.prefix();
				output += global ? "store_global<" : "store_generic<";
				output += floating_type( type );
				output += ">(";
				renderer.argument( operation.address );
				output += ", ";
			}
			if ( renderer.try_float( operation.value ) )
			{
				output += ')';
				if ( access )
				{
					require_structured_store(
					    renderer, *access, operation.space );
				}
				else
				{
					renderer.require_helper(
					    write_cstring_include, ir::width::b8 );
					renderer.require_helper(
					    global ? write_store_global : write_store_generic,
					    ir::width::b1 );
				}
				return;
			}
			output.resize( checkpoint );
		}
		if ( renderer.readable() && operation.access == ir::memory_access::weak
		    && !operation.hints.explicit_weak
		    && ( operation.space == ir::address_space::global
		        || operation.space == ir::address_space::generic ) )
		{
			if ( const auto access = structured_access(
			         renderer, operation.space, operation.address, type ) )
			{
				begin_structured_store(
				    renderer, *access, operation.space, type_name( type ) );
				renderer.argument( operation.value );
				renderer.output() += ')';
				require_structured_store( renderer, *access, operation.space );
				return;
			}
		}
		const bool plain = operation.access == ir::memory_access::weak;
		write( renderer, operation.access, operation.scope, type_name( type ),
		    operation.space, operation.address,
		    [ & ]
		    {
			    if ( plain )
			    {
				    renderer.argument( operation.value );
			    }
			    else
			    {
				    renderer.cast( operation.value, type );
			    }
		    } );
	}

	namespace
	{
		enum class vector_path : std::uint8_t
		{
			native,
			cuda_ptx,
			assembly,
		};

		// CUDA spells .b128 accesses of the .global window as cuda::ptx ld/st (weak or
		// non-coherent, with their hints) and weak 256-bit .global vectors of 64-bit
		// elements as ulonglong4_32a accesses; no CUDA API emits the other .b128 and
		// 256-bit accesses, or non-coherent loads with a cache operator.
		vector_path path_of( ir::address_space space, ir::memory_access access,
		    std::size_t count, ir::width element, const ir::cache_hints& hints,
		    std::uint8_t sinks )
		{
			const bool global = space == ir::address_space::global;
			if ( sinks != 0 || hints.used_bytes_mask
			    || space == ir::address_space::param || hints.unified
			    || ( hints.explicit_weak
			        && ( access != ir::memory_access::weak || hints.any() ) )
			    || hints.level1 == ir::level1_eviction::evict_normal
			    || hints.level1 == ir::level1_eviction::evict_unchanged
			    || ( hints.prefetch_size && hints.prefetch_size != 256 )
			    || ( !global && access != ir::memory_access::weak ) || ordered( access )
			    || access == ir::memory_access::volatile_access )
			{
				return vector_path::assembly;
			}
			if ( element == ir::width::b128 )
			{
				return global
				        && ( access == ir::memory_access::weak
				            || access == ir::memory_access::non_coherent )
				    ? vector_path::cuda_ptx
				    : vector_path::assembly;
			}
			if ( hints.any() )
			{
				return vector_path::assembly;
			}
			if ( count * ir::bit_count( element ) == 256 )
			{
				return global && access == ir::memory_access::weak
				        && element == ir::width::b64
				    ? vector_path::native
				    : vector_path::assembly;
			}
			return count == 1 || non_coherent_cache( access ) ? vector_path::assembly
			                                                  : vector_path::native;
		}

		void assembly_load(
		    context& renderer, const ir::vector_load& operation, std::size_t live )
		{
			auto& output = renderer.output();
			const bool wide = operation.element == ir::width::b128;
			const auto operand = operation.element == ir::width::b8 ? ir::width::b16
			                                                        : operation.element;
			const auto instruction = opcode( "ld", operation.access, operation.scope,
			    operation.space, operation.count, operation.type, operation.element,
			    operation.hints );
			output += "{ ";
			output += operand_vector( operand, live );
			output += ' ';
			output += renderer.prefix();
			output += "vector";
			if ( live > 4 )
			{
				if ( live == 8 )
				{
					output += ", ";
				}
				else
				{
					output += "; ";
					output += operand_vector( operand, live - 4 );
					output += ' ';
				}
				output += renderer.prefix();
				output += "vector_high";
			}
			output += "; asm volatile(\"";
			if ( wide )
			{
				output += "{ .reg .b128 b128_value; ";
			}
			if ( operation.hints.used_bytes_mask )
			{
				std::array<char, 8> digits{};
				const auto result
				    = std::to_chars( digits.data(), digits.data() + digits.size(),
				        *operation.hints.used_bytes_mask, 16 );
				output += ".pragma \\\"used_bytes_mask 0x";
				output.append( digits.data(), result.ptr );
				output += "\\\"; ";
			}
			output += instruction;
			output += ' ';
			if ( wide )
			{
				output += "b128_value";
			}
			else
			{
				operand_list( output, 0, operation.count, operation.sinks );
			}
			const std::size_t operands = wide ? 2 : live;
			output += ", [%";
			output += std::to_string( operands );
			output += ']';
			if ( operation.hints.unified )
			{
				output += ".unified";
			}
			if ( operation.hints.policy )
			{
				output += ", %" + std::to_string( operands + 1 );
			}
			output += wide ? "; mov.b128 {%0, %1}, b128_value; }" : ";";
			output += "\" : ";
			for ( std::size_t index = 0; index < operands; ++index )
			{
				output += index == 0 ? "\"=" : ", \"=";
				output += constraint( operand );
				output += "\"(";
				member( renderer, "vector", index );
				output += ')';
			}
			output += " : \"l\"(";
			renderer.expression( operation.address );
			if ( operation.hints.policy )
			{
				output += "), \"l\"(";
				renderer.expression( *operation.hints.policy );
			}
			output += ") : \"memory\")";
		}

		void assembly_store( context& renderer, const ir::vector_store& operation )
		{
			auto& output = renderer.output();
			const auto element = renderer.at( operation.values[ 0 ] ).type;
			const bool wide = element == ir::width::b128;
			const auto instruction
			    = opcode( "st", operation.access, operation.scope, operation.space,
			        operation.count, operation.type, element, operation.hints );
			output += "{ ";
			if ( wide )
			{
				output += "const ulonglong2 ";
				output += renderer.prefix();
				output += "value = ";
				renderer.argument( operation.values[ 0 ] );
				output += "; asm volatile(\"{ .reg .b128 b128_value; mov.b128 "
				          "b128_value, "
				          "{%1, %2}; ";
				output += instruction;
				output += operation.hints.policy
				    ? " [%0], b128_value, %3; }\" :: \"l\"("
				    : " [%0], b128_value; }\" :: \"l\"(";
				renderer.expression( operation.address );
				output += "), \"l\"(";
				member( renderer, "value", 0 );
				output += "), \"l\"(";
				member( renderer, "value", 1 );
				output += ")";
			}
			else
			{
				output += "asm volatile(\"";
				output += instruction;
				output += " [%0], ";
				operand_list( output, 1, operation.count, operation.sinks );
				const auto live = static_cast<std::size_t>(
				    operation.count - std::popcount( operation.sinks ) );
				if ( operation.hints.policy )
				{
					output += ", %" + std::to_string( live + 1 );
				}
				output += ";\" :: \"l\"(";
				renderer.expression( operation.address );
				output += ')';
				const auto operand
				    = element == ir::width::b8 ? ir::width::b16 : element;
				for ( std::size_t index = 0; index < live; ++index )
				{
					output += ", \"";
					output += constraint( operand );
					output += "\"(";
					renderer.cast( operation.values[ index ], operand );
					output += ')';
				}
			}
			if ( operation.hints.policy )
			{
				output += ", \"l\"(";
				renderer.expression( *operation.hints.policy );
				output += ')';
			}
			output += " : \"memory\"); }";
		}
	}

	void emit( context& renderer, const ir::vector_element& operation, ir::width type )
	{
		if ( type == ir::width::b128 )
		{
			renderer.output() += renderer.prefix();
			renderer.output() += "vector";
			return;
		}
		member( renderer, "vector", operation.index );
	}

	void emit( context& renderer, const ir::vector_load& operation )
	{
		auto& output = renderer.output();
		const auto path = path_of( operation.space, operation.access, operation.count,
		    operation.element, operation.hints, operation.sinks );
		const auto live = static_cast<std::size_t>(
		    operation.count - std::popcount( operation.sinks ) );
		if ( path == vector_path::assembly )
		{
			assembly_load( renderer, operation, live );
		}
		else
		{
			const auto type = vector_type( operation.element, operation.count );
			output += "{ const ";
			output += type;
			output += ' ';
			output += renderer.prefix();
			output += "vector = ";
			if ( path == vector_path::cuda_ptx )
			{
				begin_hinted( renderer, "ld",
				    operation.access == ir::memory_access::non_coherent,
				    operation.hints );
				space_pointer(
				    renderer, "const ", type, operation.space, operation.address );
				end_hinted( renderer, operation.hints );
			}
			else
			{
				read( renderer, operation.access, {}, type, operation.space,
				    operation.address );
			}
		}
		for ( std::size_t index = 0; index < live; ++index )
		{
			output += "; ";
			renderer.name( 'r', operation.destinations[ index ].index );
			output += " = ";
			renderer.argument( operation.values[ index ] );
		}
		output += "; }";
	}

	void emit( context& renderer, const ir::vector_store& operation )
	{
		const auto element = renderer.at( operation.values[ 0 ] ).type;
		const auto path = path_of( operation.space, operation.access, operation.count,
		    element, operation.hints, operation.sinks );
		if ( path == vector_path::assembly )
		{
			assembly_store( renderer, operation );
			return;
		}
		const auto type = vector_type( element, operation.count );
		if ( path == vector_path::cuda_ptx )
		{
			begin_hinted( renderer, "st", false, operation.hints );
			space_pointer( renderer, "", type, operation.space, operation.address );
			renderer.output() += ", ";
			renderer.argument( operation.values[ 0 ] );
			end_hinted( renderer, operation.hints );
			return;
		}
		write( renderer, operation.access, {}, type, operation.space, operation.address,
		    [ & ]
		    {
			    auto& output = renderer.output();
			    const bool aggregate
			        = element == ir::width::b64 && operation.count == 4;
			    if ( !aggregate )
			    {
				    output += "make_";
			    }
			    output += type;
			    output += aggregate ? '{' : '(';
			    for ( std::size_t index = 0; index < operation.count; ++index )
			    {
				    if ( index != 0 )
				    {
					    output += ", ";
				    }
				    renderer.argument( operation.values[ index ] );
			    }
			    output += aggregate ? '}' : ')';
		    } );
	}
}
