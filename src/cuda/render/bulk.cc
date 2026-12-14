// Recreated from the PTX ISA 9.5 documentation; tensor overrides are not executed
// on hardware (require sm_107f).
#include "mbarrier.hh"
#include "memory.hh"
#include "nodes.hh"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace kerneldec::cuda::render
{
	namespace
	{
		void write_coordinate_helpers(
		    ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <int count>\nusing ";
			output += prefix;
			output += "tensor_coordinates = std::int32_t[count];\n\nstatic __device__ "
			          "inline "
			          "std::int32_t ";
			output += prefix;
			output += "tensor_coordinate(std::uint32_t x)\n{\n    return "
			          "static_cast<std::int32_t>(static_cast<std::int64_t>(x ^ "
			          "2147483648u) - "
			          "2147483648);\n}\n";
		}

		std::string_view source_space( ir::bulk_route route )
		{
			switch ( route )
			{
			case ir::bulk_route::cluster_from_global:
				return "cuda::ptx::space_cluster, cuda::ptx::space_global, ";
			case ir::bulk_route::cta_from_global:
				return "cuda::ptx::space_shared, cuda::ptx::space_global, ";
			case ir::bulk_route::global_from_cta:
				return "cuda::ptx::space_global, cuda::ptx::space_shared, ";
			case ir::bulk_route::cluster_from_cta:
				return "cuda::ptx::space_cluster, cuda::ptx::space_shared, ";
			}
			return {};
		}

		std::string_view route_spelling( ir::bulk_route route )
		{
			switch ( route )
			{
			case ir::bulk_route::cluster_from_global:
				return ".shared::cluster.global";
			case ir::bulk_route::cta_from_global:
				return ".shared::cta.global";
			case ir::bulk_route::global_from_cta:
				return ".global.shared::cta";
			case ir::bulk_route::cluster_from_cta:
				return ".shared::cluster.shared::cta";
			}
			return {};
		}

		std::string_view completion( ir::bulk_route route )
		{
			return route == ir::bulk_route::global_from_cta
			    ? ".bulk_group"
			    : ".mbarrier::complete_tx::bytes";
		}

		std::string_view operation_name( ir::bulk_reduction operation )
		{
			switch ( operation )
			{
			case ir::bulk_reduction::add:
				return "cuda::ptx::op_add, ";
			case ir::bulk_reduction::minimum:
				return "cuda::ptx::op_min, ";
			case ir::bulk_reduction::maximum:
				return "cuda::ptx::op_max, ";
			case ir::bulk_reduction::increment:
				return "cuda::ptx::op_inc, ";
			case ir::bulk_reduction::decrement:
				return "cuda::ptx::op_dec, ";
			case ir::bulk_reduction::bitwise_and:
				return "cuda::ptx::op_and_op, ";
			case ir::bulk_reduction::bitwise_or:
				return "cuda::ptx::op_or_op, ";
			case ir::bulk_reduction::bitwise_xor:
				return "cuda::ptx::op_xor_op, ";
			}
			return {};
		}

		constexpr std::array<std::string_view, 8> reduction_spellings{
		    ".add", ".min", ".max", ".inc", ".dec", ".and", ".or", ".xor" };
		constexpr std::array<std::string_view, 10> element_spellings{ ".b32", ".u32",
		    ".s32", ".b64", ".u64", ".s64", ".f16", ".bf16", ".f32", ".f64" };
		constexpr std::array<std::string_view, 7> report_spellings{ "",
		    ".mbarrier::report::disabled",
		    ".mbarrier::report::validity::per_16bytes::80000000",
		    ".mbarrier::report::validity::per_16bytes::8000",
		    ".mbarrier::report::validity::per_16bytes::80",
		    ".mbarrier::report::validity::per_16bytes::8",
		    ".mbarrier::report::validity::per_element::ff" };
		constexpr std::array<std::string_view, 4> multicast_spellings{ "",
		    ".multicast::cluster", ".multicast::cluster::16b", ".multicast::cluster::32b" };
		constexpr std::array<std::string_view, 9> mode_spellings{ "", ".tile",
		    ".tile::gather4", ".tile::scatter4", ".im2col", ".im2col::w", ".im2col::w::128",
		    ".im2col_no_offs", ".im2col_no_offs::w" };

		template <typename Table, typename Enum>
		std::string_view spelling( const Table& table, Enum value )
		{
			return table[ static_cast<std::size_t>( value ) ];
		}

		std::string_view scope_spelling( ir::atomic_scope scope )
		{
			switch ( scope )
			{
			case ir::atomic_scope::block:
				return ".cta";
			case ir::atomic_scope::cluster:
				return ".cluster";
			case ir::atomic_scope::system:
				return ".sys";
			default:
				return ".gpu";
			}
		}

		std::string_view scope_argument( ir::atomic_scope scope )
		{
			switch ( scope )
			{
			case ir::atomic_scope::block:
				return "cuda::ptx::scope_cta";
			case ir::atomic_scope::cluster:
				return "cuda::ptx::scope_cluster";
			case ir::atomic_scope::system:
				return "cuda::ptx::scope_sys";
			default:
				return "cuda::ptx::scope_gpu";
			}
		}

		// The pointee type whose libcu++ overload spells the element type: unsigned for
		// .b32/.b64, which only the bitwise operations take.
		std::string_view element_name( ir::bulk_element element )
		{
			switch ( element )
			{
			case ir::bulk_element::b32:
			case ir::bulk_element::u32:
				return "std::uint32_t";
			case ir::bulk_element::s32:
				return "std::int32_t";
			case ir::bulk_element::b64:
			case ir::bulk_element::u64:
				return "std::uint64_t";
			case ir::bulk_element::s64:
				return "std::int64_t";
			case ir::bulk_element::f16:
				return "__half";
			case ir::bulk_element::bf16:
				return "__nv_bfloat16";
			case ir::bulk_element::f32:
				return "float";
			case ir::bulk_element::f64:
				return "double";
			}
			return {};
		}

		void begin( context& renderer, std::string_view function )
		{
			renderer.require_helper( write_cuda_ptx_include, ir::width::b1 );
			renderer.output() += function;
		}

		void pointer( context& renderer, std::string_view qualifiers, std::string_view type,
		    ir::address_space space, ir::expression_id address )
		{
			space_pointer( renderer, qualifiers, type, space, address );
			renderer.output() += ", ";
		}

		void cast_argument(
		    context& renderer, std::string_view type, ir::expression_id value )
		{
			auto& output = renderer.output();
			output += "static_cast<";
			output += type;
			output += ">(";
			renderer.argument( value );
			output += ')';
		}

		void write_attribute_helper(
		    ir::width, std::string_view prefix, std::string& output )
		{
			output += "\ntemplate <typename T, int count>\nusing ";
			output += prefix;
			output += "tensor_attribute = T[count];\n";
		}

		void write_attribute( context& renderer, std::string_view type,
		    std::span<const ir::expression_id> values )
		{
			auto& output = renderer.output();
			output += renderer.prefix();
			output += "tensor_attribute<";
			output += type;
			output += ", ";
			output += decimal( values.size() );
			output += ">{";
			for ( std::size_t index = 0; index < values.size(); ++index )
			{
				output += index == 0 ? "" : ", ";
				cast_argument( renderer, type, values[ index ] );
			}
			output += "}, ";
		}

		void write_tensor( context& renderer, const ir::tensor_coordinates& tensor )
		{
			renderer.require_helper( write_coordinate_helpers, ir::width::b32 );
			auto& output = renderer.output();
			output += "reinterpret_cast<const void*>(";
			renderer.argument( tensor.map );
			output += "), ";
			if ( tensor.global_address )
			{
				output += "reinterpret_cast<const void*>(";
				renderer.argument( *tensor.global_address );
				output += "), ";
			}
			if ( tensor.attributes )
			{
				renderer.require_helper( write_attribute_helper, ir::width::b16 );
				const auto& attributes = *tensor.attributes;
				write_attribute( renderer, "std::uint16_t",
				    std::span( attributes.sizes.data(), tensor.dimensions ) );
				if ( tensor.dimensions > 1 )
				{
					write_attribute( renderer, "std::uint32_t",
					    std::span( attributes.lower_strides.data(),
					        tensor.dimensions - 1u ) );
					cast_argument(
					    renderer, "std::uint16_t", attributes.upper_strides );
					output += ", ";
				}
			}
			output += renderer.prefix();
			output += "tensor_coordinates<";
			output += decimal( tensor.count );
			output += ">{";
			for ( std::size_t index = 0; index < tensor.count; ++index )
			{
				output += index == 0 ? "" : ", ";
				output += renderer.prefix();
				output += "tensor_coordinate(";
				renderer.argument( tensor.values[ index ] );
				output += ')';
			}
			output += '}';
		}

		class asm_instruction
		{
		public:
			explicit asm_instruction( context& renderer )
			    : renderer_( renderer )
			{
			}

			std::string text;

			std::string bind( ir::expression_id value )
			{
				inputs_.push_back( value );
				return "%" + std::to_string( inputs_.size() - 1 );
			}

			void address( ir::expression_id value )
			{
				text += '[';
				text += bind( value );
				text += ']';
			}

			void tensor_suffix( const ir::tensor_coordinates& value )
			{
				if ( value.global_address )
				{
					text += ".override::global_address";
				}
				if ( value.attributes )
				{
					text += value.dimensions == 1
					    ? ".override::global_dim"
					    : ".override::global_dim_stride";
				}
				text += ' ';
			}

			void tensor( const ir::tensor_coordinates& value )
			{
				text += '[';
				text += bind( value.map );
				if ( value.global_address )
				{
					next( *value.global_address );
				}
				if ( value.attributes )
				{
					const auto& attributes = *value.attributes;
					text += ", ";
					list( std::span(
					    attributes.sizes.data(), value.dimensions ) );
					if ( value.dimensions > 1 )
					{
						text += ", ";
						list( std::span( attributes.lower_strides.data(),
						    value.dimensions - 1u ) );
						next( attributes.upper_strides );
					}
				}
				text += ", ";
				list( std::span( value.values.data(), value.count ) );
				text += ']';
			}

			void list( std::span<const ir::expression_id> values )
			{
				text += '{';
				for ( std::size_t index = 0; index < values.size(); ++index )
				{
					text += index == 0 ? "" : ", ";
					text += bind( values[ index ] );
				}
				text += '}';
			}

			void next( ir::expression_id value )
			{
				text += ", ";
				text += bind( value );
			}

			void write()
			{
				auto& output = renderer_.output();
				output += "asm volatile(\"";
				output += text;
				output += ";\" :";
				for ( std::size_t index = 0; index < inputs_.size(); ++index )
				{
					output += index == 0 ? " : " : ", ";
					const auto type = renderer_.at( inputs_[ index ] ).type;
					const auto width
					    = type == ir::width::b8 || type == ir::width::b1
					    ? ir::width::b16
					    : type;
					output += width == ir::width::b64 ? "\"l\"("
					    : width == ir::width::b32     ? "\"r\"("
					                                  : "\"h\"(";
					renderer_.cast( inputs_[ index ], width );
					output += ')';
				}
				output += inputs_.empty() ? ":: \"memory\")" : " : \"memory\")";
			}

		private:
			context& renderer_;
			std::vector<ir::expression_id> inputs_;
		};

		bool plain_copy( const ir::bulk_copy& operation )
		{
			return operation.semantics == ir::bulk_semantics::unspecified
			    && operation.report == ir::bulk_report::none && !operation.policy
			    && ( operation.multicast == ir::bulk_multicast::none
			        || operation.multicast == ir::bulk_multicast::cluster );
		}

		void copy_asm( context& renderer, const ir::bulk_copy& operation )
		{
			asm_instruction instruction( renderer );
			auto& text = instruction.text;
			text = "cp.async.bulk";
			if ( operation.semantics == ir::bulk_semantics::weak )
			{
				text += ".weak";
			}
			else if ( operation.semantics == ir::bulk_semantics::relaxed )
			{
				text += ".relaxed";
				text += scope_spelling( operation.scope );
			}
			text += route_spelling( operation.route );
			text += completion( operation.route );
			text += spelling( report_spellings, operation.report );
			text += spelling( multicast_spellings, operation.multicast );
			text += operation.policy ? ".L2::cache_hint" : "";
			text += operation.ignore_left ? ".ignore_oob" : "";
			text += operation.byte_mask ? ".cp_mask" : "";
			text += operation.semantics == ir::bulk_semantics::relaxed ? ".b128" : "";
			text += ' ';
			instruction.address( operation.destination );
			text += ", ";
			instruction.address( operation.source );
			instruction.next( operation.size );
			if ( operation.ignore_left )
			{
				instruction.next( *operation.ignore_left );
				instruction.next( *operation.ignore_right );
			}
			if ( operation.barrier )
			{
				text += ", ";
				instruction.address( *operation.barrier );
			}
			for ( const auto& extra :
			    { operation.cta_mask, operation.policy, operation.byte_mask } )
			{
				if ( extra )
				{
					instruction.next( *extra );
				}
			}
			instruction.write();
		}

		bool plain_tensor_copy( const ir::tensor_copy& operation )
		{
			// CCCL's override loads add or reorder the CTA group and report qualifiers.
			if ( operation.tensor.global_address )
			{
				return operation.route == ir::bulk_route::global_from_cta
				    && !operation.policy
				    && ( operation.mode == ir::tensor_mode::tile
				        || operation.mode == ir::tensor_mode::scatter4 );
			}
			if ( operation.report != ir::bulk_report::none || operation.cta_group != 0
			    || operation.policy )
			{
				return false;
			}
			switch ( operation.mode )
			{
			case ir::tensor_mode::implicit_tile:
			case ir::tensor_mode::tile:
				return operation.multicast == ir::bulk_multicast::none
				    || operation.multicast == ir::bulk_multicast::cluster;
			case ir::tensor_mode::gather4:
				return operation.route == ir::bulk_route::cta_from_global;
			case ir::tensor_mode::scatter4:
				return true;
			default:
				return false;
			}
		}

		void tensor_copy_asm( context& renderer, const ir::tensor_copy& operation )
		{
			asm_instruction instruction( renderer );
			auto& text = instruction.text;
			text = "cp.async.bulk.tensor."
			    + std::to_string( operation.tensor.dimensions ) + "d";
			text += route_spelling( operation.route );
			text += spelling( mode_spellings, operation.mode );
			text += completion( operation.route );
			text += spelling( report_spellings, operation.report );
			text += spelling( multicast_spellings, operation.multicast );
			text += operation.cta_group == 0 ? ""
			    : operation.cta_group == 1   ? ".cta_group::1"
			                                 : ".cta_group::2";
			text += operation.policy ? ".L2::cache_hint" : "";
			instruction.tensor_suffix( operation.tensor );
			if ( operation.route == ir::bulk_route::global_from_cta )
			{
				instruction.tensor( operation.tensor );
				text += ", ";
				instruction.address( operation.shared );
			}
			else
			{
				instruction.address( operation.shared );
				text += ", ";
				instruction.tensor( operation.tensor );
				text += ", ";
				instruction.address( *operation.barrier );
				if ( operation.offsets.count != 0 )
				{
					text += ", ";
					instruction.list(
					    std::span( operation.offsets.values.data(),
					        operation.offsets.count ) );
				}
				if ( operation.cta_mask )
				{
					instruction.next( *operation.cta_mask );
				}
			}
			if ( operation.policy )
			{
				instruction.next( *operation.policy );
			}
			instruction.write();
		}

		constexpr std::array<std::string_view, 12> field_spellings{ "rank", "box_dim",
		    "global_dim", "global_stride", "element_stride", "elemtype",
		    "interleave_layout", "swizzle_mode", "swizzle_atomicity", "fill_mode",
		    "global_address", "" };
		constexpr std::array<std::string_view, 4> allocation_spellings{
		    "", ".alloc_small", ".alloc_large", ".alloc_same" };

		bool ordered_field( ir::tensormap_field field )
		{
			return field == ir::tensormap_field::box_dim
			    || field == ir::tensormap_field::global_dim
			    || field == ir::tensormap_field::global_stride
			    || field == ir::tensormap_field::element_stride;
		}

		bool immediate_field( ir::tensormap_field field )
		{
			return field == ir::tensormap_field::elemtype
			    || field == ir::tensormap_field::interleave_layout
			    || field == ir::tensormap_field::swizzle_mode
			    || field == ir::tensormap_field::swizzle_atomicity
			    || field == ir::tensormap_field::fill_mode;
		}

		bool wide_field( ir::tensormap_field field )
		{
			return field == ir::tensormap_field::global_address
			    || field == ir::tensormap_field::global_stride;
		}

		std::string_view tensormap_space( ir::address_space space )
		{
			switch ( space )
			{
			case ir::address_space::constant:
				return ".const";
			case ir::address_space::param:
				return ".param";
			case ir::address_space::global:
				return ".global";
			case ir::address_space::shared:
				return ".shared::cta";
			default:
				return "";
			}
		}

		std::string_view query_suffix( ir::address_space space )
		{
			switch ( space )
			{
			case ir::address_space::global:
				return "_global";
			case ir::address_space::shared:
				return "_shared";
			case ir::address_space::constant:
				return "_const";
			case ir::address_space::param:
				return "_param";
			default:
				return "";
			}
		}

		template <ir::address_space space>
		void write_query_helper( ir::width, std::string_view prefix, std::string& output )
		{
			output += "\nstatic __device__ inline bool ";
			output += prefix;
			output += "tensormap_query";
			output += query_suffix( space );
			output += "(std::uint64_t address)\n{\n    std::uint32_t large;\n    asm "
			          "volatile(\"{\\n\\t.reg .pred "
			          "p;\\n\\ttensormap.query.alloc_class_large";
			output += tensormap_space( space );
			output += ".b1024 p, [%1];\\n\\tselp.u32 %0, 1, 0, p;\\n\\t}\" : "
			          "\"=r\"(large) : "
			          "\"l\"(address) : \"memory\");\n    return large != 0u;\n}\n";
		}
	}

	void emit( context& renderer, const ir::bulk_copy& operation )
	{
		if ( !plain_copy( operation ) )
		{
			copy_asm( renderer, operation );
			return;
		}
		const bool ignore = operation.ignore_left.has_value();
		begin( renderer,
		    operation.byte_mask ? "cuda::ptx::cp_async_bulk_cp_mask("
		        : ignore        ? "cuda::ptx::cp_async_bulk_ignore_oob("
		                        : "cuda::ptx::cp_async_bulk(" );
		auto& output = renderer.output();
		output += source_space( operation.route );
		const bool to_global = operation.route == ir::bulk_route::global_from_cta;
		const bool from_global = operation.route == ir::bulk_route::cluster_from_global
		    || operation.route == ir::bulk_route::cta_from_global;
		pointer( renderer, "", "void",
		    to_global ? ir::address_space::global : ir::address_space::shared,
		    operation.destination );
		pointer( renderer, "const ", "void",
		    from_global ? ir::address_space::global : ir::address_space::shared,
		    operation.source );
		renderer.argument( operation.size );
		if ( ignore )
		{
			output += ", ";
			renderer.argument( *operation.ignore_left );
			output += ", ";
			renderer.argument( *operation.ignore_right );
		}
		if ( operation.barrier )
		{
			output += ", ";
			barrier_pointer( renderer, ir::address_space::shared, *operation.barrier );
		}
		if ( operation.cta_mask )
		{
			output += ", ";
			cast_argument( renderer, "std::uint16_t", *operation.cta_mask );
		}
		if ( operation.byte_mask )
		{
			output += ", ";
			renderer.argument( *operation.byte_mask );
		}
		output += ')';
	}

	// cuda::ptx spells the reductions without a scope or cache policy.
	void emit( context& renderer, const ir::bulk_reduce& operation )
	{
		if ( operation.scope || operation.policy )
		{
			asm_instruction instruction( renderer );
			auto& text = instruction.text;
			text = "cp.reduce.async.bulk";
			if ( operation.scope )
			{
				text += ".relaxed";
				text += scope_spelling( *operation.scope );
			}
			text += route_spelling( operation.route );
			text += completion( operation.route );
			text += operation.policy ? ".L2::cache_hint" : "";
			text += spelling( reduction_spellings, operation.operation );
			text += operation.no_flush ? ".noftz" : "";
			text += spelling( element_spellings, operation.element );
			text += ' ';
			instruction.address( operation.destination );
			text += ", ";
			instruction.address( operation.source );
			instruction.next( operation.size );
			if ( operation.barrier )
			{
				text += ", ";
				instruction.address( *operation.barrier );
			}
			if ( operation.policy )
			{
				instruction.next( *operation.policy );
			}
			instruction.write();
			return;
		}
		begin( renderer, "cuda::ptx::cp_reduce_async_bulk(" );
		auto& output = renderer.output();
		output += source_space( operation.route );
		output += operation_name( operation.operation );
		const auto element = element_name( operation.element );
		pointer( renderer, "", element,
		    operation.route == ir::bulk_route::global_from_cta ? ir::address_space::global
		                                                       : ir::address_space::shared,
		    operation.destination );
		pointer( renderer, "const ", element, ir::address_space::shared, operation.source );
		renderer.argument( operation.size );
		if ( operation.barrier )
		{
			output += ", ";
			barrier_pointer( renderer, ir::address_space::shared, *operation.barrier );
		}
		output += ')';
	}

	void emit( context& renderer, const ir::bulk_prefetch& operation )
	{
		auto& output = renderer.output();
		if ( operation.policy || operation.evict_last )
		{
			begin( renderer,
			    operation.evict_last
			        ? "cuda::ptx::cp_async_bulk_prefetch_L2_evict_last("
			        : "cuda::ptx::cp_async_bulk_prefetch(" );
			pointer( renderer, "const ", "void", ir::address_space::global,
			    operation.source );
			renderer.argument( operation.size );
			if ( operation.policy )
			{
				output += ", ";
				renderer.argument( *operation.policy );
			}
			output += ')';
			return;
		}
		output += "asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" : : \"l\"(";
		renderer.expression( operation.source );
		output += "), \"r\"(";
		renderer.expression( operation.size );
		output += ") : \"memory\")";
	}

	void emit( context& renderer, const ir::bulk_commit& )
	{
		begin( renderer, "cuda::ptx::cp_async_bulk_commit_group()" );
	}

	void emit( context& renderer, const ir::bulk_wait& operation )
	{
		begin( renderer,
		    operation.read ? "cuda::ptx::cp_async_bulk_wait_group_read("
		        : operation.async_proxy_only
		        ? "cuda::ptx::"
		          "cp_async_bulk_wait_group_sync_restrict_proxy_async("
		        : "cuda::ptx::cp_async_bulk_wait_group(" );
		auto& output = renderer.output();
		output += "cuda::ptx::n32_t<";
		output += decimal( operation.pending );
		output += ">{})";
	}

	void emit( context& renderer, const ir::proxy_fence& operation )
	{
		begin( renderer, "cuda::ptx::fence_proxy_async(" );
		auto& output = renderer.output();
		switch ( operation.space )
		{
		case ir::address_space::global:
			output += "cuda::ptx::space_global";
			break;
		case ir::address_space::shared:
			output += operation.cluster ? "cuda::ptx::space_cluster"
			                            : "cuda::ptx::space_shared";
			break;
		default:
			break;
		}
		output += ')';
	}

	void emit( context& renderer, const ir::tensormap_fence& operation )
	{
		begin( renderer, "cuda::ptx::fence_proxy_tensormap_generic(" );
		auto& output = renderer.output();
		output
		    += operation.acquire ? "cuda::ptx::sem_acquire, " : "cuda::ptx::sem_release, ";
		output += scope_argument( operation.scope );
		if ( operation.address )
		{
			output += ", reinterpret_cast<const void*>(";
			renderer.argument( *operation.address );
			output += "), cuda::ptx::n32_t<128>{}";
		}
		output += ')';
	}

	// cuda::ptx::st_bulk spells `.weak.shared::cta` with a 64-bit size.
	void emit( context& renderer, const ir::bulk_store& operation )
	{
		if ( operation.weak && operation.space == ir::address_space::shared
		    && renderer.at( operation.size ).type == ir::width::b64 )
		{
			begin( renderer, "cuda::ptx::st_bulk(" );
			pointer( renderer, "", "void", operation.space, operation.address );
			renderer.argument( operation.size );
			renderer.output() += ')';
			return;
		}
		asm_instruction instruction( renderer );
		instruction.text = operation.weak ? "st.bulk.weak" : "st.bulk";
		instruction.text
		    += operation.space == ir::address_space::shared ? ".shared::cta " : " ";
		instruction.address( operation.address );
		instruction.next( operation.size );
		instruction.text += ", 0";
		instruction.write();
	}

	void emit( context& renderer, const ir::tensor_copy& operation )
	{
		if ( !plain_tensor_copy( operation ) )
		{
			tensor_copy_asm( renderer, operation );
			return;
		}
		begin( renderer,
		    operation.mode == ir::tensor_mode::gather4
		        ? "cuda::ptx::cp_async_bulk_tensor_tile_gather4"
		        : operation.mode == ir::tensor_mode::scatter4
		        ? "cuda::ptx::cp_async_bulk_tensor_tile_scatter4"
		        : "cuda::ptx::cp_async_bulk_tensor" );
		auto& output = renderer.output();
		output += operation.tensor.global_address ? "_override(" : "(";
		output += source_space( operation.route );
		if ( operation.route == ir::bulk_route::global_from_cta )
		{
			write_tensor( renderer, operation.tensor );
			output += ", ";
			space_pointer( renderer, "const ", "void", ir::address_space::shared,
			    operation.shared );
		}
		else
		{
			pointer(
			    renderer, "", "void", ir::address_space::shared, operation.shared );
			write_tensor( renderer, operation.tensor );
			output += ", ";
			barrier_pointer( renderer, ir::address_space::shared, *operation.barrier );
			if ( operation.cta_mask )
			{
				output += ", ";
				cast_argument( renderer, "std::uint16_t", *operation.cta_mask );
			}
		}
		output += ')';
	}

	void emit( context& renderer, const ir::tensor_reduce& operation )
	{
		// CCCL 13.5 moves .bulk_group after the override qualifiers.
		if ( operation.tensor.global_address || operation.policy
		    || ( operation.mode != ir::tensor_mode::implicit_tile
		        && operation.mode != ir::tensor_mode::tile ) )
		{
			asm_instruction instruction( renderer );
			auto& text = instruction.text;
			text = "cp.reduce.async.bulk.tensor."
			    + std::to_string( operation.tensor.dimensions )
			    + "d.global.shared::cta";
			text += spelling( reduction_spellings, operation.operation );
			text += spelling( mode_spellings, operation.mode );
			text += ".bulk_group";
			text += operation.policy ? ".L2::cache_hint" : "";
			instruction.tensor_suffix( operation.tensor );
			instruction.tensor( operation.tensor );
			text += ", ";
			instruction.address( operation.source );
			if ( operation.policy )
			{
				instruction.next( *operation.policy );
			}
			instruction.write();
			return;
		}
		begin( renderer, "cuda::ptx::cp_reduce_async_bulk_tensor(" );
		auto& output = renderer.output();
		output += source_space( ir::bulk_route::global_from_cta );
		output += operation_name( operation.operation );
		write_tensor( renderer, operation.tensor );
		output += ", ";
		space_pointer(
		    renderer, "const ", "void", ir::address_space::shared, operation.source );
		output += ')';
	}

	void emit( context& renderer, const ir::tensor_prefetch& operation )
	{
		const bool overridden = operation.tensor.global_address.has_value();
		const bool wrapper = overridden ? ( operation.policy || operation.evict_last )
		        && ( operation.mode == ir::tensor_mode::tile
		            || operation.mode == ir::tensor_mode::gather4 )
		                                : operation.policy
		        && ( operation.mode == ir::tensor_mode::implicit_tile
		            || operation.mode == ir::tensor_mode::tile );
		if ( !wrapper )
		{
			asm_instruction instruction( renderer );
			auto& text = instruction.text;
			text = "cp.async.bulk.prefetch.tensor."
			    + std::to_string( operation.tensor.dimensions ) + "d.L2.global";
			text += spelling( mode_spellings, operation.mode );
			text += operation.policy   ? ".L2::cache_hint"
			    : operation.evict_last ? ".L2::evict_last"
			                           : "";
			instruction.tensor_suffix( operation.tensor );
			instruction.tensor( operation.tensor );
			if ( operation.offsets.count != 0 )
			{
				text += ", ";
				instruction.list( std::span(
				    operation.offsets.values.data(), operation.offsets.count ) );
			}
			if ( operation.policy )
			{
				instruction.next( *operation.policy );
			}
			instruction.write();
			return;
		}
		begin( renderer, "cuda::ptx::cp_async_bulk_prefetch_tensor" );
		auto& output = renderer.output();
		output += operation.mode == ir::tensor_mode::gather4 ? "_tile_gather4" : "";
		output += operation.evict_last ? "_L2_evict_last" : "";
		output += overridden ? "_override" : "";
		output += "(cuda::ptx::space_global, ";
		write_tensor( renderer, operation.tensor );
		if ( operation.policy )
		{
			output += ", ";
			renderer.argument( *operation.policy );
		}
		output += ')';
	}

	void emit( context& renderer, const ir::tensormap_copy& operation )
	{
		begin( renderer, "cuda::ptx::tensormap_cp_fenceproxy(cuda::ptx::sem_release, " );
		auto& output = renderer.output();
		output += scope_argument( operation.scope );
		output += ", ";
		pointer( renderer, "", "void", ir::address_space::global, operation.destination );
		pointer( renderer, "const ", "void", ir::address_space::shared, operation.source );
		output += "cuda::ptx::n32_t<128>{})";
	}

	// cuda::ptx supports .global and .shared::cta without an allocation class.
	void emit( context& renderer, const ir::tensormap_replace& operation )
	{
		const auto field = spelling( field_spellings, operation.field );
		const auto constant = [ & ]
		{
			return std::get<ir::constant>( renderer.at( *operation.value ).operation )
			    .value;
		};
		if ( operation.space != ir::address_space::generic
		    && operation.allocation == ir::tensormap_allocation::none
		    && operation.field != ir::tensormap_field::alloc_class )
		{
			begin( renderer, "cuda::ptx::tensormap_replace_" );
			auto& output = renderer.output();
			output += field;
			output += operation.space == ir::address_space::global
			    ? "(cuda::ptx::space_global, "
			    : "(cuda::ptx::space_shared, ";
			pointer( renderer, "", "void", operation.space, operation.address );
			if ( ordered_field( operation.field ) )
			{
				output += "cuda::ptx::n32_t<";
				output += decimal( operation.ordinal );
				output += ">{}, ";
			}
			if ( immediate_field( operation.field ) )
			{
				output += "cuda::ptx::n32_t<";
				output += decimal( constant() );
				output += ">{}";
			}
			else
			{
				cast_argument( renderer,
				    wide_field( operation.field ) ? "std::uint64_t"
				                                  : "std::uint32_t",
				    *operation.value );
			}
			output += ')';
			return;
		}
		asm_instruction instruction( renderer );
		auto& text = instruction.text;
		text = "tensormap.replace.tile";
		if ( operation.field != ir::tensormap_field::alloc_class )
		{
			text += '.';
			text += field;
		}
		text += spelling( allocation_spellings, operation.allocation );
		text += tensormap_space( operation.space );
		text += ".b1024";
		if ( operation.field != ir::tensormap_field::alloc_class )
		{
			text += wide_field( operation.field ) ? ".b64" : ".b32";
		}
		text += ' ';
		instruction.address( operation.address );
		if ( ordered_field( operation.field ) )
		{
			text += ", " + decimal( operation.ordinal );
		}
		if ( operation.value )
		{
			if ( immediate_field( operation.field ) )
			{
				text += ", " + decimal( constant() );
			}
			else
			{
				instruction.next( *operation.value );
			}
		}
		instruction.write();
	}

	void emit( context& renderer, const ir::tensormap_query& operation, ir::width )
	{
		switch ( operation.space )
		{
		case ir::address_space::global:
			renderer.require_helper(
			    write_query_helper<ir::address_space::global>, ir::width::b1 );
			break;
		case ir::address_space::shared:
			renderer.require_helper(
			    write_query_helper<ir::address_space::shared>, ir::width::b1 );
			break;
		case ir::address_space::constant:
			renderer.require_helper(
			    write_query_helper<ir::address_space::constant>, ir::width::b1 );
			break;
		case ir::address_space::param:
			renderer.require_helper(
			    write_query_helper<ir::address_space::param>, ir::width::b1 );
			break;
		default:
			renderer.require_helper(
			    write_query_helper<ir::address_space::generic>, ir::width::b1 );
			break;
		}
		auto& output = renderer.output();
		output += renderer.prefix();
		output += "tensormap_query";
		output += query_suffix( operation.space );
		output += '(';
		renderer.argument( operation.address );
		output += ')';
	}
}
