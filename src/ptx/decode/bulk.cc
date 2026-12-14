// Recreated from the PTX ISA 9.5 documentation; tensor overrides are not executed
// on hardware (require sm_107f).
#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::string_view complete_tx = "mbarrier::complete_tx::bytes";

		bool require( mnemonic& modifiers, std::string_view name, std::string_view what )
		{
			return modifiers.consume( name ) || modifiers.required( what );
		}

		std::optional<std::uint8_t> dimensions( mnemonic& modifiers )
		{
			constexpr std::array<std::string_view, 5> names{
			    "1d", "2d", "3d", "4d", "5d" };
			for ( std::size_t index = 0; index < names.size(); ++index )
			{
				if ( modifiers.consume( names[ index ] ) )
				{
					return static_cast<std::uint8_t>( index + 1 );
				}
			}
			modifiers.required( "tensor dimension" );
			return std::nullopt;
		}

		std::optional<bulk_reduction> reduction( mnemonic& modifiers )
		{
			constexpr std::array names{
			    std::pair{ std::string_view( "add" ), bulk_reduction::add },
			    std::pair{ std::string_view( "min" ), bulk_reduction::minimum },
			    std::pair{ std::string_view( "max" ), bulk_reduction::maximum },
			    std::pair{ std::string_view( "inc" ), bulk_reduction::increment },
			    std::pair{ std::string_view( "dec" ), bulk_reduction::decrement },
			    std::pair{ std::string_view( "and" ), bulk_reduction::bitwise_and },
			    std::pair{ std::string_view( "or" ), bulk_reduction::bitwise_or },
			    std::pair{ std::string_view( "xor" ), bulk_reduction::bitwise_xor } };
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			modifiers.required( "reduction operation" );
			return std::nullopt;
		}

		std::optional<atomic_scope> scope( mnemonic& modifiers )
		{
			constexpr std::array names{
			    std::pair{ std::string_view( "cta" ), atomic_scope::cta },
			    std::pair{ std::string_view( "cluster" ), atomic_scope::cluster },
			    std::pair{ std::string_view( "gpu" ), atomic_scope::gpu },
			    std::pair{ std::string_view( "sys" ), atomic_scope::system } };
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			modifiers.required( "scope" );
			return std::nullopt;
		}

		bulk_report report( mnemonic& modifiers )
		{
			constexpr std::array names{
			    std::pair{ std::string_view( "mbarrier::report::disabled" ),
			        bulk_report::disabled },
			    std::pair{ std::string_view(
			                   "mbarrier::report::validity::per_16bytes::80000000" ),
			        bulk_report::validity_80000000 },
			    std::pair{
			        std::string_view( "mbarrier::report::validity::per_16bytes::8000" ),
			        bulk_report::validity_8000 },
			    std::pair{
			        std::string_view( "mbarrier::report::validity::per_16bytes::80" ),
			        bulk_report::validity_80 },
			    std::pair{
			        std::string_view( "mbarrier::report::validity::per_16bytes::8" ),
			        bulk_report::validity_8 },
			    std::pair{
			        std::string_view( "mbarrier::report::validity::per_element::ff" ),
			        bulk_report::element_ff } };
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			return bulk_report::none;
		}

		bulk_multicast multicast( mnemonic& modifiers )
		{
			if ( modifiers.consume( "multicast::cluster" ) )
			{
				return bulk_multicast::cluster;
			}
			if ( modifiers.consume( "multicast::cluster::16b" ) )
			{
				return bulk_multicast::cluster_16b;
			}
			if ( modifiers.consume( "multicast::cluster::32b" ) )
			{
				return bulk_multicast::cluster_32b;
			}
			return bulk_multicast::none;
		}

		// The rank determines both the attribute qualifier and its operand grammar.
		bool tensor_modifiers(
		    mnemonic& modifiers, std::uint8_t rank, tensor_operand& result )
		{
			if ( modifiers.consume( "override::global_address" ) )
			{
				result.global_address.emplace();
				if ( !modifiers.empty() )
				{
					const auto span = modifiers.modifier().span;
					if ( modifiers.consume( rank == 1
					             ? "override::global_dim"
					             : "override::global_dim_stride" ) )
					{
						result.attributes.emplace().qualifier = span;
					}
				}
			}
			return modifiers.finish();
		}

		bool attribute_vector( context& input, std::size_t count, register_operand* values )
		{
			vector_operand list;
			if ( !input.vector( list, count, false ) || !input.comma() )
			{
				return false;
			}
			for ( std::size_t index = 0; index < count; ++index )
			{
				const auto& element = list.elements[ index ];
				values[ index ] = { *element.id, element.span };
			}
			return true;
		}

		// Override vectors can contain literals and exceed source_vector's lane limit.
		bool coordinates( context& input, std::uint8_t count, tensor_operand& result )
		{
			auto& list = result.coordinates;
			if ( !result.global_address
			    || input.current().kind != token_kind::left_brace )
			{
				return input.vector( list, count, false );
			}
			const auto start = input.current().span.offset;
			if ( !input.advance() )
			{
				return false;
			}
			for ( ; list.count < count; ++list.count )
			{
				if ( list.count != 0 && !input.comma() )
				{
					return false;
				}
				auto& element = list.elements[ list.count ];
				if ( input.current().kind == token_kind::identifier
				    && input.current().text != "WARP_SZ" )
				{
					if ( !input.destination( element, false ) )
					{
						return false;
					}
				}
				else
				{
					operand literal;
					if ( !input.literal( literal ) )
					{
						return false;
					}
					element.span = literal.span;
					result.coordinate_literals[ list.count ]
					    = std::get<immediate>( literal.value );
				}
			}
			const auto end = input.current().span;
			list.span = { start, end.offset + end.length - start };
			if ( input.current().kind != token_kind::right_brace )
			{
				return input.fail( end, "expected '}'" );
			}
			return input.advance();
		}

		bool tensor(
		    context& input, std::uint8_t rank, std::uint8_t count, tensor_operand& result )
		{
			const auto start = input.current().span.offset;
			if ( input.current().kind != token_kind::left_bracket )
			{
				return input.fail( input.current().span, "expected '['" );
			}
			if ( !input.advance() || !input.reg( result.map ) || !input.comma() )
			{
				return false;
			}
			if ( result.global_address
			    && ( !input.reg( *result.global_address ) || !input.comma() ) )
			{
				return false;
			}
			if ( result.attributes )
			{
				auto& attributes = *result.attributes;
				if ( !attribute_vector( input, rank, attributes.sizes.data() ) )
				{
					return false;
				}
				if ( rank > 1
				    && ( !attribute_vector(
				             input, rank - 1u, attributes.lower_strides.data() )
				        || !input.reg( attributes.upper_strides )
				        || !input.comma() ) )
				{
					return false;
				}
			}
			if ( !coordinates( input, count, result ) )
			{
				return false;
			}
			const auto end = input.current().span;
			if ( input.current().kind != token_kind::right_bracket )
			{
				return input.fail( end, "expected ']'" );
			}
			result.span = { start, end.offset + end.length - start };
			return input.advance();
		}

		// gather4/scatter4 take one column and four rows.
		std::uint8_t coordinate_count( tensor_mode mode, std::uint8_t dimensions )
		{
			return mode == tensor_mode::gather4 || mode == tensor_mode::scatter4
			    ? 5
			    : dimensions;
		}

		// The im2col offsets (dimensions - 2) or wHalo and wOffset of a load mode.
		std::uint8_t offset_count( tensor_mode mode, std::uint8_t dimensions )
		{
			switch ( mode )
			{
			case tensor_mode::im2col:
				return dimensions > 2 ? static_cast<std::uint8_t>( dimensions - 2 )
				                      : 0;
			case tensor_mode::im2col_w:
			case tensor_mode::im2col_w_128:
				return 2;
			default:
				return 0;
			}
		}

		tensor_mode load_mode( mnemonic& modifiers )
		{
			constexpr std::array names{
			    std::pair{ std::string_view( "tile" ), tensor_mode::tile },
			    std::pair{ std::string_view( "tile::gather4" ), tensor_mode::gather4 },
			    std::pair{ std::string_view( "im2col" ), tensor_mode::im2col },
			    std::pair{ std::string_view( "im2col::w" ), tensor_mode::im2col_w },
			    std::pair{
			        std::string_view( "im2col::w::128" ), tensor_mode::im2col_w_128 } };
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			return tensor_mode::implicit_tile;
		}

		// scatter4 is valid for copies, not reductions.
		tensor_mode store_mode( mnemonic& modifiers, bool copy )
		{
			if ( modifiers.consume( "tile" ) )
			{
				return tensor_mode::tile;
			}
			if ( copy && modifiers.consume( "tile::scatter4" ) )
			{
				return tensor_mode::scatter4;
			}
			if ( modifiers.consume( "im2col_no_offs" ) )
			{
				return tensor_mode::im2col_no_offs;
			}
			if ( modifiers.consume( "im2col_no_offs::w" ) )
			{
				return tensor_mode::im2col_no_offs_w;
			}
			return tensor_mode::implicit_tile;
		}

		bool optional_operand(
		    context& input, bool present, std::optional<operand>& result )
		{
			return !present || ( input.comma() && input.source( result.emplace() ) );
		}

		bool decode_prefetch(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			if ( modifiers.consume( "tensor" ) )
			{
				tensor_prefetch value{};
				const auto count = dimensions( modifiers );
				if ( !count || !require( modifiers, "L2", "'.L2'" )
				    || !require( modifiers, "global", "'.global'" ) )
				{
					return false;
				}
				value.dimensions = *count;
				value.mode = load_mode( modifiers );
				const bool hinted = modifiers.consume( "L2::cache_hint" );
				value.evict_last = !hinted && modifiers.consume( "L2::evict_last" );
				const auto offsets = offset_count( value.mode, value.dimensions );
				if ( !tensor_modifiers( modifiers, value.dimensions, value.tensor )
				    || !tensor( input, value.dimensions,
				        coordinate_count( value.mode, value.dimensions ),
				        value.tensor ) )
				{
					return false;
				}
				if ( offsets != 0
				    && ( !input.comma()
				        || !input.vector( value.im2col, offsets, false ) ) )
				{
					return false;
				}
				if ( !optional_operand( input, hinted, value.policy ) )
				{
					return false;
				}
				result = value;
				return true;
			}
			bulk_prefetch value{};
			if ( !require( modifiers, "L2", "'.L2'" )
			    || !require( modifiers, "global", "'.global'" ) )
			{
				return false;
			}
			const bool hinted = modifiers.consume( "L2::cache_hint" );
			value.evict_last = !hinted && modifiers.consume( "L2::evict_last" );
			if ( !modifiers.finish()
			    || !input.address( value.source, memory_space::global )
			    || !input.comma() || !input.source( value.size )
			    || !optional_operand( input, hinted, value.policy ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool decode_tensor(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			tensor_copy value{};
			const auto count = dimensions( modifiers );
			if ( !count )
			{
				return false;
			}
			value.dimensions = *count;
			if ( modifiers.consume( "global" ) )
			{
				value.route = bulk_route::global_from_cta;
				if ( !require( modifiers, "shared::cta", "'.shared::cta'" ) )
				{
					return false;
				}
				value.mode = store_mode( modifiers, true );
				if ( !require( modifiers, "bulk_group", "'.bulk_group'" ) )
				{
					return false;
				}
				value.hinted = modifiers.consume( "L2::cache_hint" );
				if ( !tensor_modifiers( modifiers, value.dimensions, value.tensor )
				    || !tensor( input, value.dimensions,
				        coordinate_count( value.mode, value.dimensions ),
				        value.tensor )
				    || !input.comma()
				    || !input.address( value.shared, memory_space::shared )
				    || !optional_operand( input, value.hinted, value.policy ) )
				{
					return false;
				}
				result = value;
				return true;
			}
			if ( modifiers.consume( "shared::cluster" ) )
			{
				value.route = bulk_route::cluster_from_global;
			}
			else if ( modifiers.consume( "shared::cta" ) )
			{
				value.route = bulk_route::cta_from_global;
			}
			else
			{
				return modifiers.required( "tensor copy direction" );
			}
			if ( !require( modifiers, "global", "'.global'" ) )
			{
				return false;
			}
			value.mode = load_mode( modifiers );
			if ( !require( modifiers, complete_tx, "'.mbarrier::complete_tx::bytes'" ) )
			{
				return false;
			}
			value.report = report( modifiers );
			if ( value.route == bulk_route::cluster_from_global )
			{
				value.multicast = multicast( modifiers );
			}
			if ( modifiers.consume( "cta_group::1" ) )
			{
				value.cta_group = 1;
			}
			else if ( modifiers.consume( "cta_group::2" ) )
			{
				value.cta_group = 2;
			}
			value.hinted = modifiers.consume( "L2::cache_hint" );
			const auto offsets = offset_count( value.mode, value.dimensions );
			if ( !tensor_modifiers( modifiers, value.dimensions, value.tensor )
			    || !input.address( value.shared, memory_space::shared )
			    || !input.comma()
			    || !tensor( input, value.dimensions,
			        coordinate_count( value.mode, value.dimensions ), value.tensor )
			    || !input.comma()
			    || !input.address( value.barrier.emplace(), memory_space::shared ) )
			{
				return false;
			}
			if ( offsets != 0
			    && ( !input.comma() || !input.vector( value.im2col, offsets, false ) ) )
			{
				return false;
			}
			if ( !optional_operand(
			         input, value.multicast != bulk_multicast::none, value.cta_mask )
			    || !optional_operand( input, value.hinted, value.policy ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool semantics(
		    mnemonic& modifiers, bulk_semantics& result, atomic_scope& scope_value )
		{
			if ( modifiers.consume( "weak" ) )
			{
				result = bulk_semantics::weak;
				return true;
			}
			if ( !modifiers.consume( "relaxed" ) )
			{
				return true;
			}
			result = bulk_semantics::relaxed;
			const auto value = scope( modifiers );
			if ( !value )
			{
				return false;
			}
			scope_value = *value;
			return true;
		}

		bool copy_modifiers( mnemonic& modifiers, bulk_copy& value, bool& masked )
		{
			if ( modifiers.consume( "global" ) )
			{
				value.route = bulk_route::global_from_cta;
				if ( !require( modifiers, "shared::cta", "'.shared::cta'" )
				    || !require( modifiers, "bulk_group", "'.bulk_group'" ) )
				{
					return false;
				}
				value.hinted = modifiers.consume( "L2::cache_hint" );
				masked = modifiers.consume( "cp_mask" );
				return true;
			}
			if ( modifiers.consume( "shared::cluster" ) )
			{
				if ( modifiers.consume( "shared::cta" ) )
				{
					value.route = bulk_route::cluster_from_cta;
					return require( modifiers, complete_tx,
					    "'.mbarrier::complete_tx::bytes'" );
				}
				value.route = bulk_route::cluster_from_global;
				if ( !require( modifiers, "global", "'.global'" )
				    || !require( modifiers, complete_tx,
				        "'.mbarrier::complete_tx::bytes'" ) )
				{
					return false;
				}
				value.report = report( modifiers );
				value.multicast = multicast( modifiers );
				value.hinted = modifiers.consume( "L2::cache_hint" );
				return true;
			}
			if ( !modifiers.consume( "shared::cta" ) )
			{
				return modifiers.required( "bulk copy direction" );
			}
			value.route = bulk_route::cta_from_global;
			if ( !require( modifiers, "global", "'.global'" )
			    || !require(
			        modifiers, complete_tx, "'.mbarrier::complete_tx::bytes'" ) )
			{
				return false;
			}
			value.report = report( modifiers );
			value.hinted = modifiers.consume( "L2::cache_hint" );
			value.ignore_oob = modifiers.consume( "ignore_oob" );
			return true;
		}

		bool decode_copy(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			bulk_copy value{};
			bool masked = false;
			if ( !semantics( modifiers, value.semantics, value.scope )
			    || !copy_modifiers( modifiers, value, masked ) )
			{
				return false;
			}
			if ( value.semantics == bulk_semantics::relaxed
			    && !require( modifiers, "b128", "'.b128'" ) )
			{
				return false;
			}
			const bool to_global = value.route == bulk_route::global_from_cta;
			const bool from_global = value.route == bulk_route::cluster_from_global
			    || value.route == bulk_route::cta_from_global;
			if ( !modifiers.finish()
			    || !input.address( value.destination,
			        to_global ? memory_space::global : memory_space::shared )
			    || !input.comma()
			    || !input.address( value.source,
			        from_global ? memory_space::global : memory_space::shared )
			    || !input.comma() || !input.source( value.size )
			    || !optional_operand( input, value.ignore_oob, value.ignore_left )
			    || !optional_operand( input, value.ignore_oob, value.ignore_right ) )
			{
				return false;
			}
			if ( !to_global
			    && ( !input.comma()
			        || !input.address(
			            value.barrier.emplace(), memory_space::shared ) ) )
			{
				return false;
			}
			if ( !optional_operand(
			         input, value.multicast != bulk_multicast::none, value.cta_mask )
			    || !optional_operand( input, value.hinted, value.policy )
			    || !optional_operand( input, masked, value.byte_mask ) )
			{
				return false;
			}
			result = value;
			return true;
		}

		bool tensormap_space(
		    mnemonic& modifiers, memory_space& result, bool* explicit_entry = nullptr )
		{
			if ( modifiers.consume( "global" ) )
			{
				result = memory_space::global;
			}
			else if ( modifiers.consume( "shared::cta" ) )
			{
				result = memory_space::shared;
			}
			else if ( explicit_entry && modifiers.consume( "const" ) )
			{
				result = memory_space::constant;
			}
			else if ( explicit_entry && modifiers.consume( "param" ) )
			{
				result = memory_space::param;
			}
			else if ( explicit_entry && modifiers.consume( "param::entry" ) )
			{
				result = memory_space::param;
				*explicit_entry = true;
			}
			return require( modifiers, "b1024", "'.b1024'" );
		}

		std::optional<tensormap_field> field( mnemonic& modifiers )
		{
			constexpr std::array names{
			    std::pair{ std::string_view( "rank" ), tensormap_field::rank },
			    std::pair{ std::string_view( "box_dim" ), tensormap_field::box_dim },
			    std::pair{
			        std::string_view( "global_dim" ), tensormap_field::global_dim },
			    std::pair{ std::string_view( "global_stride" ),
			        tensormap_field::global_stride },
			    std::pair{ std::string_view( "element_stride" ),
			        tensormap_field::element_stride },
			    std::pair{ std::string_view( "elemtype" ), tensormap_field::elemtype },
			    std::pair{ std::string_view( "interleave_layout" ),
			        tensormap_field::interleave_layout },
			    std::pair{
			        std::string_view( "swizzle_mode" ), tensormap_field::swizzle_mode },
			    std::pair{ std::string_view( "swizzle_atomicity" ),
			        tensormap_field::swizzle_atomicity },
			    std::pair{
			        std::string_view( "fill_mode" ), tensormap_field::fill_mode },
			    std::pair{ std::string_view( "global_address" ),
			        tensormap_field::global_address } };
			for ( const auto& [ name, value ] : names )
			{
				if ( modifiers.consume( name ) )
				{
					return value;
				}
			}
			return std::nullopt;
		}

		tensormap_allocation allocation( mnemonic& modifiers )
		{
			if ( modifiers.consume( "alloc_small" ) )
			{
				return tensormap_allocation::small;
			}
			if ( modifiers.consume( "alloc_large" ) )
			{
				return tensormap_allocation::large;
			}
			if ( modifiers.consume( "alloc_same" ) )
			{
				return tensormap_allocation::same;
			}
			return tensormap_allocation::none;
		}

		bool decode_replace(
		    mnemonic& modifiers, context& input, instruction_operation& result )
		{
			tensormap_replace value{};
			if ( !require( modifiers, "tile", "'.tile'" ) )
			{
				return false;
			}
			const auto named = field( modifiers );
			value.field = named.value_or( tensormap_field::alloc_class );
			if ( !named || value.field == tensormap_field::global_address )
			{
				value.allocation = allocation( modifiers );
				if ( !named && value.allocation == tensormap_allocation::none )
				{
					return modifiers.required( "tensor-map field" );
				}
			}
			if ( !tensormap_space( modifiers, value.space ) )
			{
				return false;
			}
			if ( named && !modifiers.type( value.type ) )
			{
				return false;
			}
			if ( !modifiers.finish() || !input.address( value.address, value.space ) )
			{
				return false;
			}
			if ( !named )
			{
				result = value;
				return true;
			}
			const bool ordered = value.field == tensormap_field::box_dim
			    || value.field == tensormap_field::global_dim
			    || value.field == tensormap_field::global_stride
			    || value.field == tensormap_field::element_stride;
			if ( ordered
			    && ( !input.comma() || !input.literal( value.ordinal.emplace() ) ) )
			{
				return false;
			}
			if ( !input.comma() || !input.source( value.value.emplace() ) )
			{
				return false;
			}
			result = value;
			return true;
		}
	}

	bool decode_bulk( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.consume( "prefetch" ) )
		{
			return decode_prefetch( modifiers, input, result );
		}
		if ( modifiers.consume( "commit_group" ) )
		{
			if ( !modifiers.finish() )
			{
				return false;
			}
			result = bulk_commit{};
			return true;
		}
		if ( modifiers.consume( "wait_group" ) )
		{
			bulk_wait value{};
			value.read = modifiers.consume( "read" );
			value.async_proxy_only
			    = !value.read && modifiers.consume( "sync_restrict::proxy::async" );
			if ( !modifiers.finish() || !input.literal( value.pending ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		if ( modifiers.consume( "tensor" ) )
		{
			return decode_tensor( modifiers, input, result );
		}
		return decode_copy( modifiers, input, result );
	}

	bool decode_bulk_reduce(
	    mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( !require( modifiers, "async", "'.async'" )
		    || !require( modifiers, "bulk", "'.bulk'" ) )
		{
			return false;
		}
		if ( modifiers.consume( "tensor" ) )
		{
			tensor_reduce value{};
			const auto count = dimensions( modifiers );
			if ( !count || !require( modifiers, "global", "'.global'" )
			    || !require( modifiers, "shared::cta", "'.shared::cta'" ) )
			{
				return false;
			}
			value.dimensions = *count;
			const auto operation = reduction( modifiers );
			if ( !operation )
			{
				return false;
			}
			value.operation = *operation;
			value.mode = store_mode( modifiers, false );
			if ( !require( modifiers, "bulk_group", "'.bulk_group'" ) )
			{
				return false;
			}
			value.hinted = modifiers.consume( "L2::cache_hint" );
			if ( !tensor_modifiers( modifiers, value.dimensions, value.tensor )
			    || !tensor( input, value.dimensions, value.dimensions, value.tensor )
			    || !input.comma()
			    || !input.address( value.source, memory_space::shared )
			    || !optional_operand( input, value.hinted, value.policy ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		bulk_reduce value{};
		if ( modifiers.consume( "relaxed" ) )
		{
			const auto chosen = scope( modifiers );
			if ( !chosen )
			{
				return false;
			}
			value.scope = *chosen;
		}
		if ( modifiers.consume( "shared::cluster" ) )
		{
			value.route = bulk_route::cluster_from_cta;
			if ( !require( modifiers, "shared::cta", "'.shared::cta'" )
			    || !require(
			        modifiers, complete_tx, "'.mbarrier::complete_tx::bytes'" ) )
			{
				return false;
			}
		}
		else if ( !require( modifiers, "global", "'.global'" )
		    || !require( modifiers, "shared::cta", "'.shared::cta'" )
		    || !require( modifiers, "bulk_group", "'.bulk_group'" ) )
		{
			return false;
		}
		else
		{
			value.hinted = modifiers.consume( "L2::cache_hint" );
		}
		const auto operation = reduction( modifiers );
		if ( !operation )
		{
			return false;
		}
		value.operation = *operation;
		if ( !modifiers.empty() && modifiers.modifier().text == "noftz" )
		{
			value.no_flush_span = modifiers.modifier().span;
			value.no_flush = modifiers.consume( "noftz" );
		}
		const bool to_global = value.route == bulk_route::global_from_cta;
		if ( !modifiers.type( value.type ) || !modifiers.finish()
		    || !input.address(
		        value.destination, to_global ? memory_space::global : memory_space::shared )
		    || !input.comma() || !input.address( value.source, memory_space::shared )
		    || !input.comma() || !input.source( value.size ) )
		{
			return false;
		}
		if ( !to_global
		    && ( !input.comma()
		        || !input.address( value.barrier.emplace(), memory_space::shared ) ) )
		{
			return false;
		}
		if ( !optional_operand( input, value.hinted, value.policy ) )
		{
			return false;
		}
		result = value;
		return true;
	}

	bool decode_proxy_fence( mnemonic& modifiers, instruction_operation& result )
	{
		proxy_fence value{};
		if ( !require( modifiers, "async", "'.async'" ) )
		{
			return false;
		}
		if ( modifiers.consume( "global" ) )
		{
			value.space = memory_space::global;
		}
		else if ( modifiers.consume( "shared::cta" ) )
		{
			value.space = memory_space::shared;
		}
		else if ( modifiers.consume( "shared::cluster" ) )
		{
			value.space = memory_space::shared;
			value.cluster = true;
		}
		if ( !modifiers.finish() )
		{
			return false;
		}
		result = value;
		return true;
	}

	bool decode_tensormap_fence(
	    mnemonic& modifiers, context& input, instruction_operation& result )
	{
		tensormap_fence value{};
		if ( !require( modifiers, "tensormap::generic", "'.tensormap::generic'" ) )
		{
			return false;
		}
		value.acquire = modifiers.consume( "acquire" );
		if ( !value.acquire && !require( modifiers, "release", "semantics" ) )
		{
			return false;
		}
		const auto chosen = scope( modifiers );
		if ( !chosen || !modifiers.finish() )
		{
			return false;
		}
		value.scope = *chosen;
		if ( value.acquire
		    && ( !input.address( value.tensor_map.emplace(), memory_space::generic )
		        || !input.comma() || !input.literal( value.size.emplace() ) ) )
		{
			return false;
		}
		result = value;
		return true;
	}

	bool decode_bulk_store( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		bulk_store value{};
		if ( !require( modifiers, "bulk", "'.bulk'" ) )
		{
			return false;
		}
		value.weak = modifiers.consume( "weak" );
		if ( modifiers.consume( "shared::cta" ) )
		{
			value.space = memory_space::shared;
		}
		if ( !modifiers.finish() || !input.address( value.address, value.space )
		    || !input.comma() || !input.source( value.size ) || !input.comma()
		    || !input.literal( value.initial ) )
		{
			return false;
		}
		result = value;
		return true;
	}

	bool decode_tensormap( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		if ( modifiers.consume( "replace" ) )
		{
			return decode_replace( modifiers, input, result );
		}
		if ( modifiers.consume( "query" ) )
		{
			tensormap_query value{};
			if ( !require( modifiers, "alloc_class_large", "'.alloc_class_large'" )
			    || !tensormap_space( modifiers, value.space, &value.explicit_entry )
			    || !modifiers.finish() || !input.reg( value.destination )
			    || !input.comma() || !input.address( value.address, value.space ) )
			{
				return false;
			}
			result = value;
			return true;
		}
		tensormap_copy value{};
		if ( !require( modifiers, "cp_fenceproxy", "'.cp_fenceproxy'" )
		    || !require( modifiers, "global", "'.global'" )
		    || !require( modifiers, "shared::cta", "'.shared::cta'" )
		    || !require( modifiers, "tensormap::generic", "'.tensormap::generic'" )
		    || !require( modifiers, "release", "'.release'" ) )
		{
			return false;
		}
		const auto chosen = scope( modifiers );
		if ( !chosen || !require( modifiers, "sync", "'.sync'" )
		    || !require( modifiers, "aligned", "'.aligned'" ) || !modifiers.finish()
		    || !input.address( value.destination, memory_space::global ) || !input.comma()
		    || !input.address( value.source, memory_space::shared ) || !input.comma()
		    || !input.literal( value.size ) )
		{
			return false;
		}
		value.scope = *chosen;
		result = value;
		return true;
	}
}
