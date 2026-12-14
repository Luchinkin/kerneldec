// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100a, sm_101a/sm_110a, sm_103a, sm_107a or their sm_100f/sm_103f/sm_107f/sm_110f families).
#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace kerneldec::ptx::decode
{
	namespace
	{
		constexpr std::array operation_names{
		    std::pair{ std::string_view( "alloc" ), tcgen05_operation::alloc },
		    std::pair{ std::string_view( "dealloc" ), tcgen05_operation::dealloc },
		    std::pair{ std::string_view( "relinquish_alloc_permit" ),
		        tcgen05_operation::relinquish_alloc_permit },
		    std::pair{ std::string_view( "ld" ), tcgen05_operation::load },
		    std::pair{ std::string_view( "st" ), tcgen05_operation::store },
		    std::pair{ std::string_view( "wait::ld" ), tcgen05_operation::wait_load },
		    std::pair{ std::string_view( "wait::st" ), tcgen05_operation::wait_store },
		    std::pair{ std::string_view( "cp" ), tcgen05_operation::copy },
		    std::pair{ std::string_view( "shift" ), tcgen05_operation::shift },
		    std::pair{ std::string_view( "fence::before_thread_sync" ),
		        tcgen05_operation::fence_before },
		    std::pair{ std::string_view( "fence::after_thread_sync" ),
		        tcgen05_operation::fence_after },
		    std::pair{ std::string_view( "commit" ), tcgen05_operation::commit },
		    std::pair{ std::string_view( "mma" ), tcgen05_operation::mma } };

		constexpr std::array shape_names{
		    std::pair{ std::string_view( "16x64b" ), tcgen05_shape::s16x64b },
		    std::pair{ std::string_view( "16x128b" ), tcgen05_shape::s16x128b },
		    std::pair{ std::string_view( "16x256b" ), tcgen05_shape::s16x256b },
		    std::pair{ std::string_view( "32x32b" ), tcgen05_shape::s32x32b },
		    std::pair{ std::string_view( "16x32bx2" ), tcgen05_shape::s16x32bx2 },
		    std::pair{ std::string_view( "128x256b" ), tcgen05_shape::s128x256b },
		    std::pair{ std::string_view( "4x256b" ), tcgen05_shape::s4x256b },
		    std::pair{ std::string_view( "128x128b" ), tcgen05_shape::s128x128b },
		    std::pair{ std::string_view( "64x128b" ), tcgen05_shape::s64x128b },
		    std::pair{ std::string_view( "32x128b" ), tcgen05_shape::s32x128b } };

		constexpr std::array repeat_names{
		    std::pair{ std::string_view( "x1" ), std::uint8_t{ 1 } },
		    std::pair{ std::string_view( "x2" ), std::uint8_t{ 2 } },
		    std::pair{ std::string_view( "x4" ), std::uint8_t{ 4 } },
		    std::pair{ std::string_view( "x8" ), std::uint8_t{ 8 } },
		    std::pair{ std::string_view( "x16" ), std::uint8_t{ 16 } },
		    std::pair{ std::string_view( "x32" ), std::uint8_t{ 32 } },
		    std::pair{ std::string_view( "x64" ), std::uint8_t{ 64 } },
		    std::pair{ std::string_view( "x128" ), std::uint8_t{ 128 } } };

		constexpr std::array multicast_names{
		    std::pair{
		        std::string_view( "warpx2::02_13" ), tcgen05_multicast::warpx2_02_13 },
		    std::pair{
		        std::string_view( "warpx2::01_23" ), tcgen05_multicast::warpx2_01_23 },
		    std::pair{ std::string_view( "warpx4" ), tcgen05_multicast::warpx4 } };

		constexpr std::array source_format_names{
		    std::pair{ std::string_view( "b6x16_p32" ), tcgen05_source_format::b6x16_p32 },
		    std::pair{
		        std::string_view( "b4x16_p64" ), tcgen05_source_format::b4x16_p64 } };

		constexpr std::array kind_names{
		    std::pair{ std::string_view( "kind::f16" ), tcgen05_kind::f16 },
		    std::pair{ std::string_view( "kind::tf32" ), tcgen05_kind::tf32 },
		    std::pair{ std::string_view( "kind::f8f6f4" ), tcgen05_kind::f8f6f4 },
		    std::pair{ std::string_view( "kind::i8" ), tcgen05_kind::i8 },
		    std::pair{ std::string_view( "kind::mxf8f6f4" ), tcgen05_kind::mxf8f6f4 },
		    std::pair{ std::string_view( "kind::mxf4" ), tcgen05_kind::mxf4 },
		    std::pair{ std::string_view( "kind::mxf4nvf4" ), tcgen05_kind::mxf4nvf4 },
		    std::pair{ std::string_view( "kind::ti16" ), tcgen05_kind::ti16 } };

		constexpr std::array element_names{
		    std::pair{ std::string_view( "u32" ), tcgen05_element::u32 },
		    std::pair{ std::string_view( "s32" ), tcgen05_element::s32 },
		    std::pair{ std::string_view( "f32" ), tcgen05_element::f32 } };

		constexpr std::array scale_names{
		    std::pair{ std::string_view( "scale_vec::1X" ), tcgen05_scale::vector_1x },
		    std::pair{ std::string_view( "scale_vec::2X" ), tcgen05_scale::vector_2x },
		    std::pair{ std::string_view( "scale_vec::4X" ), tcgen05_scale::vector_4x },
		    std::pair{ std::string_view( "block16" ), tcgen05_scale::block16 },
		    std::pair{ std::string_view( "block32" ), tcgen05_scale::block32 } };

		constexpr std::array collector_names{
		    std::pair{ std::string_view( "fill" ), tcgen05_collector::fill },
		    std::pair{ std::string_view( "use" ), tcgen05_collector::use },
		    std::pair{ std::string_view( "lastuse" ), tcgen05_collector::last_use },
		    std::pair{ std::string_view( "discard" ), tcgen05_collector::discard } };

		template <typename Value, std::size_t Count>
		std::optional<Value> find_name( std::string_view text,
		    const std::array<std::pair<std::string_view, Value>, Count>& names )
		{
			for ( const auto& [ name, value ] : names )
			{
				if ( name == text )
				{
					return value;
				}
			}
			return std::nullopt;
		}

		// `collector::a::<op>`, `collector::b::<op>`, or `collector::b<N>::<op>` with buffer N
		// in 0-3.
		bool collector( std::string_view text, tcgen05_qualifiers& result )
		{
			constexpr std::string_view prefix = "collector::";
			if ( !text.starts_with( prefix ) )
			{
				return false;
			}
			text.remove_prefix( prefix.size() );
			const auto separator = text.find( "::" );
			if ( separator == std::string_view::npos )
			{
				return false;
			}
			const auto buffer = text.substr( 0, separator );
			const auto usage
			    = find_name( text.substr( separator + 2 ), collector_names );
			if ( !usage )
			{
				return false;
			}
			if ( buffer == "a" )
			{
				if ( result.collector_a != tcgen05_collector::none )
				{
					return false;
				}
				result.collector_a = *usage;
				return true;
			}
			if ( result.collector_b != tcgen05_collector::none )
			{
				return false;
			}
			if ( buffer == "b" )
			{
				result.collector_b = *usage;
				return true;
			}
			if ( buffer.size() != 2 || buffer[ 0 ] != 'b' || buffer[ 1 ] < '0'
			    || buffer[ 1 ] > '3' )
			{
				return false;
			}
			result.collector_b = *usage;
			result.collector_b_numbered = true;
			result.collector_buffer = static_cast<std::uint8_t>( buffer[ 1 ] - '0' );
			return true;
		}

		template <typename Value> bool assign_once( Value& field, Value value )
		{
			if ( field != Value{} )
			{
				return false;
			}
			field = value;
			return true;
		}

		bool flag_once( bool& field )
		{
			if ( field )
			{
				return false;
			}
			field = true;
			return true;
		}

		bool load_qualifier( std::string_view text, tcgen05_qualifiers& result )
		{
			if ( text == "red" )
			{
				return flag_once( result.reduce );
			}
			if ( text == "spcompress" )
			{
				return flag_once( result.sparse_compress );
			}
			if ( text == "sp::2:4" )
			{
				return flag_once( result.sparsity_2_4 );
			}
			if ( text == "b2" )
			{
				return flag_once( result.index_b2 );
			}
			if ( text == "min" || text == "max" )
			{
				return assign_once( result.reduction,
				    text == "min" ? tcgen05_reduction::min
				                  : tcgen05_reduction::max );
			}
			if ( text == "abs" )
			{
				return flag_once( result.absolute );
			}
			if ( text == "NaN" )
			{
				return flag_once( result.nan );
			}
			if ( const auto element = find_name( text, element_names ) )
			{
				return assign_once( result.element, *element );
			}
			return false;
		}

		// Qualifiers are mutually exclusive within each category.
		bool classify( std::string_view text, tcgen05_qualifiers& result )
		{
			const auto operation = result.operation;
			if ( text == "cta_group::1" || text == "cta_group::2" )
			{
				return assign_once( result.cta_group,
				    static_cast<std::uint8_t>( text.back() - '0' ) );
			}
			if ( text == "sync" )
			{
				return flag_once( result.sync );
			}
			if ( text == "aligned" )
			{
				return flag_once( result.aligned );
			}
			if ( text == "exclusive" )
			{
				return flag_once( result.exclusive );
			}
			if ( text == "shared::cta" || text == "shared::cluster" )
			{
				return assign_once( result.space,
				    text == "shared::cta" ? tcgen05_space::shared_cta
				                          : tcgen05_space::shared_cluster );
			}
			if ( const auto shape = find_name( text, shape_names ) )
			{
				return assign_once( result.shape, *shape );
			}
			if ( const auto repeat = find_name( text, repeat_names ) )
			{
				return assign_once( result.repeat, *repeat );
			}
			if ( ( text == "pack::16b" && operation == tcgen05_operation::load )
			    || ( text == "unpack::16b" && operation == tcgen05_operation::store ) )
			{
				return flag_once( result.packed );
			}
			if ( text == "b32" )
			{
				return flag_once( result.b32 );
			}
			if ( text == "b64" )
			{
				return flag_once( result.b64 );
			}
			if ( const auto multicast = find_name( text, multicast_names ) )
			{
				return assign_once( result.multicast, *multicast );
			}
			if ( text == "b8x16" )
			{
				return flag_once( result.destination_format );
			}
			if ( const auto format = find_name( text, source_format_names ) )
			{
				return assign_once( result.source_format, *format );
			}
			if ( text == "down" )
			{
				return flag_once( result.down );
			}
			if ( text == "mbarrier::arrive::one" )
			{
				return flag_once( result.arrive_one );
			}
			if ( text == "multicast::cluster" || text == "multicast::cluster::16b"
			    || text == "multicast::cluster::32b" )
			{
				return assign_once( result.cta_mask,
				    text == "multicast::cluster" ? tcgen05_cta_mask::cluster
				        : text == "multicast::cluster::16b"
				        ? tcgen05_cta_mask::cluster_16b
				        : tcgen05_cta_mask::cluster_32b );
			}
			if ( operation == tcgen05_operation::commit
			    && text == "sync_restrict::shared::read::mma::a" )
			{
				return flag_once( result.sync_restrict );
			}
			if ( operation == tcgen05_operation::load )
			{
				return load_qualifier( text, result );
			}
			if ( operation != tcgen05_operation::mma )
			{
				return false;
			}
			if ( text == "sp" )
			{
				return flag_once( result.sparse );
			}
			if ( text == "ws" )
			{
				return flag_once( result.weight_stationary );
			}
			if ( const auto kind = find_name( text, kind_names ) )
			{
				return assign_once( result.kind, *kind );
			}
			if ( text == "block_scale" )
			{
				return flag_once( result.block_scale );
			}
			if ( const auto scale = find_name( text, scale_names ) )
			{
				return assign_once( result.scale, *scale );
			}
			if ( text == "decompress::lut::b" )
			{
				return flag_once( result.decompress );
			}
			if ( text == "ashift" )
			{
				return flag_once( result.ashift );
			}
			return collector( text, result );
		}

		bool vector( context& input, tcgen05_instruction& value )
		{
			const auto start = input.current().span;
			auto& list = value.vectors.emplace_back();
			if ( !input.advance() )
			{
				return false;
			}
			for ( ;; )
			{
				if ( !input.reg( list.registers.emplace_back() ) )
				{
					return false;
				}
				if ( input.current().kind != token_kind::comma )
				{
					break;
				}
				if ( !input.advance() )
				{
					return false;
				}
			}
			const auto& close = input.current();
			if ( close.kind != token_kind::right_brace )
			{
				return input.fail( close.span, "expected '}'" );
			}
			list.span = {
			    start.offset, close.span.offset + close.span.length - start.offset };
			return input.advance();
		}

		// Only the alloc destination and commit mbarrier use ordinary memory
		// rather than Tensor Memory for the first bracketed operand.
		memory_space address_space( const tcgen05_instruction& value )
		{
			const auto operation = value.qualifiers.operation;
			if ( value.addresses.empty()
			    && ( operation == tcgen05_operation::alloc
			        || operation == tcgen05_operation::commit )
			    && value.qualifiers.space != tcgen05_space::generic )
			{
				return memory_space::shared;
			}
			return memory_space::generic;
		}

		bool item( context& input, tcgen05_instruction& value )
		{
			switch ( input.current().kind )
			{
			case token_kind::left_bracket:
			{
				const auto space = address_space( value );
				value.layout.push_back( tcgen05_item::address );
				return input.address( value.addresses.emplace_back(), space );
			}
			case token_kind::left_brace:
				value.layout.push_back( tcgen05_item::vector );
				return vector( input, value );
			default:
				value.layout.push_back( tcgen05_item::scalar );
				return input.source( value.scalars.emplace_back() );
			}
		}

		bool decode_operands( context& input, tcgen05_instruction& value )
		{
			const auto start = input.current().span.offset;
			if ( input.current().kind == token_kind::semicolon )
			{
				value.operands_span = { start, 0 };
				return true;
			}
			if ( !item( input, value ) )
			{
				return false;
			}
			while ( input.current().kind == token_kind::comma )
			{
				if ( !input.advance() || !item( input, value ) )
				{
					return false;
				}
			}
			value.operands_span = { start, input.current().span.offset - start };
			return true;
		}
	}

	bool decode_tcgen05( mnemonic& modifiers, context& input, instruction_operation& result )
	{
		tcgen05_instruction value{};
		auto& qualifiers = value.qualifiers;
		if ( modifiers.empty() )
		{
			return modifiers.missing( "tcgen05 operation" );
		}
		const auto operation = find_name( modifiers.modifier().text, operation_names );
		if ( !operation )
		{
			return modifiers.required( "tcgen05 operation" );
		}
		qualifiers.operation = *operation;
		const auto first = modifiers.modifier().span;
		auto end = first.offset + first.length;
		for ( auto rest = modifiers; !rest.empty(); rest.consume( rest.modifier().text ) )
		{
			end = rest.modifier().span.offset + rest.modifier().span.length;
		}
		value.modifier_span = { first.offset, end - first.offset };
		modifiers.consume( modifiers.modifier().text );
		while ( !modifiers.empty() )
		{
			const auto text = modifiers.modifier().text;
			if ( !classify( text, qualifiers ) )
			{
				return modifiers.unsupported();
			}
			modifiers.consume( text );
		}
		if ( !decode_operands( input, value ) )
		{
			return false;
		}
		result = std::move( value );
		return true;
	}
}
