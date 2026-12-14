#include "families.hh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		using field_pair = std::pair<std::uint64_t, std::uint64_t>;

		struct mask_immediate
		{
			std::string_view text;
			std::optional<std::uint64_t> start;
			std::uint64_t size{};
		};

		enum class permute : std::uint8_t
		{
			generic,
			f4e,
			b4e,
			rc8,
			ecl,
			ecr,
			rc16,
		};

		// ISA 9.7.10.7 mode table: source byte for {d.b3, d.b2, d.b1, d.b0} per c[1:0].
		constexpr std::array<std::array<std::array<unsigned, 4>, 4>, 6> permute_modes{ {
		    { { { 3, 2, 1, 0 }, { 4, 3, 2, 1 }, { 5, 4, 3, 2 }, { 6, 5, 4, 3 } } },
		    { { { 5, 6, 7, 0 }, { 6, 7, 0, 1 }, { 7, 0, 1, 2 }, { 0, 1, 2, 3 } } },
		    { { { 0, 0, 0, 0 }, { 1, 1, 1, 1 }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 } } },
		    { { { 3, 2, 1, 0 }, { 3, 2, 1, 1 }, { 3, 2, 2, 2 }, { 3, 3, 3, 3 } } },
		    { { { 0, 0, 0, 0 }, { 1, 1, 1, 0 }, { 2, 2, 1, 0 }, { 3, 2, 1, 0 } } },
		    { { { 1, 0, 1, 0 }, { 3, 2, 3, 2 }, { 1, 0, 1, 0 }, { 3, 2, 3, 2 } } },
		} };

		constexpr std::array<std::string_view, 7> permute_names{
		    "", ".f4e", ".b4e", ".rc8", ".ecl", ".ecr", ".rc16" };

		std::uint64_t bit( std::uint64_t value, unsigned index )
		{
			return ( value >> index ) & 1u;
		}

		std::vector<input> with_guards( std::span<const input> tuples )
		{
			std::vector<input> result;
			result.reserve( tuples.size() * 2 );
			for ( const auto& tuple : tuples )
			{
				result.push_back( { tuple.a, tuple.b, tuple.c, 0 } );
				result.push_back( { tuple.a, tuple.b, tuple.c, 1 } );
			}
			return result;
		}

		std::vector<std::uint64_t> pattern_values( unsigned bits )
		{
			auto values = boundary_values( bits, bits );
			for ( const std::uint64_t value :
			    { 2ull, 3ull, 0x80ull, 0x0123456789abcdefull, 0xfedcba9876543210ull,
			        0x5555555555555555ull, 0x00000000ffffffffull, 0xffffffff00000000ull,
			        0x0000000100000000ull, 0x00f0000000000f00ull, 0x7ffffffffffffffeull,
			        0xffffffff7fffffffull, 0x8000000000000001ull, 0x0000000080000000ull,
			        0x00000000fffffffeull } )
			{
				values.push_back( value );
			}
			values.push_back( std::uint64_t{ 1 } << ( bits / 2 ) );
			values.push_back( ( std::uint64_t{ 1 } << ( bits / 2 ) ) - 1 );
			std::ranges::sort( values );
			const auto [ first, last ] = std::ranges::unique( values );
			values.erase( first, last );
			return values;
		}

		std::vector<input> unary_inputs( unsigned bits )
		{
			std::vector<input> tuples;
			for ( const auto value : pattern_values( bits ) )
			{
				tuples.push_back( { value, 0, 0, 0 } );
			}
			return with_guards( tuples );
		}

		std::uint64_t population_count( const form& item, const input& values, std::size_t )
		{
			auto a = values.a & mask( item.type.bits );
			std::uint64_t d = 0;
			while ( a != 0 )
			{
				if ( ( a & 1u ) != 0 )
				{
					++d;
				}
				a >>= 1;
			}
			return d;
		}

		std::uint64_t leading_zeros( const form& item, const input& values, std::size_t )
		{
			const unsigned bits = item.type.bits;
			auto a = values.a & mask( bits );
			const auto top = std::uint64_t{ 1 } << ( bits - 1 );
			std::uint64_t d = 0;
			while ( d < bits && ( a & top ) == 0 )
			{
				++d;
				a = ( a << 1 ) & mask( bits );
			}
			return d;
		}

		std::uint64_t find_most_significant(
		    const form& item, std::uint64_t a, bool shift_amount )
		{
			const unsigned msb = item.type.bits - 1;
			a &= mask( item.type.bits );
			if ( item.type.is_signed && bit( a, msb ) != 0 )
			{
				a = ~a & mask( item.type.bits );
			}
			std::uint64_t d = 0xffffffffu;
			for ( int index = static_cast<int>( msb ); index >= 0; --index )
			{
				if ( bit( a, static_cast<unsigned>( index ) ) != 0 )
				{
					d = static_cast<std::uint64_t>( index );
					break;
				}
			}
			if ( shift_amount && d != 0xffffffffu )
			{
				d = msb - d;
			}
			return d;
		}

		std::uint64_t reverse( const form& item, const input& values, std::size_t )
		{
			const unsigned msb = item.type.bits - 1;
			std::uint64_t d = 0;
			for ( unsigned index = 0; index <= msb; ++index )
			{
				d |= bit( values.a, msb - index ) << index;
			}
			return d;
		}

		std::uint64_t logical_not( const form& item, const input& values, std::size_t )
		{
			return ( values.a & mask( item.type.bits ) ) == 0 ? 1 : 0;
		}

		// ISA 9.7.1.20-21 defines positions and lengths 0..255. Observed on sm_80 JIT and
		// sm_120: 32-bit forms read the low 8 bits, 64-bit forms the whole 32-bit operand.
		std::uint64_t field_operand( const form& item, std::uint64_t value )
		{
			return value & ( item.type.bits == 64 ? 0xffffffffu : 0xffu );
		}

		std::uint64_t extract(
		    const form& item, std::uint64_t a, std::uint64_t b, std::uint64_t c )
		{
			const std::uint64_t msb = item.type.bits - 1;
			const auto pos = field_operand( item, b );
			const auto len = field_operand( item, c );
			const std::uint64_t sbit = !item.type.is_signed || len == 0
			    ? 0
			    : bit( a, static_cast<unsigned>( std::min( pos + len - 1, msb ) ) );
			std::uint64_t d = 0;
			for ( unsigned index = 0; index <= msb; ++index )
			{
				d |= ( index < len && pos + index <= msb
				             ? bit( a, static_cast<unsigned>( pos + index ) )
				             : sbit )
				    << index;
			}
			return d;
		}

		std::uint64_t insert( const form& item, std::uint64_t a, std::uint64_t b,
		    std::uint64_t c, std::uint64_t d )
		{
			const std::uint64_t msb = item.type.bits - 1;
			const auto pos = field_operand( item, c );
			const auto len = field_operand( item, d );
			auto f = b & mask( item.type.bits );
			for ( std::uint64_t index = 0; index < len && pos + index <= msb; ++index )
			{
				f = ( f & ~( std::uint64_t{ 1 } << ( pos + index ) ) )
				    | ( bit( a, static_cast<unsigned>( index ) )
				        << ( pos + index ) );
			}
			return f;
		}

		std::uint64_t byte_permute(
		    permute mode, std::uint64_t a, std::uint64_t b, std::uint64_t c )
		{
			const auto source = ( ( b & 0xffffffffu ) << 32 ) | ( a & 0xffffffffu );
			std::uint64_t d = 0;
			for ( unsigned index = 0; index < 4; ++index )
			{
				std::uint64_t value;
				if ( mode == permute::generic )
				{
					const auto control = static_cast<unsigned>(
					    ( c >> ( 4 * index ) ) & 0xfu );
					value = ( source >> ( 8 * ( control & 7u ) ) ) & 0xffu;
					if ( ( control & 8u ) != 0 )
					{
						value = ( value & 0x80u ) != 0 ? 0xffu : 0;
					}
				}
				else
				{
					const auto& row
					    = permute_modes[ static_cast<unsigned>( mode ) - 1 ]
					                   [ c & 3u ];
					value = ( source >> ( 8 * row[ 3 - index ] ) ) & 0xffu;
				}
				d |= value << ( 8 * index );
			}
			return d;
		}

		std::uint64_t find_nth(
		    std::uint64_t mask_value, std::uint64_t base, std::uint64_t offset )
		{
			const auto signed_offset
			    = static_cast<std::int32_t>( offset & 0xffffffffu );
			const auto start = static_cast<std::int64_t>( base & 0xffffffffu );
			std::uint64_t d = 0xffffffffu;
			if ( signed_offset == std::numeric_limits<std::int32_t>::min() )
			{
				// |offset| is not representable; sm_80 JIT, sm_120 and __fns all return 0.
				return 0;
			}
			if ( signed_offset == 0 )
			{
				if ( bit( mask_value, static_cast<unsigned>( start ) ) != 0 )
				{
					d = static_cast<std::uint64_t>( start );
				}
				return d;
			}
			auto count
			    = ( signed_offset > 0 ? static_cast<std::int64_t>( signed_offset )
			                          : -static_cast<std::int64_t>( signed_offset ) )
			    - 1;
			const std::int64_t increment = signed_offset > 0 ? 1 : -1;
			for ( auto pos = start; pos >= 0 && pos < 32; pos += increment )
			{
				if ( bit( mask_value, static_cast<unsigned>( pos ) ) != 0 )
				{
					if ( count == 0 )
					{
						d = static_cast<std::uint64_t>( pos );
						break;
					}
					--count;
				}
			}
			return d;
		}

		std::uint64_t sign_zero_extend(
		    bool clamp, bool sign, std::uint64_t a, std::uint64_t b )
		{
			a &= 0xffffffffu;
			b &= 0xffffffffu;
			const auto b1 = static_cast<unsigned>( b & 0x1fu );
			const bool too_large = b >= 32 && clamp;
			const std::uint64_t field_mask
			    = too_large ? 0 : ( 0xffffffffull << b1 ) & 0xffffffffu;
			const auto sign_pos = ( b1 - 1 ) & 0x1fu;
			const bool sign_bit
			    = b1 == 0 || too_large || !sign ? false : bit( a, sign_pos ) != 0;
			return ( a & ~field_mask ) | ( sign_bit ? field_mask : 0 );
		}

		std::uint64_t bit_mask( bool clamp, std::uint64_t a, std::uint64_t b )
		{
			a &= 0xffffffffu;
			b &= 0xffffffffu;
			const auto a1 = static_cast<unsigned>( a & 0x1fu );
			auto mask0 = ( 0xffffffffull << a1 ) & 0xffffffffu;
			const auto b1 = static_cast<unsigned>( b & 0x1fu );
			const auto sum = a1 + b1;
			auto mask1 = ( 0xffffffffull << sum ) & 0xffffffffu;
			const bool sum_overflow = sum >= 32;
			bool position_overflow = false;
			bool width_overflow = false;
			if ( clamp )
			{
				if ( a >= 32 )
				{
					position_overflow = true;
					mask0 = 0;
				}
				if ( b >= 32 )
				{
					width_overflow = true;
				}
			}
			if ( sum_overflow || position_overflow || width_overflow )
			{
				mask1 = 0;
			}
			else if ( b1 == 0 )
			{
				mask1 = 0xffffffffu;
			}
			return mask0 & ~mask1 & 0xffffffffu;
		}

		void write_extract_body( const form& item, std::ostream& out )
		{
			out << "\tcvt.u32.u64 %pos, %raw_b;\n\tcvt.u32.u64 %len, %raw_c;\n";
			write_standard_body( item, out );
		}

		void write_insert_body( const form& item, std::ostream& out )
		{
			out << "\tcvt.u32.u64 %pos, %raw_c;\n\tshr.b64 %value, %raw_c, 32;\n"
			    << "\tcvt.u32.u64 %len, %value;\n";
			write_standard_body( item, out );
		}

		void write_typed_find_body( const form& item, std::ostream& out )
		{
			out << "\tcvt.u32.u64 %base, %raw_b;\n\tcvt.s32.u64 %shift, %raw_c;\n";
			write_standard_body( item, out );
		}

		std::vector<input> field_inputs( unsigned bits, bool packed )
		{
			const auto values = pattern_values( bits );
			const std::array<std::uint64_t, 9> positions{
			    0, 1, 7, bits - 1, bits, 255, 256, 0x1ff, 0xffffff00u + bits - 2 };
			const std::array<std::uint64_t, 10> lengths{
			    0, 1, 8, bits - 1, bits, bits + 1, 255, 256, 0x108, 0xffffffffu };
			std::vector<input> tuples;
			for ( const auto position : positions )
			{
				for ( const auto length : lengths )
				{
					for ( unsigned pass = 0; pass < 2; ++pass )
					{
						const auto index = tuples.size();
						const auto a = values[ index % values.size() ];
						const auto b
						    = values[ ( index * 7 + 3 ) % values.size() ];
						if ( packed )
						{
							tuples.push_back( { a, b,
							    position | ( length << 32 ), 0 } );
						}
						else
						{
							tuples.push_back(
							    { a, position, length, 0 } );
						}
					}
				}
			}
			return with_guards( tuples );
		}

		std::vector<input> permute_inputs( bool generic )
		{
			constexpr std::array<std::pair<std::uint64_t, std::uint64_t>, 4> data{ {
			    { 0x8f7f0180u, 0xff00fe7eu },
			    { 0x03020100u, 0x07060504u },
			    { 0xffffffff80ff7f01ull, 0x12345678deadbeefull },
			    { 0x00000000u, 0x80808080u },
			} };
			std::vector<std::uint64_t> selectors;
			if ( generic )
			{
				selectors = { 0x0000, 0x3210, 0x7654, 0x0123, 0x4567, 0x4444,
				    0x8888, 0xfedc, 0xba98, 0x89ab, 0xffff, 0x7f3b, 0xc4a1, 0x5d6e,
				    0xffff3210u, 0x12345678u };
			}
			else
			{
				selectors = { 0, 1, 2, 3, 4, 5, 6, 7, 0xfffffffcu, 0xfffffffdu,
				    0xfffffffeu, 0xffffffffu, 0x12345678u, 0x80000001u };
			}
			std::vector<input> tuples;
			for ( const auto selector : selectors )
			{
				for ( const auto& [ low, high ] : data )
				{
					tuples.push_back( { low, high, selector, 0 } );
				}
			}
			return with_guards( tuples );
		}

		std::vector<input> find_inputs()
		{
			constexpr std::array<std::uint64_t, 6> masks{ 0, 0xffffffffu, 0xaaaaaaaau,
			    0x80000001u, 0x00010000u, 0xffffffff0f0f0f0full };
			constexpr std::array<std::uint64_t, 6> bases{
			    0, 1, 2, 15, 30, 0xffffffff0000001full };
			constexpr std::array<std::uint64_t, 16> offsets{ 0, 1, 0xffffffffu, 2,
			    0xfffffffeu, 5, 0xfffffffbu, 16, 31, 0xffffffe1u, 32, 0xffffffe0u, 33,
			    0x7fffffffu, 0x80000000u, 0xffffffff00000003ull };
			std::vector<input> tuples;
			for ( const auto offset : offsets )
			{
				for ( const auto base : bases )
				{
					const auto index = tuples.size();
					tuples.push_back(
					    { masks[ index % masks.size() ], base, offset, 0 } );
					tuples.push_back( { masks[ ( index + 3 ) % masks.size() ],
					    base, offset, 0 } );
				}
			}
			return with_guards( tuples );
		}

		std::vector<input> extend_inputs()
		{
			constexpr std::array<std::uint64_t, 8> values{ 0, 0xffffffffu, 0x80000000u,
			    0x7fffffffu, 0x000000a5u, 0x00008001u, 0x12345678u,
			    0xfedcba9876543210ull };
			constexpr std::array<std::uint64_t, 16> sizes{ 0, 1, 2, 7, 8, 15, 16, 31,
			    32, 33, 37, 63, 64, 255, 0x80000000u, 0xffffffffu };
			std::vector<input> tuples;
			for ( const auto size : sizes )
			{
				for ( const auto value : values )
				{
					tuples.push_back( { value, size, 0, 0 } );
				}
			}
			return with_guards( tuples );
		}

		std::vector<input> mask_inputs()
		{
			constexpr std::array<std::uint64_t, 10> positions{
			    0, 1, 4, 16, 31, 32, 33, 63, 0xffffffffu, 0x80000005u };
			constexpr std::array<std::uint64_t, 11> sizes{
			    0, 1, 2, 5, 16, 31, 32, 33, 64, 0xffffffffu, 0x80000003u };
			std::vector<input> tuples;
			for ( const auto position : positions )
			{
				for ( const auto size : sizes )
				{
					tuples.push_back( { position, size, 0, 0 } );
				}
			}
			return with_guards( tuples );
		}

		void append_unary_forms( std::vector<form>& result )
		{
			for ( const unsigned bits : { 32u, 64u } )
			{
				const auto t = make_scalar( 'b', bits );
				for ( const auto& [ name, compute, result_bits ] :
				    std::array{ std::tuple{ "popc", population_count, 32u },
				        std::tuple{ "clz", leading_zeros, 32u },
				        std::tuple{ "brev", reverse, bits } } )
				{
					auto& item = result.emplace_back(
					    make_form( std::string( name ) + "." + t.name, t,
					        "%d, %a", result_bits ) );
					item.boundaries = unary_inputs( bits );
					item.reference = lane_reference( compute );
				}
			}
			for ( const char kind : { 'u', 's' } )
			{
				for ( const unsigned bits : { 32u, 64u } )
				{
					const auto t = make_scalar( kind, bits );
					for ( const bool shift_amount : { false, true } )
					{
						auto& item = result.emplace_back( make_form(
						    ( shift_amount ? "bfind.shiftamt." : "bfind." )
						        + t.name,
						    t, "%d, %a", 32 ) );
						item.boundaries = unary_inputs( bits );
						item.reference = lane_reference(
						    [ shift_amount ]( const form& found,
						        const input& values,
						        std::size_t ) -> std::uint64_t
						    {
							    return find_most_significant(
							        found, values.a, shift_amount );
						    } );
					}
				}
			}
			for ( const unsigned bits : { 16u, 32u, 64u } )
			{
				const auto t = make_scalar( 'b', bits );
				auto& item = result.emplace_back(
				    make_form( "cnot." + t.name, t, "%d, %a" ) );
				item.boundaries = unary_inputs( bits );
				item.reference = lane_reference( logical_not );
			}
		}

		void append_field_forms( std::vector<form>& result )
		{
			for ( const char kind : { 'u', 's' } )
			{
				for ( const unsigned bits : { 32u, 64u } )
				{
					const auto t = make_scalar( kind, bits );
					auto& item = result.emplace_back(
					    make_form( "bfe." + t.name, t, "%d, %a, %pos, %len" ) );
					item.declarations = "\t.reg .b32 %pos, %len;\n";
					item.boundaries = field_inputs( bits, false );
					item.body = write_extract_body;
					item.reference = lane_reference(
					    []( const form& extracted, const input& values,
					        std::size_t )
					    {
						    return extract(
						        extracted, values.a, values.b, values.c );
					    } );
					for ( const auto& [ position, length ] :
					    std::array<field_pair, 3>{
					        { { 4, 8 }, { bits - 3, 255 }, { 255, 1 } } } )
					{
						auto& immediate = result.emplace_back(
						    make_form( "bfe." + t.name, t,
						        "%d, %a, " + std::to_string( position )
						            + ", " + std::to_string( length ) ) );
						immediate.boundaries = unary_inputs( bits );
						immediate.reference = lane_reference(
						    [ position, length ]( const form& extracted,
						        const input& values, std::size_t )
						    {
							    return extract( extracted, values.a,
							        position, length );
						    } );
					}
				}
			}
			for ( const unsigned bits : { 32u, 64u } )
			{
				const auto t = make_scalar( 'b', bits );
				auto& item = result.emplace_back(
				    make_form( "bfi." + t.name, t, "%d, %a, %b, %pos, %len" ) );
				item.declarations = "\t.reg .b32 %pos, %len;\n";
				item.boundaries = field_inputs( bits, true );
				item.body = write_insert_body;
				item.reference = lane_reference(
				    []( const form& inserted, const input& values, std::size_t )
				    {
					    return insert( inserted, values.a, values.b,
					        values.c & 0xffffffffu, values.c >> 32 );
				    } );
				for ( const auto& [ position, length ] : std::array<field_pair, 3>{
				          { { 8, 4 }, { bits - 3, 255 }, { 255, 255 } } } )
				{
					auto& immediate
					    = result.emplace_back( make_form( "bfi." + t.name, t,
					        "%d, %a, %b, " + std::to_string( position ) + ", "
					            + std::to_string( length ) ) );
					immediate.boundaries = field_inputs( bits, true );
					immediate.reference = lane_reference(
					    [ position, length ]( const form& inserted,
					        const input& values, std::size_t )
					    {
						    return insert( inserted, values.a, values.b,
						        position, length );
					    } );
				}
			}
		}

		void append_permute_forms( std::vector<form>& result )
		{
			const auto t = make_scalar( 'b', 32 );
			for ( unsigned index = 0; index < permute_names.size(); ++index )
			{
				const auto mode = static_cast<permute>( index );
				const auto spelling
				    = "prmt.b32" + std::string( permute_names[ index ] );
				auto& item = result.emplace_back(
				    make_form( spelling, t, "%d, %a, %b, %c" ) );
				item.boundaries = permute_inputs( mode == permute::generic );
				item.reference = lane_reference(
				    [ mode ]( const form&, const input& values, std::size_t )
				    {
					    return byte_permute(
					        mode, values.a, values.b, values.c );
				    } );
				const auto immediates = mode == permute::generic
				    ? std::vector<std::uint64_t>{ 0x3210, 0x1076, 0x8b3d,
				          0xfffff0e5u }
				    : std::vector<std::uint64_t>{ 1, 6 };
				for ( const auto selector : immediates )
				{
					auto& immediate = result.emplace_back( make_form( spelling,
					    t, "%d, %a, %b, " + std::to_string( selector ) ) );
					immediate.boundaries = permute_inputs( true );
					immediate.reference = lane_reference(
					    [ mode, selector ](
					        const form&, const input& values, std::size_t )
					    {
						    return byte_permute(
						        mode, values.a, values.b, selector );
					    } );
				}
			}
		}

		void append_find_forms( std::vector<form>& result )
		{
			const auto t = make_scalar( 'b', 32 );
			const auto reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return find_nth( values.a, values.b, values.c ); } );
			auto& item
			    = result.emplace_back( make_form( "fns.b32", t, "%d, %a, %b, %c" ) );
			item.boundaries = find_inputs();
			item.reference = reference;
			auto& typed = result.emplace_back(
			    make_form( "fns.b32", t, "%d, %a, %base, %shift" ) );
			typed.declarations = "\t.reg .u32 %base;\n\t.reg .s32 %shift;\n";
			typed.boundaries = find_inputs();
			typed.body = write_typed_find_body;
			typed.reference = reference;
			for ( const auto& [ text, offset ] : std::array{ std::pair{ "0", 0ull },
			          std::pair{ "1", 1ull }, std::pair{ "-1", 0xffffffffull },
			          std::pair{ "40", 40ull }, std::pair{ "-40", 0xffffffd8ull },
			          std::pair{ "2147483647", 0x7fffffffull },
			          std::pair{ "-2147483648", 0x80000000ull } } )
			{
				auto& immediate = result.emplace_back( make_form(
				    "fns.b32", t, "%d, %a, %b, " + std::string( text ) ) );
				immediate.boundaries = find_inputs();
				immediate.reference = lane_reference(
				    [ offset ]( const form&, const input& values, std::size_t )
				    { return find_nth( values.a, values.b, offset ); } );
			}
			auto& example = result.emplace_back(
			    make_form( "fns.b32", t, "%d, 0xaaaaaaaa, 2, -1" ) );
			example.boundaries = with_guards( std::array{ input{} } );
			example.reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return find_nth( 0xaaaaaaaau, 2, 0xffffffffu ); } );
		}

		void append_extend_forms( std::vector<form>& result )
		{
			for ( const bool clamp : { true, false } )
			{
				const std::string mode = clamp ? "clamp" : "wrap";
				for ( const char kind : { 'u', 's' } )
				{
					const auto t = make_scalar( kind, 32 );
					const auto spelling = "szext." + mode + "." + t.name;
					auto& item = result.emplace_back(
					    make_form( spelling, t, "%d, %a, %b" ) );
					item.boundaries = extend_inputs();
					item.reference = lane_reference(
					    [ clamp ]( const form& extended, const input& values,
					        std::size_t )
					    {
						    return sign_zero_extend( clamp,
						        extended.type.is_signed, values.a,
						        values.b );
					    } );
					for ( const std::uint64_t size : { 8ull, 32ull, 40ull } )
					{
						auto& immediate
						    = result.emplace_back( make_form( spelling, t,
						        "%d, %a, " + std::to_string( size ) ) );
						immediate.boundaries = extend_inputs();
						immediate.reference = lane_reference(
						    [ clamp, size ]( const form& extended,
						        const input& values, std::size_t )
						    {
							    return sign_zero_extend( clamp,
							        extended.type.is_signed, values.a,
							        size );
						    } );
					}
				}
				const auto t = make_scalar( 'b', 32 );
				const auto spelling = "bmsk." + mode + ".b32";
				auto& item
				    = result.emplace_back( make_form( spelling, t, "%d, %a, %b" ) );
				item.boundaries = mask_inputs();
				item.reference = lane_reference(
				    [ clamp ]( const form&, const input& values, std::size_t )
				    { return bit_mask( clamp, values.a, values.b ); } );
				for ( const auto& [ text, start, size ] :
				    std::array<mask_immediate, 2>{ { { "%d, 1, 2", 1, 2 },
				        { "%d, %a, 32", std::nullopt, 32 } } } )
				{
					auto& immediate
					    = result.emplace_back( make_form( spelling, t, text ) );
					immediate.boundaries = mask_inputs();
					immediate.reference = lane_reference(
					    [ clamp, start, size ](
					        const form&, const input& values, std::size_t )
					    {
						    return bit_mask(
						        clamp, start.value_or( values.a ), size );
					    } );
				}
			}
			const auto t = make_scalar( 'u', 32 );
			auto& example = result.emplace_back(
			    make_form( "szext.wrap.u32", t, "%d, 0xffffffff, 0" ) );
			example.boundaries = with_guards( std::array{ input{} } );
			example.reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return sign_zero_extend( false, false, 0xffffffffu, 0 ); } );
		}
	}

	std::vector<form> bits_forms()
	{
		std::vector<form> result;
		append_unary_forms( result );
		append_field_forms( result );
		append_permute_forms( result );
		append_find_forms( result );
		append_extend_forms( result );
		return result;
	}
}
