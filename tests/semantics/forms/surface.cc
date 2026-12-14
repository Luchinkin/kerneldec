#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Match element and access sizes: unaligned and mixed-size accesses are undefined.
// Layer indices and `.trap` coordinates stay in bounds. Only atomic, commutative
// reductions may collide, even after clamping.
//
// On sm_120, `.clamp` selects the nearest element and `.zero` returns zero or drops
// the store. Narrow loads zero-extend; stores take the low bits. sust.p and sured.p
// address elements, not bytes. sust.p saturates integers to the channel format;
// sured.p uses signed min/max only for SINT surfaces.
namespace kerneldec::semantics
{
	namespace
	{
		enum class geometry : std::uint8_t
		{
			d1,
			d2,
			d3,
			a1d,
			a2d,
		};

		constexpr std::array<std::string_view, 5> geometry_names{
		    ".1d", ".2d", ".3d", ".a1d", ".a2d" };
		constexpr std::array<std::string_view, 3> clamp_names{ ".trap", ".clamp", ".zero" };
		constexpr std::array<std::string_view, 5> reduce_names{
		    ".add", ".min", ".max", ".and", ".or" };
		constexpr std::array<std::uint64_t, 4> multipliers{
		    1, 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull };
		constexpr std::array<std::uint64_t, 4> sentinels{ 0x0123456789abcdefull,
		    0xfedcba9876543210ull, 0xa5a5a5a55a5a5a5aull, 0x3c3c3c3cc3c3c3c3ull };

		// `access`: 'b' unformatted suld/sust, 'p' formatted sust.p, 'r' sured.b, 'q'
		// sured.p. `bits` is the data size of one element (sust.p: one channel), `format`
		// the channel kind of the surface ('u', 's', 'f') and `data` the sured `.ctype`
		// kind ('u', 's', 'b').
		struct access_shape
		{
			geometry kind{};
			unsigned bits{};
			unsigned count{};
			unsigned clamp{};
			unsigned register_bits{};
			char access = 'b';
			std::string_view cache;
			char format = 'u';
			unsigned reduce{};
			char data = 'u';
		};

		[[nodiscard]] bool is_array( geometry kind )
		{
			return kind == geometry::a1d || kind == geometry::a2d;
		}

		[[nodiscard]] bool is_reduction( const access_shape& shape )
		{
			return shape.access == 'r' || shape.access == 'q';
		}

		[[nodiscard]] bool sample_addressed( const access_shape& shape )
		{
			return shape.access == 'p' || shape.access == 'q';
		}

		[[nodiscard]] unsigned element_bytes( const access_shape& shape )
		{
			return shape.bits / 8 * shape.count;
		}

		[[nodiscard]] resource surface_for( const access_shape& shape )
		{
			resource object;
			object.kind = resource_kind::surface;
			object.channel_kind = shape.format;
			if ( shape.access == 'p' )
			{
				object.channel_bits = shape.bits;
				object.channels = shape.count;
			}
			else
			{
				object.channel_bits = shape.bits == 64 ? 32 : shape.bits;
				object.channels = shape.bits == 64 ? shape.count * 2 : shape.count;
			}
			switch ( shape.kind )
			{
			case geometry::d1:
				object.width = 400;
				break;
			case geometry::d2:
				object.width = 32;
				object.height = 13;
				break;
			case geometry::d3:
				object.width = 16;
				object.height = 8;
				object.depth = 6;
				break;
			case geometry::a1d:
				object.width = 128;
				object.depth = 4;
				object.layered = true;
				break;
			case geometry::a2d:
				object.width = 16;
				object.height = 8;
				object.depth = 4;
				object.layered = true;
				break;
			}
			if ( is_reduction( shape ) )
			{
				// Small surfaces so that reductions collide.
				object.width = std::min( object.width, 12u );
			}
			return object;
		}

		// Element coordinates (x, y, z-or-layer) of a coordinate tuple; x may be out of range.
		struct tuple
		{
			std::int64_t x{};
			std::int64_t y{};
			std::int64_t z{};
		};

		[[nodiscard]] std::array<unsigned, 3> extent_of( const resource& object )
		{
			return { object.width, std::max( 1u, object.height ),
			    std::max( 1u, object.depth ) };
		}

		// std::nullopt represents an out-of-bounds `.zero` access.
		[[nodiscard]] std::optional<std::array<unsigned, 3>> target(
		    const resource& object, const tuple& where, unsigned clamp )
		{
			const auto extent = extent_of( object );
			const std::array<std::int64_t, 3> position{ where.x, where.y, where.z };
			std::array<unsigned, 3> result{};
			for ( std::size_t axis = 0; axis < 3; ++axis )
			{
				const auto size = static_cast<std::int64_t>( extent[ axis ] );
				if ( ( position[ axis ] < 0 || position[ axis ] >= size )
				    && clamp == 2 )
				{
					return std::nullopt;
				}
				result[ axis ] = static_cast<unsigned>(
				    std::clamp<std::int64_t>( position[ axis ], 0, size - 1 ) );
			}
			return result;
		}

		[[nodiscard]] std::size_t element_offset(
		    const resource& object, const std::array<unsigned, 3>& element, unsigned bytes )
		{
			const auto extent = extent_of( object );
			return ( ( std::size_t{ element[ 2 ] } * extent[ 1 ] + element[ 1 ] )
			               * extent[ 0 ]
			           + element[ 0 ] )
			    * bytes;
		}

		[[nodiscard]] std::vector<tuple> tuples(
		    const access_shape& shape, const resource& object, bool store )
		{
			const auto extent = extent_of( object );
			const bool plane = object.height != 0;
			const auto layers = object.layered ? object.depth : 1u;
			const bool repeat = is_reduction( shape );
			std::vector<tuple> result;
			result.reserve( store ? thread_count : thread_count / 2 );
			std::vector<std::uint8_t> occupied(
			    repeat ? 0 : extent[ 0 ] * extent[ 1 ] * extent[ 2 ] );
			const auto claim = [ & ]( const std::array<unsigned, 3>& element )
			{
				return !std::exchange(
				    occupied[ element_offset( object, element, 1 ) ],
				    std::uint8_t{ 1 } );
			};
			std::uint64_t state = 0x243f6a8885a308d3ull ^ ( shape.bits << 8 )
			    ^ shape.count ^ ( static_cast<std::uint64_t>( shape.kind ) << 16 )
			    ^ ( shape.clamp << 24 );
			const auto next = [ & ]
			{
				state = state * 6364136223846793005ull + 1442695040888963407ull;
				return static_cast<unsigned>( state >> 33 );
			};
			if ( shape.clamp != 0 )
			{
				for ( unsigned attempt = 0; attempt < 400 && result.size() < 32;
				    ++attempt )
				{
					const auto word = next();
					tuple where{ static_cast<std::int64_t>(
					                 1 + word % ( extent[ 0 ] - 2 ) ),
					    plane ? static_cast<std::int64_t>(
					                1 + ( word >> 8 ) % ( extent[ 1 ] - 2 ) )
					          : 0,
					    static_cast<std::int64_t>(
					        ( word >> 16 ) % std::max( 1u, extent[ 2 ] ) ) };
					const auto distance
					    = static_cast<std::int64_t>( 1 + ( word >> 24 ) % 5 );
					if ( ( word & 3 ) < 2 || !plane )
					{
						where.x = ( word & 1 ) != 0
						    ? -distance
						    : static_cast<std::int64_t>( extent[ 0 ] )
						        + distance - 1;
					}
					else
					{
						where.y = ( word & 1 ) != 0
						    ? -distance
						    : static_cast<std::int64_t>( extent[ 1 ] )
						        + distance - 1;
					}
					if ( shape.clamp == 1 && !repeat
					    && !claim( *target( object, where, 1 ) ) )
					{
						continue;
					}
					result.push_back( where );
				}
			}
			while ( result.size() < thread_count / 2 )
			{
				const auto word = next();
				const tuple where{
				    static_cast<std::int64_t>( 1 + word % ( extent[ 0 ] - 2 ) ),
				    plane ? static_cast<std::int64_t>(
				                1 + ( word >> 8 ) % ( extent[ 1 ] - 2 ) )
				          : 0,
				    static_cast<std::int64_t>( object.layered
				            ? ( word >> 16 ) % layers
				            : shape.kind == geometry::d3
				            ? 1 + ( word >> 16 ) % ( extent[ 2 ] - 2 )
				            : 0 ) };
				const std::array<unsigned, 3> element{
				    static_cast<unsigned>( where.x ),
				    static_cast<unsigned>( where.y ),
				    static_cast<unsigned>( where.z ) };
				if ( !repeat && !claim( element ) )
				{
					continue;
				}
				result.push_back( where );
			}
			// Reusing a destination could hide a false guard behind an identical store.
			if ( store )
			{
				for ( unsigned index = 0; result.size() < thread_count; ++index )
				{
					if ( occupied[ index ] )
					{
						continue;
					}
					const auto row = index / extent[ 0 ];
					result.push_back( { index % extent[ 0 ], row % extent[ 1 ],
					    row / extent[ 1 ] } );
				}
			}
			return result;
		}

		// The x coordinate unit: bytes, or elements for sample addressing.
		[[nodiscard]] unsigned x_scale( const access_shape& shape )
		{
			return sample_addressed( shape ) ? 1 : element_bytes( shape );
		}

		// a = (word 0, word 1), b = (word 2, padding) with the PTX coordinate order (layer
		// first for arrays); c supplies the stored data.
		[[nodiscard]] std::vector<input> access_inputs(
		    const access_shape& shape, const resource& object, bool store = false )
		{
			std::vector<input> result;
			result.reserve( thread_count );
			std::uint64_t data = 0x6a09e667f3bcc908ull ^ shape.bits
			    ^ ( std::uint64_t{ shape.reduce } << 20 )
			    ^ ( std::uint64_t( shape.access ) << 28 );
			for ( const auto& where : tuples( shape, object, store ) )
			{
				const auto x
				    = static_cast<std::uint32_t>( where.x * x_scale( shape ) );
				std::array<std::uint32_t, 4> words{};
				switch ( shape.kind )
				{
				case geometry::d1:
					words = { x, 0, 0, 0 };
					break;
				case geometry::d2:
					words = { x, static_cast<std::uint32_t>( where.y ), 0, 0 };
					break;
				case geometry::d3:
					words = { x, static_cast<std::uint32_t>( where.y ),
					    static_cast<std::uint32_t>( where.z ), 0x7fffffffu };
					break;
				case geometry::a1d:
					words = { static_cast<std::uint32_t>( where.z ), x, 0, 0 };
					break;
				case geometry::a2d:
					words = { static_cast<std::uint32_t>( where.z ), x,
					    static_cast<std::uint32_t>( where.y ), 0x80000000u };
					break;
				}
				data = data * 6364136223846793005ull + 1442695040888963407ull;
				const input values{ words[ 0 ] | std::uint64_t{ words[ 1 ] } << 32,
				    words[ 2 ] | std::uint64_t{ words[ 3 ] } << 32, data,
				    result.size() % 2 };
				result.push_back( values );
				if ( !store )
				{
					result.push_back( { values.a, values.b, values.c, 1 } );
				}
			}
			return result;
		}

		[[nodiscard]] tuple decode( const access_shape& shape, const input& values )
		{
			const auto bytes = x_scale( shape );
			const auto word = [ & ]( unsigned index )
			{
				const auto source = index < 2 ? values.a : values.b;
				return static_cast<std::int32_t>( static_cast<std::uint32_t>(
				    source >> ( 32 * ( index % 2 ) ) ) );
			};
			const auto bytes_to_x = [ & ]( std::int32_t x )
			{
				return static_cast<std::int64_t>( x )
				    / static_cast<std::int64_t>( bytes );
			};
			switch ( shape.kind )
			{
			case geometry::d1:
				return { bytes_to_x( word( 0 ) ), 0, 0 };
			case geometry::d2:
				return { bytes_to_x( word( 0 ) ), word( 1 ), 0 };
			case geometry::d3:
				return { bytes_to_x( word( 0 ) ), word( 1 ), word( 2 ) };
			case geometry::a1d:
				return { bytes_to_x( word( 1 ) ), 0, word( 0 ) };
			case geometry::a2d:
				return { bytes_to_x( word( 1 ) ), word( 2 ), word( 0 ) };
			}
			return {};
		}

		// On sm_120, sust.p rounds `.f16` toward zero. NaNs retain their sign
		// and high payload bits, with a minimum payload of 1.
		[[nodiscard]] std::uint64_t half_toward_zero( std::uint32_t bits )
		{
			const std::uint32_t sign = ( bits >> 16 ) & 0x8000u;
			const auto exponent = static_cast<int>( ( bits >> 23 ) & 0xffu );
			const std::uint32_t mantissa = bits & 0x7fffffu;
			if ( exponent == 0xff )
			{
				return mantissa == 0
				    ? sign | 0x7c00u
				    : sign | 0x7c00u | std::max( mantissa >> 13, 1u );
			}
			const int power = exponent - 127;
			if ( exponent == 0 || power < -24 )
			{
				return sign;
			}
			if ( power > 15 )
			{
				return sign | 0x7bffu;
			}
			const std::uint32_t significand = mantissa | 0x800000u;
			const int shift = power >= -14 ? 13 : 13 + ( -14 - power );
			const auto quotient = significand >> shift;
			return sign
			    | ( power >= -14
			            ? ( static_cast<std::uint32_t>( power + 14 ) << 10 ) + quotient
			            : quotient );
		}

		// The 32-bit sust.p source value `index`: the window of c at bit 16 * index,
		// arithmetic-shifted right by 5 bits of c from bit 44 + 5 * index.
		[[nodiscard]] std::uint32_t formatted_source( const input& values, unsigned index )
		{
			const auto window = static_cast<std::int32_t>(
			    static_cast<std::uint32_t>( values.c >> ( 16 * index ) ) );
			const auto shift
			    = static_cast<int>( ( values.c >> ( 44 + 5 * index ) ) & 31 );
			return static_cast<std::uint32_t>( window >> shift );
		}

		[[nodiscard]] std::uint64_t format_channel(
		    const access_shape& shape, std::uint32_t value )
		{
			if ( shape.format == 'f' )
			{
				return shape.bits == 16 ? half_toward_zero( value ) : value;
			}
			if ( shape.format == 'u' )
			{
				return std::min<std::uint64_t>( value, mask( shape.bits ) );
			}
			const auto limit = static_cast<std::int64_t>( mask( shape.bits - 1 ) );
			return static_cast<std::uint64_t>( std::clamp<std::int64_t>(
			           static_cast<std::int32_t>( value ), -limit - 1, limit ) )
			    & mask( shape.bits );
		}

		[[nodiscard]] std::uint64_t stored_element(
		    const access_shape& shape, const input& values, unsigned index )
		{
			if ( shape.access == 'p' )
			{
				return format_channel( shape, formatted_source( values, index ) );
			}
			if ( shape.bits == 64 )
			{
				return index == 0 ? values.c : values.a ^ values.c;
			}
			return ( values.c >> ( 16 * index ) ) & mask( shape.bits );
		}

		[[nodiscard]] std::uint64_t reduce_element(
		    const access_shape& shape, std::uint64_t current, std::uint64_t value )
		{
			const auto bits = shape.bits;
			value &= mask( bits );
			const bool is_signed
			    = shape.access == 'q' ? shape.format == 's' : shape.data == 's';
			const auto ordered = [ & ]( std::uint64_t v )
			{
				return is_signed
				    ? static_cast<std::int64_t>( extend( v, bits, true ) )
				    : static_cast<std::int64_t>( v ^ ( std::uint64_t{ 1 } << 63 ) );
			};
			switch ( shape.reduce )
			{
			case 0:
				return ( current + value ) & mask( bits );
			case 1:
				return ordered( value ) < ordered( current ) ? value : current;
			case 2:
				return ordered( value ) > ordered( current ) ? value : current;
			case 3:
				return current & value;
			default:
				return current | value;
			}
		}

		[[nodiscard]] std::string coordinate_operand( geometry kind )
		{
			switch ( kind )
			{
			case geometry::d1:
				return "{%c0}";
			case geometry::d2:
			case geometry::a1d:
				return "{%c0, %c1}";
			default:
				return "{%c0, %c1, %c2, %c3}";
			}
		}

		[[nodiscard]] std::string data_operand( const access_shape& shape, char prefix )
		{
			if ( shape.count == 1 && shape.clamp == 2 )
			{
				return std::string( "%" ) + prefix + "0";
			}
			std::string result = "{";
			for ( unsigned index = 0; index < shape.count; ++index )
			{
				result += index == 0 ? "%" : ", %";
				result += prefix;
				result += std::to_string( index );
			}
			return result + "}";
		}

		[[nodiscard]] std::string spelling(
		    std::string_view base, const access_shape& shape )
		{
			if ( is_reduction( shape ) )
			{
				const auto type = shape.access == 'q'
				    ? std::string( ".b" )
				    : std::string( "." ) + shape.data;
				return std::string( base )
				    + std::string( reduce_names[ shape.reduce ] )
				    + std::string(
				        geometry_names[ static_cast<std::size_t>( shape.kind ) ] )
				    + type + std::to_string( shape.bits )
				    + std::string( clamp_names[ shape.clamp ] );
			}
			return std::string( base )
			    + std::string(
			        geometry_names[ static_cast<std::size_t>( shape.kind ) ] )
			    + std::string( shape.cache )
			    + ( shape.count == 2       ? ".v2"
			            : shape.count == 4 ? ".v4"
			                               : "" )
			    + ".b" + std::to_string( shape.access == 'p' ? 32 : shape.bits )
			    + std::string( clamp_names[ shape.clamp ] );
		}

		[[nodiscard]] std::string declarations( const access_shape& shape )
		{
			return "\t.reg .b32 %c<4>;\n\t.reg .b64 %handle, %product;\n\t.reg .b"
			    + std::to_string( shape.register_bits ) + " %e<4>, %v<4>;\n";
		}

		void write_coordinates( std::ostream& out )
		{
			out << "\tld.param.u64 %handle, [payload];\n"
			    << "\tcvt.u32.u64 %c0, %raw_a;\n\tshr.u64 %value, %raw_a, 32;\n"
			    << "\tcvt.u32.u64 %c1, %value;\n\tcvt.u32.u64 %c2, %raw_b;\n"
			    << "\tshr.u64 %value, %raw_b, 32;\n\tcvt.u32.u64 %c3, %value;\n";
		}

		void write_load_body(
		    const access_shape& shape, const form& item, std::ostream& out )
		{
			write_coordinates( out );
			const auto width = std::to_string( shape.register_bits );
			for ( unsigned index = 0; index < shape.count; ++index )
			{
				out << "\tmov.b" << width << " %e" << index << ", "
				    << ( sentinels[ index ] & mask( shape.register_bits ) )
				    << ";\n";
			}
			write_dispatch( out, item.instruction );
			out << "done:\n\tmov.b64 %value, 0;\n";
			for ( unsigned index = 0; index < shape.count; ++index )
			{
				if ( shape.register_bits == 64 )
				{
					out << "\tmov.b64 %product, %e" << index << ";\n";
				}
				else
				{
					out << "\tcvt.u64.u" << width << " %product, %e" << index
					    << ";\n";
				}
				out << "\tmul.lo.u64 %product, %product, " << multipliers[ index ]
				    << ";\n\txor.b64 %value, %value, %product;\n";
			}
			out << "\tst.global.u64 [%out], %value;\n";
		}

		void write_store_body(
		    const access_shape& shape, const form& item, std::ostream& out )
		{
			write_coordinates( out );
			for ( unsigned index = 0; index < shape.count; ++index )
			{
				if ( shape.access == 'p' )
				{
					out << "\tshr.u64 %value, %raw_c, " << 16 * index
					    << ";\n\tcvt.u32.u64 %v" << index
					    << ", %value;\n\tshr.u64 %value, "
					    << "%raw_c, " << 44 + 5 * index << ";\n\tcvt.u32.u64 %e"
					    << index << ", %value;\n\tand.b32 %e" << index << ", %e"
					    << index << ", 31;\n\tshr.s32 %v" << index << ", %v"
					    << index << ", %e" << index << ";\n";
					continue;
				}
				if ( shape.bits == 64 )
				{
					if ( index == 0 )
					{
						out << "\tmov.b64 %v0, %raw_c;\n";
					}
					else
					{
						out << "\txor.b64 %v1, %raw_a, %raw_c;\n";
					}
					continue;
				}
				out << "\tshr.u64 %value, %raw_c, " << 16 * index << ";\n\tcvt.u"
				    << shape.register_bits << ".u64 %v" << index << ", %value;\n";
			}
			write_dispatch( out, item.instruction );
			out << "done:\n\tst.global.u64 [%out], %d;\n";
		}

		void write_reduce_body(
		    const access_shape& shape, const form& item, std::ostream& out )
		{
			write_coordinates( out );
			out << ( shape.bits == 64 ? "\tmov.b64 %v0, %raw_c;\n"
			                          : "\tcvt.u32.u64 %v0, %raw_c;\n" );
			write_dispatch( out, item.instruction );
			out << "done:\n\tst.global.u64 [%out], %d;\n";
		}

		void add_load( std::vector<form>& result, const access_shape& shape )
		{
			const auto object = surface_for( shape );
			auto& item = result.emplace_back(
			    make_form( spelling( "suld.b", shape ), make_scalar( 'u', 64 ),
			        data_operand( shape, 'e' ) + ", [%handle, "
			            + coordinate_operand( shape.kind ) + "]",
			        64 ) );
			item.declarations = declarations( shape );
			item.object = object;
			item.boundaries = access_inputs( shape, object );
			item.body = [ shape ]( const form& probe, std::ostream& out )
			{ write_load_body( shape, probe, out ); };
			item.reference
			    = [ shape ]( const form& probe, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				const bool active = is_active( values, guard_mode );
				const auto element = active
				    ? target( probe.object, decode( shape, values ), shape.clamp )
				    : std::nullopt;
				std::uint64_t value = 0;
				for ( unsigned index = 0; index < shape.count; ++index )
				{
					std::uint64_t loaded
					    = sentinels[ index ] & mask( shape.register_bits );
					if ( active )
					{
						loaded = 0;
						if ( element )
						{
							// A .b64 lane occupies two consecutive 32-bit channels.
							const auto [ x, y, z ] = *element;
							const auto channel
							    = shape.bits == 64 ? 2 * index : index;
							loaded = resource_channel(
							    probe.object, 0, x, y, z, channel );
							if ( shape.bits == 64 )
							{
								loaded
								    |= std::
								           uint64_t{ resource_channel(
								               probe.object, 0, x,
								               y, z, channel + 1 ) }
								    << 32;
							}
						}
					}
					value ^= loaded * multipliers[ index ];
				}
				return value;
			};
		}

		void set_object_reference( form& item, const access_shape& shape )
		{
			item.reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return output_sentinel; } );
			item.object_reference
			    = [ shape ]( const form& probe, std::span<const input> launch_inputs,
			          unsigned guard_mode )
			{
				auto contents = resource_bytes( probe.object, 0 );
				const auto bytes = element_bytes( shape );
				const auto channel_bytes = shape.bits / 8;
				for ( const auto& values : launch_inputs )
				{
					if ( !is_active( values, guard_mode ) )
					{
						continue;
					}
					const auto element = target(
					    probe.object, decode( shape, values ), shape.clamp );
					if ( !element )
					{
						continue;
					}
					const auto offset
					    = element_offset( probe.object, *element, bytes );
					for ( unsigned index = 0; index < shape.count; ++index )
					{
						const auto at = offset + index * channel_bytes;
						std::uint64_t stored = 0;
						if ( is_reduction( shape ) )
						{
							std::uint64_t current = 0;
							for ( unsigned byte = 0;
							    byte < channel_bytes; ++byte )
							{
								current
								    |= std::uint64_t{ contents[ at
								           + byte ] }
								    << ( 8 * byte );
							}
							stored = reduce_element(
							    shape, current, values.c );
						}
						else
						{
							stored = stored_element(
							    shape, values, index );
						}
						for ( unsigned byte = 0; byte < channel_bytes;
						    ++byte )
						{
							contents[ at + byte ]
							    = static_cast<std::uint8_t>(
							        stored >> ( 8 * byte ) );
						}
					}
				}
				return contents;
			};
		}

		void add_store( std::vector<form>& result, const access_shape& shape )
		{
			const auto object = surface_for( shape );
			auto& item = result.emplace_back(
			    make_form( spelling( shape.access == 'p' ? "sust.p" : "sust.b", shape ),
			        make_scalar( 'u', 64 ),
			        "[%handle, " + coordinate_operand( shape.kind ) + "], "
			            + data_operand( shape, 'v' ),
			        64 ) );
			item.declarations = declarations( shape );
			item.object = object;
			item.boundaries = access_inputs( shape, object, true );
			item.body = [ shape ]( const form& probe, std::ostream& out )
			{ write_store_body( shape, probe, out ); };
			set_object_reference( item, shape );
		}

		void add_reduce( std::vector<form>& result, const access_shape& shape )
		{
			const auto object = surface_for( shape );
			auto& item = result.emplace_back( make_form(
			    spelling( shape.access == 'q' ? "sured.p" : "sured.b", shape ),
			    make_scalar( 'u', 64 ),
			    "[%handle, " + coordinate_operand( shape.kind ) + "], %v0", 64 ) );
			item.declarations = declarations( shape );
			item.object = object;
			item.boundaries = access_inputs( shape, object );
			item.body = [ shape ]( const form& probe, std::ostream& out )
			{ write_reduce_body( shape, probe, out ); };
			set_object_reference( item, shape );
		}

		void add_query_forms( std::vector<form>& result )
		{
			const auto add_query = [ &result ]( const char* name ) -> form&
			{
				auto& item = result.emplace_back(
				    make_form( std::string( "suq." ) + name + ".b32",
				        make_scalar( 'u', 32 ), "%d, [%handle]", 32 ) );
				item.declarations = "\t.reg .b64 %handle;\n";
				item.body = []( const form& probe, std::ostream& out )
				{
					out << "\tld.param.u64 %handle, [payload];\n";
					write_standard_body( probe, out );
				};
				return item;
			};

			// Indirect .surfref queries (PTX ISA §9.7.13.4) are compile-only:
			// these attributes cause CUDA_ERROR_NOT_SUPPORTED at module load.
			for ( const auto* name : { "channel_data_type", "channel_order",
			          "array_size", "memory_layout" } )
			{
				add_query( name ).doc_derived = true;
			}

			// On 1D surfaces both height and depth read 0.
			constexpr std::array names{ "width", "height", "depth" };
			for ( unsigned attribute = 0; attribute < names.size(); ++attribute )
			{
				for ( const bool volume : { false, true } )
				{
					auto& item = add_query( names[ attribute ] );
					item.object
					    = surface_for( { volume ? geometry::d3 : geometry::d1,
					        32, 1, 0, 32 } );
					item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
					item.reference = lane_reference(
					    [ attribute ]( const form& probe, const input&,
					        std::size_t ) -> std::uint64_t
					    {
						    return level_extent(
						        probe.object, 0 )[ attribute ];
					    } );
				}
			}
		}

		void add_formatted_forms( std::vector<form>& result )
		{
			for ( const auto [ format, bits ] :
			    { std::pair{ 'u', 8u }, std::pair{ 'u', 16u }, std::pair{ 'u', 32u },
			        std::pair{ 's', 8u }, std::pair{ 's', 32u }, std::pair{ 'f', 16u },
			        std::pair{ 'f', 32u } } )
			{
				for ( const unsigned count : { 1u, 2u, 4u } )
				{
					access_shape shape{ geometry::d2, bits, count, 0, 32, 'p' };
					shape.format = format;
					add_store( result, shape );
				}
			}
			for ( unsigned kind = 0; kind < geometry_names.size(); ++kind )
			{
				for ( unsigned clamp = 0; clamp < clamp_names.size(); ++clamp )
				{
					for ( const unsigned count : { 1u, 2u, 4u } )
					{
						access_shape shape{ static_cast<geometry>( kind ),
						    16, count, clamp, 32, 'p' };
						shape.format = 's';
						add_store( result, shape );
					}
				}
			}
		}

		// PTX ISA §9.7.13.3: sured takes only non-layered geometries.
		void add_reduce_forms( std::vector<form>& result )
		{
			struct reduction
			{
				unsigned operation{};
				char data{};
				unsigned bits{};
			};
			constexpr std::array<reduction, 13> unformatted{ { { 0, 'u', 32 },
			    { 0, 's', 32 }, { 0, 'u', 64 }, { 1, 'u', 32 }, { 1, 's', 32 },
			    { 1, 'u', 64 }, { 1, 's', 64 }, { 2, 'u', 32 }, { 2, 's', 32 },
			    { 2, 'u', 64 }, { 2, 's', 64 }, { 3, 'b', 32 }, { 4, 'b', 32 } } };
			for ( const auto kind : { geometry::d1, geometry::d2, geometry::d3 } )
			{
				for ( unsigned clamp = 0; clamp < clamp_names.size(); ++clamp )
				{
					for ( const auto& item : unformatted )
					{
						access_shape shape{
						    kind, item.bits, 1, clamp, item.bits, 'r' };
						shape.reduce = item.operation;
						shape.data = item.data;
						add_reduce( result, shape );
					}
					const auto sample
					    = [ & ]( unsigned operation, unsigned bits )
					{
						access_shape shape{
						    kind, bits, 1, clamp, bits, 'q' };
						shape.reduce = operation;
						shape.format = 's';
						add_reduce( result, shape );
						if ( kind == geometry::d2 && clamp == 0 )
						{
							shape.format = 'u';
							add_reduce( result, shape );
						}
					};
					for ( unsigned op = 0; op < reduce_names.size(); ++op )
					{
						sample( op, 32 );
					}
					sample( 1, 64 );
					sample( 2, 64 );
				}
			}
		}
	}

	std::vector<form> surface_forms()
	{
		constexpr std::array<std::string_view, 5> loads{ "", ".ca", ".cg", ".cs", ".cv" };
		constexpr std::array<std::string_view, 5> stores{ "", ".wb", ".cg", ".cs", ".wt" };
		std::vector<form> result;
		for ( unsigned kind = 0; kind < geometry_names.size(); ++kind )
		{
			for ( const unsigned bits : { 8u, 16u, 32u, 64u } )
			{
				for ( const unsigned count : { 1u, 2u, 4u } )
				{
					if ( bits == 64 && count == 4 )
					{
						continue;
					}
					for ( unsigned clamp = 0; clamp < clamp_names.size();
					    ++clamp )
					{
						for ( std::size_t cache = 0; cache < loads.size();
						    ++cache )
						{
							const bool narrow
							    = cache == 0 && clamp == 0;
							access_shape shape{
							    static_cast<geometry>( kind ), bits,
							    count, clamp,
							    std::max( narrow ? 16u : 32u, bits ),
							    'b', loads[ cache ] };
							add_load( result, shape );
							shape.cache = stores[ cache ];
							add_store( result, shape );
						}
					}
				}
			}
		}
		add_formatted_forms( result );
		add_reduce_forms( result );
		add_query_forms( result );
		return result;
	}
}
