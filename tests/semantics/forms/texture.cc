// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires
// multisample textures or indirect .texref handles for non-dimension txq attributes).
#include "families.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Sampler behavior measured on sm_120:
// - point sampling returns the stored channel bits; missing channels read 0;
// - linear filtering rounds the fractional texel position (x - 0.5) to 1/256 (round half
//   up) per axis and combines the texels with integer weights A*B/256 (rounded half up)
//   that sum to 256; texels hold small integers so the weighted sum is exact;
// - 1D textures sample row y = 0 of a one-texel-high 2D texture, so linear filtering
//   with border addressing halves the result; layered 1D textures sample the row center;
// - layer indexes clamp to the last layer as unsigned values;
// - cube faces follow the CUDA cubemap table, with z, then y, then x winning ties;
// - `.level` picks the level round-half-up(lod) clamped to the mip chain, `.grad`
//   round-half-up(log2) of the longest axis-aligned gradient in base-level texels;
// - cube gradients are only exact while the minor coordinates stay within half the
//   major one, so `.grad` cube probes keep them there.
// 3D, cube and integer textures are probed with point sampling only.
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
			cube,
			acube,
		};

		enum class lod_mode : std::uint8_t
		{
			implicit,
			base,
			level,
			gradient,
		};

		// `result`: 'w' four 32-bit values, 'h' four `.f16` values, 'p' two `.f16x2` pairs.
		struct fetch_shape
		{
			geometry kind{};
			lod_mode lod{};
			char element = 'f';
			bool integer_coordinates{};
			bool resident{};
			int gather = -1;
			bool offsets{};
			bool depth{};
			char result = 'w';
			bool immediate_offsets{};
			std::array<std::int32_t, 3> immediates{};
			// Padded 2d coordinates with a literal x and discarded y/w outputs.
			bool partial{};
		};

		constexpr std::array<std::string_view, 7> geometry_names{
		    ".1d", ".2d", ".3d", ".a1d", ".a2d", ".cube", ".acube" };
		constexpr std::array<std::string_view, 4> lod_names{
		    "", ".base", ".level", ".grad" };
		constexpr std::array<std::uint32_t, 4> sentinels{
		    0x01234567u, 0x89abcdefu, 0xdeadbeefu, 0x0badf00du };

		constexpr std::string_view declarations = "\t.reg .b32 %t<14>, %o<3>;\n\t.reg .b16 "
		                                          "%h<4>;\n\t.reg .b64 %handle;\n\t.reg "
		                                          ".pred %resident;\n";
		constexpr std::string_view integer_declarations
		    = "\t.reg .u32 %t<7>, %t8, %t9, %t10, %t11, %o<3>;\n"
		      "\t.reg .b32 %t7, %t12, %t13;\n\t.reg .u16 %h<4>;\n"
		      "\t.reg .b64 %handle;\n\t.reg .pred %resident;\n";

		[[nodiscard]] bool integer_gradient_1d( const fetch_shape& shape )
		{
			return shape.kind == geometry::d1 && shape.integer_coordinates
			    && shape.lod == lod_mode::gradient;
		}

		[[nodiscard]] bool is_array( geometry kind )
		{
			return kind == geometry::a1d || kind == geometry::a2d
			    || kind == geometry::acube;
		}

		[[nodiscard]] bool is_cube( geometry kind )
		{
			return kind == geometry::cube || kind == geometry::acube;
		}

		[[nodiscard]] float as_float( std::uint32_t bits )
		{
			return std::bit_cast<float>( bits );
		}

		[[nodiscard]] std::uint32_t as_bits( float value )
		{
			return std::bit_cast<std::uint32_t>( value );
		}

		[[nodiscard]] std::uint32_t rotate( std::uint32_t value, int amount )
		{
			return std::rotl( value, amount );
		}

		[[nodiscard]] std::uint64_t combine(
		    const std::array<std::uint32_t, 4>& values, bool resident )
		{
			const auto low = values[ 0 ] ^ rotate( values[ 2 ], 7 );
			const auto high = values[ 1 ] ^ rotate( values[ 3 ], 13 );
			return ( std::uint64_t{ high } << 32 | low )
			    ^ ( resident ? 0x8000000000000000ull : 0 );
		}

		[[nodiscard]] std::uint32_t channel_bits( const resource& object, unsigned level,
		    unsigned x, unsigned y, unsigned z, unsigned channel )
		{
			if ( channel >= object.channels )
			{
				return 0;
			}
			const auto raw = resource_channel( object, level, x, y, z, channel );
			if ( !object.normalized_read )
			{
				return raw;
			}
			if ( object.channel_kind == 'u' )
			{
				return as_bits( static_cast<float>( raw )
				    / static_cast<float>( mask( object.channel_bits ) ) );
			}
			const auto value
			    = static_cast<std::int64_t>( extend( raw, object.channel_bits, true ) );
			return as_bits( std::max( -1.0f,
			    static_cast<float>( value )
			        / static_cast<float>( mask( object.channel_bits - 1 ) ) ) );
		}

		// std::nullopt selects the border color.
		[[nodiscard]] std::optional<unsigned> address(
		    std::int64_t index, unsigned size, unsigned mode )
		{
			const auto count = static_cast<std::int64_t>( size );
			switch ( mode )
			{
			case 0:
				return static_cast<unsigned>( ( index % count + count ) % count );
			case 2:
			{
				const auto period
				    = ( index % ( 2 * count ) + 2 * count ) % ( 2 * count );
				return static_cast<unsigned>(
				    period < count ? period : 2 * count - 1 - period );
			}
			case 3:
				if ( index < 0 || index >= count )
				{
					return std::nullopt;
				}
				return static_cast<unsigned>( index );
			default:
				return static_cast<unsigned>(
				    std::clamp<std::int64_t>( index, 0, count - 1 ) );
			}
		}

		using texel = std::array<std::uint32_t, 4>;

		// z is a 3D slice or an already clamped layer.
		[[nodiscard]] texel fetch( const resource& object, unsigned level, std::int64_t x,
		    std::int64_t y, std::int64_t z, bool volume, unsigned mode )
		{
			const auto extent = level_extent( object, level );
			const auto ix = address( x, extent[ 0 ], mode );
			const auto iy = address( y, std::max( 1u, extent[ 1 ] ), mode );
			const auto iz = volume
			    ? address( z, extent[ 2 ], mode )
			    : std::optional<unsigned>( static_cast<unsigned>( z ) );
			texel result{};
			if ( !ix || !iy || !iz )
			{
				return result;
			}
			for ( unsigned channel = 0; channel < 4; ++channel )
			{
				result[ channel ]
				    = channel_bits( object, level, *ix, *iy, *iz, channel );
			}
			return result;
		}

		[[nodiscard]] std::int64_t floor_index( double value )
		{
			return static_cast<std::int64_t>( std::floor( value ) );
		}

		using offset = std::array<std::int64_t, 3>;

		[[nodiscard]] texel sample_plane( const resource& object, unsigned level, double x,
		    double y, unsigned z, unsigned mode, bool linear, const offset& shift = {} )
		{
			if ( !linear )
			{
				return fetch( object, level, floor_index( x ) + shift[ 0 ],
				    floor_index( y ) + shift[ 1 ], z, false, mode );
			}
			const auto i = floor_index( x - 0.5 );
			const auto j = floor_index( y - 0.5 );
			const auto a = static_cast<std::int64_t>(
			    std::floor( ( x - 0.5 - static_cast<double>( i ) ) * 256.0 + 0.5 ) );
			const auto b = static_cast<std::int64_t>(
			    std::floor( ( y - 0.5 - static_cast<double>( j ) ) * 256.0 + 0.5 ) );
			const auto w11 = ( a * b + 128 ) / 256;
			const std::array<std::int64_t, 4> weights{
			    256 - a - b + w11, a - w11, b - w11, w11 };
			const auto u = i + shift[ 0 ];
			const auto v = j + shift[ 1 ];
			const std::array<texel, 4> texels{
			    fetch( object, level, u, v, z, false, mode ),
			    fetch( object, level, u + 1, v, z, false, mode ),
			    fetch( object, level, u, v + 1, z, false, mode ),
			    fetch( object, level, u + 1, v + 1, z, false, mode ) };
			texel result{};
			for ( unsigned channel = 0; channel < 4; ++channel )
			{
				double sum = 0;
				for ( std::size_t corner = 0; corner < 4; ++corner )
				{
					sum += static_cast<double>( weights[ corner ] )
					    * static_cast<double>(
					        as_float( texels[ corner ][ channel ] ) );
				}
				result[ channel ] = as_bits( static_cast<float>( sum / 256.0 ) );
			}
			return result;
		}

		struct cube_point
		{
			unsigned face{};
			double s{};
			double t{};
			double major{};
		};

		// The face and face coordinates in [0, 1] of a cubemap direction.
		[[nodiscard]] cube_point project( double x, double y, double z )
		{
			const auto ax = std::fabs( x );
			const auto ay = std::fabs( y );
			const auto az = std::fabs( z );
			cube_point result;
			double sc = 0;
			double tc = 0;
			if ( az >= ax && az >= ay )
			{
				result = { z >= 0 ? 4u : 5u, 0, 0, az };
				sc = z >= 0 ? x : -x;
				tc = -y;
			}
			else if ( ay >= ax )
			{
				result = { y >= 0 ? 2u : 3u, 0, 0, ay };
				sc = x;
				tc = y >= 0 ? z : -z;
			}
			else
			{
				result = { x >= 0 ? 0u : 1u, 0, 0, ax };
				sc = x >= 0 ? -z : z;
				tc = -y;
			}
			result.s = ( sc / result.major + 1 ) / 2;
			result.t = ( tc / result.major + 1 ) / 2;
			return result;
		}

		[[nodiscard]] unsigned round_level( double lod, unsigned levels )
		{
			const auto rounded = std::floor( lod + 0.5 );
			return static_cast<unsigned>( std::clamp( rounded, 0.0, levels - 1.0 ) );
		}

		struct coordinates
		{
			std::array<std::uint32_t, 6> words{};
		};

		[[nodiscard]] coordinates unpack( const input& values )
		{
			coordinates result;
			for ( std::size_t index = 0; index < 3; ++index )
			{
				const auto word = index == 0 ? values.a
				    : index == 1             ? values.b
				                             : values.c;
				result.words[ index * 2 ] = static_cast<std::uint32_t>( word );
				result.words[ index * 2 + 1 ]
				    = static_cast<std::uint32_t>( word >> 32 );
			}
			return result;
		}

		struct position
		{
			std::array<double, 3> spatial{};
			unsigned layer{};
		};

		[[nodiscard]] position locate(
		    const fetch_shape& shape, const coordinates& words, const resource& object )
		{
			const auto& w = words.words;
			const auto f = [ & ]( std::size_t index )
			{ return static_cast<double>( as_float( w[ index ] ) ); };
			const auto layers = is_cube( shape.kind ) ? object.depth / 6 : object.depth;
			const auto layer
			    = [ & ] { return std::min( w[ 0 ], std::max( 1u, layers ) - 1 ); };
			switch ( shape.kind )
			{
			case geometry::d1:
				return { { f( 0 ), 0, 0 }, 0 };
			case geometry::d2:
				return { { f( 0 ), f( 1 ), 0 }, 0 };
			case geometry::d3:
			case geometry::cube:
				return { { f( 0 ), f( 1 ), f( 2 ) }, 0 };
			case geometry::a1d:
				return { { f( 1 ), 0, 0 }, layer() };
			case geometry::a2d:
				return { { f( 1 ), f( 2 ), 0 }, layer() };
			case geometry::acube:
				return { { f( 1 ), f( 2 ), f( 3 ) }, layer() };
			}
			return {};
		}

		[[nodiscard]] unsigned select_level( const fetch_shape& shape,
		    const coordinates& words, const resource& object, const position& where )
		{
			if ( shape.lod == lod_mode::level )
			{
				return round_level( as_float( words.words[ 4 ] ), object.levels );
			}
			if ( shape.lod != lod_mode::gradient )
			{
				return 0;
			}
			const auto gx
			    = std::fabs( static_cast<double>( as_float( words.words[ 4 ] ) ) );
			const auto gy
			    = std::fabs( static_cast<double>( as_float( words.words[ 5 ] ) ) );
			double length = 0;
			switch ( shape.kind )
			{
			case geometry::d1:
			case geometry::a1d:
				length = std::max( gx, gy ) * object.width;
				break;
			case geometry::cube:
			case geometry::acube:
				length = std::max( gx, gy ) * object.width
				    / ( 2
				        * project( where.spatial[ 0 ], where.spatial[ 1 ],
				            where.spatial[ 2 ] )
				            .major );
				break;
			default:
				length = std::max( gx * object.width, gy * object.height );
				break;
			}
			if ( length == 0 )
			{
				return 0;
			}
			return round_level( std::log2( length ), object.levels );
		}

		// Hardware sign-extends only the low 4 (tex) or 6 (tld4) bits per axis.
		[[nodiscard]] offset fetch_offsets( const fetch_shape& shape, std::uint32_t word )
		{
			offset result{};
			if ( !shape.offsets )
			{
				return result;
			}
			const unsigned bits = shape.gather >= 0 ? 6 : 4;
			for ( std::size_t axis = 0; axis < 3; ++axis )
			{
				result[ axis ] = static_cast<std::int64_t>(
				    extend( word >> ( 8 * axis ), bits, true ) );
			}
			return result;
		}

		// The footprint of tld4: texels (i, j+1), (i+1, j+1), (i+1, j), (i, j) of `plane`;
		// unlike tex point sampling, tld4 flushes float subnormals to signed zero
		// and maps NaNs to 0x7fffffff.
		[[nodiscard]] texel gather( const fetch_shape& shape, const resource& object,
		    double x, double y, unsigned plane, unsigned mode, const offset& shift )
		{
			const auto i = floor_index( x - 0.5 ) + shift[ 0 ];
			const auto j = floor_index( y - 0.5 ) + shift[ 1 ];
			const std::array<std::array<std::int64_t, 2>, 4> corners{
			    { { i, j + 1 }, { i + 1, j + 1 }, { i + 1, j }, { i, j } } };
			texel result{};
			for ( std::size_t corner = 0; corner < 4; ++corner )
			{
				auto value = fetch( object, 0, corners[ corner ][ 0 ],
				    corners[ corner ][ 1 ], plane, false,
				    mode )[ static_cast<std::size_t>( shape.gather ) ];
				if ( object.channel_kind == 'f' && ( value & 0x7f800000u ) == 0 )
				{
					value &= 0x80000000u;
				}
				else if ( object.channel_kind == 'f'
				    && ( value & 0x7f800000u ) == 0x7f800000u
				    && ( value & 0x7fffffu ) != 0 )
				{
					value = 0x7fffffffu;
				}
				result[ corner ] = value;
			}
			return result;
		}

		// On sm_120, `.s32` fetches on 2d, 3d, a1d and a2d ignore filter and address
		// modes. Out-of-range indices and layers read 0 unless `.level` clamps them
		// (layers as unsigned). An invalid signed mip level still reads 0.
		[[nodiscard]] texel fetch_index( const fetch_shape& shape, const resource& object,
		    const coordinates& words, const offset& shift )
		{
			const auto& w = words.words;
			const bool level_form = shape.lod == lod_mode::level;
			const auto level = level_form ? static_cast<std::int32_t>( w[ 4 ] ) : 0;
			if ( level < 0 || static_cast<unsigned>( level ) >= object.levels )
			{
				return {};
			}
			const auto extent = level_extent( object, static_cast<unsigned>( level ) );
			const bool array = is_array( shape.kind );
			const std::size_t axes = shape.kind == geometry::d3 ? 3
			    : shape.kind == geometry::a1d                   ? 1
			                                                    : 2;
			std::array<std::int64_t, 3> index{};
			for ( std::size_t axis = 0; axis < axes; ++axis )
			{
				const auto size
				    = static_cast<std::int64_t>( std::max( 1u, extent[ axis ] ) );
				auto value = static_cast<std::int64_t>( static_cast<std::int32_t>(
				                 w[ ( array ? 1 : 0 ) + axis ] ) )
				    + shift[ axis ];
				if ( value < 0 || value >= size )
				{
					if ( !level_form )
					{
						return {};
					}
					value = std::clamp<std::int64_t>( value, 0, size - 1 );
				}
				index[ axis ] = value;
			}
			if ( array )
			{
				index[ 2 ] = w[ 0 ];
				if ( w[ 0 ] >= object.depth )
				{
					if ( !level_form )
					{
						return {};
					}
					index[ 2 ] = object.depth - 1;
				}
			}
			texel result{};
			for ( unsigned channel = 0; channel < 4; ++channel )
			{
				result[ channel ]
				    = channel_bits( object, static_cast<unsigned>( level ),
				        static_cast<unsigned>( index[ 0 ] ),
				        static_cast<unsigned>( index[ 1 ] ),
				        static_cast<unsigned>( index[ 2 ] ), channel );
			}
			return result;
		}

		// The offset register word: %o0 = w3, %o1 = w3 >> 8, %o2 = w3 >> 16. Immediate
		// offsets act as registers holding the same values (measured), so 1d keeps the whole
		// value (its bits 4..7 shift the row) and the other geometries pack one byte per axis.
		[[nodiscard]] std::uint32_t offset_word(
		    const fetch_shape& shape, std::uint32_t word )
		{
			if ( !shape.immediate_offsets )
			{
				return word;
			}
			const auto& values = shape.immediates;
			if ( shape.kind == geometry::d1 )
			{
				return static_cast<std::uint32_t>( values[ 0 ] );
			}
			return ( static_cast<std::uint32_t>( values[ 0 ] ) & 0xffu )
			    | ( static_cast<std::uint32_t>( values[ 1 ] ) & 0xffu ) << 8
			    | ( static_cast<std::uint32_t>( values[ 2 ] ) & 0xffu ) << 16;
		}

		[[nodiscard]] texel sample(
		    const fetch_shape& shape, const resource& object, const input& values )
		{
			auto words = unpack( values );
			words.words[ 3 ] = offset_word( shape, words.words[ 3 ] );
			if ( shape.partial )
			{
				words.words[ 0 ]
				    = shape.integer_coordinates ? 3u : as_bits( 0.375f );
				if ( shape.lod == lod_mode::level )
				{
					words.words[ 4 ] = as_bits( 1.0f );
				}
				else if ( shape.lod == lod_mode::gradient )
				{
					words.words[ 4 ] = as_bits( 0.125f );
				}
			}
			// Measured on sm_120: tex.grad with .s32 coordinates samples the
			// float bit patterns, not the integer indexes (0x3f000000 means 0.5).
			if ( shape.integer_coordinates && shape.lod != lod_mode::gradient )
			{
				if ( shape.kind != geometry::d1 )
				{
					return fetch_index( shape, object, words,
					    fetch_offsets( shape, words.words[ 3 ] ) );
				}
				// Linear buffers ignore the offset and LOD, but .level clamps x
				// whereas the implicit and .base forms return zero out of bounds.
				const auto index = static_cast<std::int32_t>( words.words[ 0 ] );
				return fetch( object, 0, index, 0, 0, false,
				    shape.lod == lod_mode::level ? 1u : 3u );
			}
			const auto shift = fetch_offsets( shape, words.words[ 3 ] );
			const auto where = locate( shape, words, object );
			const auto level = select_level( shape, words, object, where );
			const auto extent = level_extent( object, level );
			const auto scale = [ & ]( std::size_t axis )
			{
				return where.spatial[ axis ]
				    * ( object.normalized_coordinates
				            ? std::max( 1u, extent[ axis ] )
				            : 1u );
			};
			const auto mode = object.address_mode;
			if ( is_cube( shape.kind ) )
			{
				const auto point = project(
				    where.spatial[ 0 ], where.spatial[ 1 ], where.spatial[ 2 ] );
				const auto plane = where.layer * 6 + point.face;
				if ( shape.gather >= 0 )
				{
					return gather( shape, object, point.s * extent[ 0 ],
					    point.t * extent[ 1 ], plane, 1, shift );
				}
				return sample_plane( object, level, point.s * extent[ 0 ],
				    point.t * extent[ 1 ], plane, 1, false );
			}
			if ( shape.kind == geometry::d3 )
			{
				return fetch( object, level, floor_index( scale( 0 ) ) + shift[ 0 ],
				    floor_index( scale( 1 ) ) + shift[ 1 ],
				    floor_index( scale( 2 ) ) + shift[ 2 ], true, mode );
			}
			const bool one_dimensional
			    = shape.kind == geometry::d1 || shape.kind == geometry::a1d;
			const double y = shape.kind == geometry::d1 ? 0.0
			    : shape.kind == geometry::a1d           ? 0.5
			                                            : scale( 1 );
			const offset plane_shift{ shift[ 0 ],
			    shape.kind == geometry::d1 && shape.offsets
			        ? static_cast<std::int64_t>(
			              extend( words.words[ 3 ] >> 4, 4, true ) )
			        : one_dimensional ? 0
			                          : shift[ 1 ],
			    0 };
			if ( shape.gather >= 0 )
			{
				return gather(
				    shape, object, scale( 0 ), y, where.layer, mode, plane_shift );
			}
			return sample_plane( object, level, scale( 0 ), y, where.layer, mode,
			    object.linear_filter, plane_shift );
		}

		// `.f16` texture results round to nearest even and map NaNs to 0x7fff.
		[[nodiscard]] std::uint32_t half_result( std::uint32_t bits )
		{
			const std::uint32_t sign = ( bits >> 16 ) & 0x8000u;
			const auto exponent = static_cast<int>( ( bits >> 23 ) & 0xffu );
			const std::uint32_t mantissa = bits & 0x7fffffu;
			if ( exponent == 0xff )
			{
				return mantissa != 0 ? 0x7fffu : sign | 0x7c00u;
			}
			if ( exponent == 0 )
			{
				return sign;
			}
			const int power = exponent - 127;
			if ( power > 15 )
			{
				return sign | 0x7c00u;
			}
			const std::uint64_t significand = mantissa | 0x800000u;
			const int shift = power >= -14 ? 13 : 13 + ( -14 - power );
			if ( shift > 25 )
			{
				return sign;
			}
			auto quotient = significand >> shift;
			const auto remainder
			    = significand & ( ( std::uint64_t{ 1 } << shift ) - 1 );
			const auto half = std::uint64_t{ 1 } << ( shift - 1 );
			if ( remainder > half || ( remainder == half && ( quotient & 1 ) != 0 ) )
			{
				++quotient;
			}
			const auto magnitude = power >= -14
			    ? ( static_cast<std::uint64_t>( power + 14 ) << 10 ) + quotient
			    : quotient;
			return sign
			    | static_cast<std::uint32_t>(
			        std::min<std::uint64_t>( magnitude, 0x7c00u ) );
		}

		// The destination registers a fetch writes: `.f16` results in the low halves,
		// `.f16x2` pairs (x, y) and (z, w) in the first two.
		[[nodiscard]] std::array<std::uint32_t, 4> results(
		    const fetch_shape& shape, const texel& value )
		{
			switch ( shape.result )
			{
			case 'h':
				return { half_result( value[ 0 ] ), half_result( value[ 1 ] ),
				    half_result( value[ 2 ] ), half_result( value[ 3 ] ) };
			case 'p':
				return {
				    half_result( value[ 0 ] ) | half_result( value[ 1 ] ) << 16,
				    half_result( value[ 2 ] ) | half_result( value[ 3 ] ) << 16,
				    sentinels[ 2 ], sentinels[ 3 ] };
			default:
				return value;
			}
		}

		// Coordinate words: (x, y) in a, (z or padding, padding) in b and the level or
		// gradients in c; arrays put the layer first.
		[[nodiscard]] std::uint32_t texel_coordinate(
		    std::uint64_t& state, unsigned size, bool normalized )
		{
			state = state * 6364136223846793005ull + 1442695040888963407ull;
			const auto span = static_cast<std::int64_t>( size ) * 256 * 3;
			const auto ticks = static_cast<std::int64_t>( ( state >> 33 ) % span )
			    - static_cast<std::int64_t>( size ) * 256;
			const auto texels = static_cast<double>( ticks ) / 256.0;
			return as_bits( static_cast<float>( normalized ? texels / size : texels ) );
		}

		[[nodiscard]] std::uint32_t next_word( std::uint64_t& state )
		{
			state = state * 6364136223846793005ull + 1442695040888963407ull;
			return static_cast<std::uint32_t>( state >> 32 );
		}

		[[nodiscard]] std::uint32_t pick_layer( std::uint64_t& state, unsigned layers )
		{
			const auto word = next_word( state );
			switch ( word % 8 )
			{
			case 0:
				return layers;
			case 1:
				return 0xffffffffu;
			default:
				return word % layers;
			}
		}

		// A cubemap direction whose major axis has a power-of-two magnitude, so the face
		// coordinates are exact; `major_z` keeps the major axis on z.
		[[nodiscard]] std::array<std::uint32_t, 3> cube_direction(
		    std::uint64_t& state, bool major_z )
		{
			const auto word = next_word( state );
			const std::array<float, 3> magnitudes{ 0.5f, 1.0f, 2.0f };
			const auto major = magnitudes[ word % 3 ];
			const auto axis = major_z ? 2u : ( word >> 2 ) % 3;
			const bool negative = ( word >> 4 ) % 2 != 0;
			std::array<float, 3> direction{};
			for ( unsigned index = 0; index < 3; ++index )
			{
				const auto minor = next_word( state );
				// Multiples of major/64 in [-major, major], some tying with the major; within
				// half the major for gradients.
				const auto ticks = major_z ? static_cast<int>( minor % 63 ) - 31
				                           : static_cast<int>( minor % 129 ) - 64;
				direction[ index ] = major * static_cast<float>( ticks ) / 64.0f;
			}
			direction[ axis ] = negative ? -major : major;
			return { as_bits( direction[ 0 ] ), as_bits( direction[ 1 ] ),
			    as_bits( direction[ 2 ] ) };
		}

		[[nodiscard]] std::uint32_t pick_level( std::uint64_t& state )
		{
			constexpr std::array<float, 13> levels{ -2.0f, -0.25f, 0.0f, 0.25f, 0.5f,
			    0.75f, 1.0f, 1.25f, 1.5f, 2.0f, 2.5f, 3.0f, 10.0f };
			return as_bits( levels[ next_word( state ) % levels.size() ] );
		}

		[[nodiscard]] std::uint32_t pick_gradient( std::uint64_t& state )
		{
			const auto word = next_word( state );
			if ( word % 7 == 0 )
			{
				return 0;
			}
			const auto exponent = static_cast<int>( ( word >> 3 ) % 9 ) - 8;
			const auto value
			    = std::ldexp( ( word >> 8 ) % 2 != 0 ? 1.5f : 1.0f, exponent );
			return as_bits( ( word >> 9 ) % 2 != 0 ? -value : value );
		}

		[[nodiscard]] std::vector<input> fetch_inputs(
		    const fetch_shape& shape, const resource& object )
		{
			std::vector<input> result;
			std::uint64_t state = 0x9e3779b97f4a7c15ull
			    ^ static_cast<std::uint64_t>( shape.kind )
			    ^ ( static_cast<std::uint64_t>( shape.lod ) << 8 );
			const bool normalized = object.normalized_coordinates;
			for ( unsigned item = 0; item < thread_count / 2; ++item )
			{
				std::array<std::uint32_t, 6> w{};
				for ( auto& word : w )
				{
					word = next_word( state );
				}
				switch ( shape.kind )
				{
				case geometry::d1:
					if ( integer_gradient_1d( shape ) )
					{
						w[ 0 ] = item % 2 == 0
						    ? item % object.width
						    : as_bits(
						          static_cast<float>( item % object.width )
						          / static_cast<float>( object.width ) );
						w[ 3 ] = item % 16 - 8u;
					}
					else if ( shape.integer_coordinates )
					{
						constexpr std::array<std::uint32_t, 4> extremes{
						    0x7fffffffu, 0x80000000u, 0xffffffffu, 0u };
						w[ 0 ] = item % 16 == 0
						    ? extremes[ item / 16 % 4 ]
						    : static_cast<std::uint32_t>(
						          static_cast<int>(
						              w[ 0 ] % ( object.width + 8 ) )
						          - 4 );
					}
					else
					{
						w[ 0 ] = texel_coordinate(
						    state, object.width, normalized );
					}
					break;
				case geometry::d2:
					w[ 0 ]
					    = texel_coordinate( state, object.width, normalized );
					w[ 1 ]
					    = texel_coordinate( state, object.height, normalized );
					break;
				case geometry::d3:
					w[ 0 ]
					    = texel_coordinate( state, object.width, normalized );
					w[ 1 ]
					    = texel_coordinate( state, object.height, normalized );
					w[ 2 ]
					    = texel_coordinate( state, object.depth, normalized );
					break;
				case geometry::a1d:
					w[ 0 ] = pick_layer( state, object.depth );
					w[ 1 ]
					    = texel_coordinate( state, object.width, normalized );
					break;
				case geometry::a2d:
					w[ 0 ] = pick_layer( state, object.depth );
					w[ 1 ]
					    = texel_coordinate( state, object.width, normalized );
					w[ 2 ]
					    = texel_coordinate( state, object.height, normalized );
					break;
				case geometry::cube:
				{
					const auto direction = cube_direction(
					    state, shape.lod == lod_mode::gradient );
					std::copy( direction.begin(), direction.end(), w.begin() );
					break;
				}
				case geometry::acube:
				{
					w[ 0 ] = pick_layer( state, object.depth / 6 );
					const auto direction = cube_direction(
					    state, shape.lod == lod_mode::gradient );
					std::copy(
					    direction.begin(), direction.end(), w.begin() + 1 );
					break;
				}
				}
				if ( shape.integer_coordinates && shape.kind != geometry::d1
				    && shape.lod != lod_mode::gradient )
				{
					const bool array = is_array( shape.kind );
					const std::array<unsigned, 3> sizes{ object.width,
					    std::max( 1u, object.height ),
					    std::max( 1u, object.depth ) };
					const std::size_t axes = shape.kind == geometry::d3 ? 3
					    : shape.kind == geometry::a1d                   ? 1
					                                                    : 2;
					for ( std::size_t axis = 0; axis < axes; ++axis )
					{
						const auto word = next_word( state );
						w[ ( array ? 1 : 0 ) + axis ] = word % 29 == 0
						    ? ( word & 0x100u ? 0x80000000u : 0x7fffffffu )
						    : static_cast<std::uint32_t>(
						          static_cast<int>(
						              word % ( sizes[ axis ] + 6 ) )
						          - 3 );
					}
					if ( shape.lod == lod_mode::level )
					{
						const auto word = next_word( state );
						w[ 4 ] = word % 13 == 0
						    ? 0x80000000u
						    : static_cast<std::uint32_t>(
						          static_cast<int>(
						              word % ( object.levels + 3 ) )
						          - 1 );
					}
				}
				else if ( shape.lod == lod_mode::level )
				{
					w[ 4 ] = shape.integer_coordinates ? next_word( state )
					                                   : pick_level( state );
				}
				else if ( shape.lod == lod_mode::gradient )
				{
					if ( shape.integer_coordinates && item % 4 == 0 )
					{
						// Avoid NaNs when the sampler interprets integer bits as floats.
						w[ is_array( shape.kind ) ? 1 : 0 ]
						    = item % 8 == 0 ? 2u : as_bits( 0.5f );
					}
					w[ 4 ] = pick_gradient( state );
					w[ 5 ] = pick_gradient( state );
				}
				const input values{ w[ 0 ] | std::uint64_t{ w[ 1 ] } << 32,
				    w[ 2 ] | std::uint64_t{ w[ 3 ] } << 32,
				    w[ 4 ] | std::uint64_t{ w[ 5 ] } << 32, 0 };
				result.push_back( values );
				result.push_back( { values.a, values.b, values.c, 1 } );
			}
			return result;
		}

		void write_fetch_body(
		    const fetch_shape& shape, const form& item, std::ostream& out )
		{
			out << "\tld.param.u64 %handle, [payload];\n";
			for ( const auto [ source, index ] : { std::pair{ "%raw_a", 0 },
			          std::pair{ "%raw_b", 2 }, std::pair{ "%raw_c", 4 } } )
			{
				out << "\tcvt.u32.u64 %t" << index << ", " << source
				    << ";\n\tshr.u64 %value, " << source
				    << ", 32;\n\tcvt.u32.u64 %t" << index + 1 << ", %value;\n";
			}
			out << "\tmov.b32 %t6, 0;\n\txor.b32 %t7, %t4, %t5;\n"
			    << "\tmov.b32 %o0, %t3;\n\tshr.s32 %o1, %t3, 8;\n\tshr.s32 %o2, %t3, "
			       "16;\n";
			for ( std::size_t index = 0; index < sentinels.size(); ++index )
			{
				out << "\tmov.b32 %t" << index + 8 << ", " << sentinels[ index ]
				    << ";\n\tmov.b16 %h" << index << ", "
				    << ( sentinels[ index ] & 0xffffu ) << ";\n";
			}
			out << "\tmov.pred %resident, 0;\n";
			if ( shape.result == 'p' )
			{
				// ptxas leaves the `.f16x2` destinations modified when a guard is false, so
				// the guarded runs branch around the instruction instead.
				out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra "
				       "positive;\n"
				    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra "
				       "negative;\n\t"
				    << item.instruction
				    << "\n\tbra done;\npositive:\n\t@!%guard bra done;\n\t"
				    << item.instruction
				    << "\n\tbra done;\nnegative:\n\t@%guard bra done;\n\t"
				    << item.instruction << "\n";
			}
			else
			{
				write_dispatch( out, item.instruction );
			}
			out << "done:\n";
			if ( integer_gradient_1d( shape ) )
			{
				// The floating control must see the same populated mip chain.
				out << "\ttex.grad.1d.v4." << shape.element
				    << "32.f32 {%t1, _, _, _}, [%handle, {%t0}], {%t4}, {%t5};\n";
			}
			if ( shape.result == 'h' )
			{
				for ( std::size_t index = 0; index < sentinels.size(); ++index )
				{
					out << "\tcvt.u32.u16 %t" << index + 8 << ", %h" << index
					    << ";\n";
				}
			}
			out << "\tshf.l.wrap.b32 %t12, %t10, %t10, 7;\n\txor.b32 %t12, %t12, "
			       "%t8;\n";
			if ( integer_gradient_1d( shape ) )
			{
				out << "\txor.b32 %t12, %t12, %t1;\n";
			}
			out << "\tshf.l.wrap.b32 %t13, %t11, %t11, 13;\n\txor.b32 %t13, %t13, "
			       "%t9;\n"
			    << "\tcvt.u64.u32 %value, %t13;\n\tshl.b64 %value, %value, 32;\n"
			    << "\tcvt.u64.u32 %memory, %t12;\n\tor.b64 %value, %value, %memory;\n"
			    << "\tselp.u64 %memory, 0x8000000000000000, 0, %resident;\n"
			    << "\txor.b64 %value, %value, %memory;\n\tst.global.u64 [%out], "
			       "%value;\n";
		}

		[[nodiscard]] std::string coordinate_operand( geometry kind )
		{
			switch ( kind )
			{
			case geometry::d1:
				return "{%t0}";
			case geometry::d2:
			case geometry::a1d:
				return "{%t0, %t1}";
			default:
				return "{%t0, %t1, %t2, %t3}";
			}
		}

		[[nodiscard]] std::string gradient_operands( geometry kind )
		{
			switch ( kind )
			{
			case geometry::d1:
			case geometry::a1d:
				return ", {%t4}, {%t5}";
			case geometry::d2:
			case geometry::a2d:
				return ", {%t4, %t6}, {%t6, %t5}";
			default:
				return ", {%t4, %t6, %t6, %t7}, {%t6, %t5, %t6, %t7}";
			}
		}

		[[nodiscard]] std::string offset_operand( const fetch_shape& shape )
		{
			const auto element = [ & ]( std::size_t axis ) -> std::string
			{
				if ( shape.immediate_offsets )
				{
					return std::to_string( shape.immediates[ axis ] );
				}
				return "%o" + std::to_string( axis );
			};
			switch ( shape.kind )
			{
			case geometry::d1:
			case geometry::a1d:
				return ", {" + element( 0 ) + "}";
			case geometry::d3:
				return ", {" + element( 0 ) + ", " + element( 1 ) + ", "
				    + element( 2 ) + ", " + element( 2 ) + "}";
			default:
				return ", {" + element( 0 ) + ", " + element( 1 ) + "}";
			}
		}

		[[nodiscard]] std::string_view element_name( const fetch_shape& shape )
		{
			switch ( shape.result )
			{
			case 'h':
				return "v4.f16";
			case 'p':
				return "v2.f16x2";
			default:
				return shape.element == 'f' ? "v4.f32"
				    : shape.element == 's'  ? "v4.s32"
				                            : "v4.u32";
			}
		}

		[[nodiscard]] std::string_view destination_operand( const fetch_shape& shape )
		{
			if ( shape.partial )
			{
				return shape.result == 'h' ? "{%h0, _, %h2, _}"
				                           : "{%t8, _, %t10, _}";
			}
			switch ( shape.result )
			{
			case 'h':
				return "{%h0, %h1, %h2, %h3}";
			case 'p':
				return "{%t8, %t9}";
			default:
				return "{%t8, %t9, %t10, %t11}";
			}
		}

		void add_fetch( std::vector<form>& result, const fetch_shape& shape,
		    resource object, std::string_view register_declarations = declarations )
		{
			std::string spelling;
			if ( shape.gather >= 0 )
			{
				spelling = std::string( "tld4." ) + "rgba"[ shape.gather ]
				    + std::string(
				        geometry_names[ static_cast<std::size_t>( shape.kind ) ] );
			}
			else
			{
				spelling = std::string( "tex" )
				    + std::string(
				        lod_names[ static_cast<std::size_t>( shape.lod ) ] )
				    + std::string(
				        geometry_names[ static_cast<std::size_t>( shape.kind ) ] );
			}
			spelling += '.';
			spelling += element_name( shape );
			spelling += shape.integer_coordinates ? ".s32" : ".f32";
			std::string operands = std::string( destination_operand( shape ) )
			    + ( shape.resident ? "|%resident" : "" ) + ", [%handle, "
			    + ( !shape.partial                  ? coordinate_operand( shape.kind )
			            : shape.integer_coordinates ? "{3, %t1, %t2, %t3}"
			                                        : "{0f3ec00000, %t1, %t2, %t3}" )
			    + "]";
			if ( shape.lod == lod_mode::level )
			{
				operands += shape.partial ? ", 1.0" : ", %t4";
			}
			else if ( shape.lod == lod_mode::gradient )
			{
				operands += shape.partial ? ", {0f3e000000, %t6}, {%t6, %t5}"
				                          : gradient_operands( shape.kind );
			}
			if ( shape.offsets )
			{
				operands += shape.partial ? ", {%o0, %o1, %t2, %t3}"
				                          : offset_operand( shape );
			}
			if ( shape.depth )
			{
				operands += shape.partial ? ", 0.25" : ", %t7";
			}
			object.channel_kind = shape.element;
			auto& item = result.emplace_back( make_form(
			    std::move( spelling ), make_scalar( 'u', 32 ), operands, 64 ) );
			item.declarations = register_declarations;
			item.object = object;
			item.boundaries = fetch_inputs( shape, object );
			item.body = [ shape ]( const form& probe, std::ostream& out )
			{ write_fetch_body( shape, probe, out ); };
			if ( shape.resident )
			{
				item.target = std::max( item.target, 60u );
			}
			item.reference
			    = [ shape ]( const form& probe, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				const bool active = is_active( values, guard_mode );
				auto registers = sentinels;
				if ( shape.result == 'h' )
				{
					for ( auto& word : registers )
					{
						word &= 0xffffu;
					}
				}
				std::uint32_t control = 0;
				if ( integer_gradient_1d( shape ) )
				{
					// On sm_120, integer 1D gradients return four zeros and resident=true
					// for linear, array and mipmapped resources. Pair with a varying control.
					const fetch_shape floating{
					    geometry::d1, lod_mode::gradient, shape.element };
					control = sample( floating, probe.object, values )[ 0 ];
					if ( active )
					{
						registers = results( shape, {} );
					}
				}
				else if ( active )
				{
					const auto fetched = results(
					    shape, sample( shape, probe.object, values ) );
					if ( shape.partial )
					{
						registers[ 0 ] = fetched[ 0 ];
						registers[ 2 ] = fetched[ 2 ];
					}
					else
					{
						registers = fetched;
					}
				}
				return combine( registers, active && shape.resident ) ^ control;
			};
		}

		// Linear filtering is exact in the reference only for 1D and 2D float planes.
		[[nodiscard]] resource texture_for(
		    geometry kind, char element, unsigned variant, bool mipmapped )
		{
			resource object;
			object.kind = resource_kind::array_texture;
			object.channel_kind = element;
			object.contents = element == 'f' && kind != geometry::d3 && !is_cube( kind )
			    ? texel_contents::small_integers
			    : texel_contents::random_bits;
			object.linear_filter = object.contents == texel_contents::small_integers;
			switch ( kind )
			{
			case geometry::d1:
				object.width = 64;
				break;
			case geometry::d2:
				object.width = 16;
				object.height = 8;
				break;
			case geometry::d3:
				object.width = 8;
				object.height = 4;
				object.depth = 4;
				break;
			case geometry::a1d:
				object.width = 32;
				object.depth = 3;
				object.layered = true;
				break;
			case geometry::a2d:
				object.width = 8;
				object.height = 8;
				object.depth = 3;
				object.layered = true;
				break;
			case geometry::cube:
				object.width = 8;
				object.height = 8;
				object.depth = 6;
				object.cubemap = true;
				break;
			case geometry::acube:
				object.width = 4;
				object.height = 4;
				object.depth = 12;
				object.cubemap = true;
				object.layered = true;
				break;
			}
			if ( mipmapped )
			{
				object.levels = kind == geometry::acube ? 2 : 3;
			}
			// Wrap and mirror need normalized coordinates, as do mipmaps and cubemaps.
			constexpr std::array<unsigned, 4> modes{ 3, 0, 1, 2 };
			object.address_mode = modes[ variant % modes.size() ];
			object.normalized_coordinates = mipmapped || is_cube( kind )
			    || object.address_mode == 0 || object.address_mode == 2;
			if ( is_cube( kind ) )
			{
				object.address_mode = 1;
			}
			return object;
		}

		void add_texture_forms( std::vector<form>& result )
		{
			constexpr std::array<char, 3> elements{ 'f', 's', 'u' };
			unsigned variant = 0;
			for ( const auto lod : { lod_mode::implicit, lod_mode::base,
			          lod_mode::level, lod_mode::gradient } )
			{
				const bool mipmapped
				    = lod == lod_mode::level || lod == lod_mode::gradient;
				for ( unsigned kind = 0; kind < geometry_names.size(); ++kind )
				{
					for ( const auto element : elements )
					{
						const auto shape_kind
						    = static_cast<geometry>( kind );
						const auto object = texture_for(
						    shape_kind, element, variant++, mipmapped );
						add_fetch( result,
						    { shape_kind, lod, element, false, false },
						    object );
						if ( shape_kind == geometry::d2
						    || shape_kind == geometry::d3
						    || shape_kind == geometry::a2d )
						{
							add_fetch( result,
							    { shape_kind, lod, element, false,
							        true },
							    object );
						}
					}
				}
			}
			resource buffer;
			buffer.kind = resource_kind::buffer_texture;
			buffer.width = 40;
			for ( const auto lod :
			    { lod_mode::implicit, lod_mode::base, lod_mode::level } )
			{
				for ( const auto element : elements )
				{
					add_fetch(
					    result, { geometry::d1, lod, element, true }, buffer );
				}
				for ( const char half : { 'h', 'p' } )
				{
					fetch_shape shape{ geometry::d1, lod, 'f', true, true };
					shape.result = half;
					shape.offsets = true;
					add_fetch( result, shape, buffer );
				}
			}
			for ( int component = 0; component < 4; ++component )
			{
				for ( const auto element : elements )
				{
					auto object = texture_for(
					    geometry::d2, element, variant++, false );
					object.contents = texel_contents::random_bits;
					object.linear_filter = false;
					for ( const bool resident : { false, true } )
					{
						add_fetch( result,
						    { geometry::d2, lod_mode::implicit, element,
						        false, resident, component },
						    object );
					}
				}
			}
			for ( const auto [ kind, bits ] :
			    { std::pair{ 'u', 8u }, std::pair{ 's', 8u }, std::pair{ 'u', 16u },
			        std::pair{ 's', 16u } } )
			{
				auto object = texture_for( geometry::d2, 'f', 1, false );
				object.contents = texel_contents::random_bits;
				object.linear_filter = false;
				object.normalized_read = true;
				object.channel_bits = bits;
				object.channels = bits == 8 ? 4 : 2;
				const fetch_shape shape{
				    geometry::d2, lod_mode::implicit, 'f', false, false };
				add_fetch( result, shape, object );
				auto& item = result.back();
				item.object.channel_kind = kind;
			}
			// These textures are not sparse, so residency must always be true.
			for ( const auto lod :
			    { lod_mode::implicit, lod_mode::level, lod_mode::gradient } )
			{
				for ( const auto kind : { geometry::d1, geometry::a1d,
				          geometry::cube, geometry::acube } )
				{
					const char element = kind == geometry::cube ? 'u' : 'f';
					add_fetch( result, { kind, lod, element, false, true },
					    texture_for( kind, element, variant++,
					        lod != lod_mode::implicit ) );
				}
			}
			for ( const auto kind : { geometry::a2d, geometry::cube, geometry::acube } )
			{
				for ( int component = 0; component < 4; ++component )
				{
					for ( const auto element : elements )
					{
						auto object = texture_for(
						    kind, element, variant++, false );
						object.contents = texel_contents::random_bits;
						object.linear_filter = false;
						add_fetch( result,
						    { kind, lod_mode::implicit, element, false,
						        false, component },
						    object );
						if ( element == 'f' )
						{
							add_fetch( result,
							    { kind, lod_mode::implicit, element,
							        false, true, component },
							    object );
						}
					}
				}
			}
			// Depth comparison has no effect on CUDA textures.
			for ( const auto lod :
			    { lod_mode::implicit, lod_mode::level, lod_mode::gradient } )
			{
				for ( const auto kind : { geometry::d1, geometry::d2, geometry::d3,
				          geometry::a1d, geometry::a2d } )
				{
					fetch_shape shape{ kind, lod, 'f' };
					shape.offsets = true;
					add_fetch( result, shape,
					    texture_for(
					        kind, 'f', variant++, lod != lod_mode::implicit ) );
				}
			}
			for ( const auto element : { 's', 'u' } )
			{
				fetch_shape shape{ geometry::d2, lod_mode::base, element };
				shape.offsets = true;
				add_fetch( result, shape,
				    texture_for( geometry::d2, element, variant++, false ) );
			}
			{
				fetch_shape shape{
				    geometry::a2d, lod_mode::implicit, 'f', false, true };
				shape.offsets = true;
				add_fetch( result, shape,
				    texture_for( geometry::a2d, 'f', variant++, false ) );
			}
			for ( const auto kind : { geometry::d1, geometry::d2, geometry::a1d,
			          geometry::a2d, geometry::cube, geometry::acube } )
			{
				fetch_shape shape{ kind, lod_mode::implicit, 'f' };
				shape.depth = true;
				add_fetch(
				    result, shape, texture_for( kind, 'f', variant++, false ) );
			}
			for ( const auto [ kind, lod ] :
			    { std::pair{ geometry::d2, lod_mode::level },
			        std::pair{ geometry::cube, lod_mode::level },
			        std::pair{ geometry::a2d, lod_mode::gradient } } )
			{
				fetch_shape shape{ kind, lod, 'f' };
				shape.depth = true;
				add_fetch(
				    result, shape, texture_for( kind, 'f', variant++, true ) );
			}
			for ( const auto kind : { geometry::d2, geometry::a1d } )
			{
				fetch_shape shape{ kind, lod_mode::implicit, 'u' };
				shape.offsets = true;
				shape.depth = true;
				add_fetch(
				    result, shape, texture_for( kind, 'u', variant++, false ) );
			}
			for ( const auto kind :
			    { geometry::d2, geometry::a2d, geometry::cube, geometry::acube } )
			{
				for ( const auto element : elements )
				{
					auto object
					    = texture_for( kind, element, variant++, false );
					object.contents = texel_contents::random_bits;
					object.linear_filter = false;
					fetch_shape shape{
					    kind, lod_mode::implicit, element, false, false, 1 };
					shape.depth = element == 'f';
					shape.offsets = !is_cube( kind );
					add_fetch( result, shape, object );
				}
			}
			for ( const char half : { 'h', 'p' } )
			{
				for ( unsigned kind = 0; kind < geometry_names.size(); ++kind )
				{
					fetch_shape shape{ static_cast<geometry>( kind ),
					    lod_mode::implicit, 'f' };
					shape.result = half;
					const auto object
					    = texture_for( shape.kind, 'f', variant++, false );
					add_fetch( result, shape, object );
					shape.lod = lod_mode::base;
					add_fetch( result, shape, object );
				}
				for ( const auto lod : { lod_mode::level, lod_mode::gradient } )
				{
					const auto mode = variant++;
					for ( unsigned kind = 0; kind < geometry_names.size();
					    ++kind )
					{
						fetch_shape shape{
						    static_cast<geometry>( kind ), lod, 'f' };
						shape.result = half;
						add_fetch( result, shape,
						    texture_for( shape.kind, 'f', mode, true ) );
					}
				}
				fetch_shape shape{
				    geometry::d2, lod_mode::implicit, 'f', false, true };
				shape.result = half;
				shape.offsets = true;
				add_fetch( result, shape,
				    texture_for( geometry::d2, 'f', variant++, false ) );
				auto object = texture_for( geometry::d2, 'f', 1, false );
				object.contents = texel_contents::random_bits;
				object.linear_filter = false;
				object.normalized_read = true;
				object.channel_bits = 8;
				object.channels = 4;
				fetch_shape normalized{ geometry::d2, lod_mode::implicit, 'f' };
				normalized.result = half;
				add_fetch( result, normalized, object );
				result.back().object.channel_kind = 'u';
			}
			// Linear filtering makes it observable that `.s32` fetches bypass the filter.
			for ( const auto lod :
			    { lod_mode::implicit, lod_mode::base, lod_mode::level } )
			{
				for ( const auto kind :
				    { geometry::d2, geometry::d3, geometry::a1d, geometry::a2d } )
				{
					for ( const auto element : elements )
					{
						add_fetch( result, { kind, lod, element, true },
						    texture_for( kind, element, variant++,
						        lod == lod_mode::level ) );
					}
				}
			}
			for ( const auto kind : { geometry::d2, geometry::d3, geometry::a2d } )
			{
				for ( const auto lod : { lod_mode::implicit, lod_mode::level } )
				{
					fetch_shape shape{
					    kind, lod, 'f', true, lod == lod_mode::level };
					shape.offsets = true;
					add_fetch( result, shape,
					    texture_for(
					        kind, 'f', variant++, lod == lod_mode::level ) );
				}
			}
			for ( const char half : { 'h', 'p' } )
			{
				const auto mode = variant++;
				for ( const auto kind :
				    { geometry::d2, geometry::d3, geometry::a1d, geometry::a2d } )
				{
					for ( const auto lod : { lod_mode::implicit, lod_mode::base,
					          lod_mode::level } )
					{
						fetch_shape shape{ kind, lod, 'f', true };
						shape.result = half;
						add_fetch( result, shape,
						    texture_for(
						        kind, 'f', mode, lod == lod_mode::level ) );
					}
				}
			}
			for ( const auto kind :
			    { geometry::d2, geometry::d3, geometry::a1d, geometry::a2d } )
			{
				for ( const auto element : elements )
				{
					add_fetch( result,
					    { kind, lod_mode::gradient, element, true },
					    texture_for( kind, element, variant++, true ) );
				}
				for ( const char half : { 'h', 'p' } )
				{
					fetch_shape shape{
					    kind, lod_mode::gradient, 'f', true, true };
					shape.result = half;
					add_fetch( result, shape,
					    texture_for( kind, 'f', variant++, true ) );
				}
			}
			for ( const char type : { 'f', 's', 'u', 'h', 'p' } )
			{
				const bool half = type == 'h' || type == 'p';
				fetch_shape shape{ geometry::d1, lod_mode::gradient,
				    half ? 'f' : type, true, true };
				shape.result = half ? type : 'w';
				shape.offsets = half || type == 's';
				auto object = texture_for( geometry::d1, shape.element, 2, true );
				object.linear_filter = false;
				add_fetch( result, shape, object );
			}
			// Even with integer coordinates, depth (%t7) needs a float or bit-size register.
			for ( const auto kind : { geometry::d1, geometry::d2, geometry::a2d } )
			{
				fetch_shape shape{ kind, lod_mode::implicit, 'f' };
				shape.depth = kind != geometry::d1;
				shape.resident = shape.depth;
				shape.result = kind == geometry::a2d ? 'h' : 'w';
				shape.gather = kind == geometry::d2 ? 1 : -1;
				shape.offsets = shape.gather >= 0;
				auto object = texture_for( kind, 'f', 1, false );
				object.linear_filter = false;
				add_fetch( result, shape, object, integer_declarations );
			}
			for ( const auto lod : { lod_mode::implicit, lod_mode::base,
			          lod_mode::level, lod_mode::gradient } )
			{
				fetch_shape shape{ geometry::d2, lod, 'f' };
				shape.integer_coordinates = lod == lod_mode::base;
				shape.offsets = shape.integer_coordinates;
				shape.partial = true;
				shape.gather = lod == lod_mode::implicit ? 2 : -1;
				shape.depth = lod == lod_mode::level;
				shape.resident = shape.depth;
				shape.result = shape.depth ? 'h' : 'w';
				auto object
				    = texture_for( shape.kind, 'f', 1, lod != lod_mode::implicit );
				object.linear_filter = false;
				add_fetch( result, shape, object );
			}
			// Immediates outside the ISA range -8..7 still behave like register offsets.
			struct immediate_case
			{
				geometry kind;
				lod_mode lod;
				char element;
				bool integer;
				int gather;
				std::array<std::int32_t, 3> values;
			};
			for ( const auto& [ kind, lod, element, integer, gather, values ] :
			    { immediate_case{
			          geometry::d1, lod_mode::implicit, 'f', false, -1, { -3 } },
			        immediate_case{
			            geometry::d1, lod_mode::level, 'f', false, -1, { 21 } },
			        immediate_case{
			            geometry::d2, lod_mode::implicit, 'f', false, -1, { 7, -8 } },
			        immediate_case{
			            geometry::d2, lod_mode::gradient, 'f', false, -1, { -2, 3 } },
			        immediate_case{ geometry::d3, lod_mode::implicit, 's', false, -1,
			            { 1, -1, 2 } },
			        immediate_case{
			            geometry::a1d, lod_mode::implicit, 'f', false, -1, { 11 } },
			        immediate_case{
			            geometry::a2d, lod_mode::implicit, 'u', false, -1, { -5, 0 } },
			        immediate_case{
			            geometry::a2d, lod_mode::level, 'u', true, -1, { 1, -2 } },
			        immediate_case{
			            geometry::d2, lod_mode::implicit, 'f', false, 2, { 31, -32 } },
			        immediate_case{ geometry::a2d, lod_mode::implicit, 's', false, 0,
			            { -7, 12 } } } )
			{
				fetch_shape shape{ kind, lod, element, integer, false, gather };
				shape.offsets = true;
				shape.immediate_offsets = true;
				shape.immediates = values;
				auto object = texture_for(
				    kind, element, variant++, lod != lod_mode::implicit );
				if ( gather >= 0 )
				{
					object.contents = texel_contents::random_bits;
					object.linear_filter = false;
				}
				add_fetch( result, shape, object );
			}
		}

		// Compile-only: CUDA cannot create multisample textures.
		void add_multisample_forms( std::vector<form>& result )
		{
			for ( const std::string_view kind : { ".2dms", ".a2dms" } )
			{
				auto& partial = result.emplace_back( make_form(
				    "tex" + std::string( kind ) + ".v4.f32.s32",
				    make_scalar( 'u', 32 ),
				    "{_, %t9, _, %t11}|%resident, [%handle, {%t0, %t1, %t2, %t3}], "
				    "{-8, %o1}",
				    64 ) );
				partial.declarations = integer_declarations;
				partial.doc_derived = true;
				partial.body = []( const form& probe, std::ostream& out )
				{ write_fetch_body( {}, probe, out ); };
				for ( const std::string_view lod : { "", ".base" } )
				{
					for ( const char element : { 'f', 's', 'u', 'h', 'p' } )
					{
						for ( const bool extended : { false, true } )
						{
							if ( extended
							    && ( lod.empty() ? element == 'u'
							                     : element != 'u' ) )
							{
								continue;
							}
							fetch_shape shape{ geometry::d2,
							    lod_mode::implicit,
							    element == 'h' || element == 'p'
							        ? 'f'
							        : element };
							shape.result
							    = element == 'h' || element == 'p'
							    ? element
							    : 'w';
							auto spelling = std::string( "tex" )
							    + std::string( lod )
							    + std::string( kind ) + "."
							    + std::string( element_name( shape ) )
							    + ".s32";
							auto operands
							    = std::string(
							          destination_operand( shape ) )
							    + ( extended ? "|%resident" : "" )
							    + ", [%handle, {%t0, %t1, %t2, %t3}]"
							    + ( extended ? ", {%o0, %o1}" : "" );
							auto& item = result.emplace_back(
							    make_form( std::move( spelling ),
							        make_scalar( 'u', 32 ), operands,
							        64 ) );
							item.declarations
							    = std::string( declarations );
							item.doc_derived = true;
							item.body = [ shape ]( const form& probe,
							                std::ostream& out )
							{ write_fetch_body( shape, probe, out ); };
						}
					}
				}
			}
		}

		// Dimension queries beyond the mip chain read 0 on sm_120.
		void add_query_forms( std::vector<form>& result )
		{
			// ISA §9.7.12.5 unified mode: the .u64 register addresses a .texref.
			// Not a runtime test: ordinary CUDA objects fault (CUDA_ERROR_INVALID_HANDLE).
			for ( const auto* name :
			    { "channel_data_type", "channel_order", "normalized_coords",
			        "array_size", "num_mipmap_levels", "num_samples", "filter_mode",
			        "addr_mode_0", "addr_mode_1", "addr_mode_2" } )
			{
				auto& item = result.emplace_back(
				    make_form( std::string( "txq." ) + name + ".b32",
				        make_scalar( 'u', 32 ), "%d, [%handle]", 32 ) );
				item.doc_derived = true;
				item.declarations = "\t.reg .b64 %handle;\n";
				item.body = []( const form& probe, std::ostream& out )
				{
					out << "\tld.param.u64 %handle, [payload];\n";
					write_standard_body( probe, out );
				};
			}
			resource object;
			object.kind = resource_kind::array_texture;
			object.width = 16;
			object.height = 8;
			object.depth = 4;
			object.levels = 3;
			object.normalized_coordinates = true;
			enum class query_level : std::uint8_t
			{
				base,
				dynamic,
				literal,
			};
			for ( const auto level :
			    { query_level::base, query_level::dynamic, query_level::literal } )
			{
				for ( unsigned attribute = 0; attribute < 3; ++attribute )
				{
					constexpr std::array<std::string_view, 3> names{
					    ".width", ".height", ".depth" };
					auto spelling
					    = std::string(
					          level == query_level::base ? "txq" : "txq.level" )
					    + std::string( names[ attribute ] ) + ".b32";
					const auto operands = level == query_level::base
					    ? "%d, [%handle]"
					    : level == query_level::literal ? "%d, [%handle], 1"
					                                    : "%d, [%handle], %a";
					auto& item
					    = result.emplace_back( make_form( std::move( spelling ),
					        make_scalar( 'u', 32 ), operands, 32 ) );
					item.declarations = "\t.reg .b64 %handle;\n";
					item.object = object;
					item.body
					    = [ level ]( const form& probe, std::ostream& out )
					{
						out << "\tld.param.u64 %handle, [payload];\n";
						if ( level == query_level::dynamic )
						{
							out << "\tand.b32 %a, %a, 7;\n";
						}
						write_standard_body( probe, out );
					};
					std::vector<input> inputs;
					for ( std::uint64_t value = 0; value < 8; ++value )
					{
						inputs.push_back( { value, 0, 0, 0 } );
						inputs.push_back( { value, 0, 0, 1 } );
					}
					item.boundaries = std::move( inputs );
					item.reference = lane_reference(
					    [ attribute, level ]( const form& probe,
					        const input& values, std::size_t ) -> std::uint64_t
					    {
						    const auto selected
						        = level == query_level::dynamic
						        ? static_cast<unsigned>( values.a & 7 )
						        : level == query_level::literal ? 1u
						                                        : 0u;
						    if ( selected >= probe.object.levels )
						    {
							    return 0;
						    }
						    return level_extent(
						        probe.object, selected )[ attribute ];
					    } );
				}
			}
		}

		// istypep returns false for object handles, which are not opaque variables.
		void add_type_test_forms( std::vector<form>& result )
		{
			constexpr std::array<std::string_view, 3> names{
			    "texref", "samplerref", "surfref" };
			for ( const auto name : names )
			{
				for ( const bool surface : { false, true } )
				{
					auto& item = result.emplace_back(
					    make_form( "istypep." + std::string( name ),
					        make_scalar( 'u', 64 ), "%d, %handle", 1 ) );
					item.declarations = "\t.reg .b64 %handle;\n";
					item.object.kind = surface ? resource_kind::surface
					                           : resource_kind::array_texture;
					item.object.width = 8;
					item.object.height = 8;
					item.body = []( const form& probe, std::ostream& out )
					{
						out << "\tld.param.u64 %handle, [payload];\n";
						write_standard_body( probe, out );
					};
					item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
					item.reference = lane_reference(
					    []( const form&, const input&,
					        std::size_t ) -> std::uint64_t { return 0; } );
				}
			}
		}
	}

	std::vector<form> texture_forms()
	{
		std::vector<form> result;
		add_texture_forms( result );
		add_query_forms( result );
		add_type_test_forms( result );
		add_multisample_forms( result );
		return result;
	}
}
