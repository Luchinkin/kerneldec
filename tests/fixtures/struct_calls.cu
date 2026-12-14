#include <cstdint>

struct triple
{
	std::uint32_t x, y, z;
};

struct quad
{
	float a, b, c, d;
};

struct wide
{
	std::uint64_t lo;
	std::uint32_t mid;
	double hi;
};

using triple_transform = triple ( * )( triple, std::uint32_t );

__device__ __noinline__ triple rotate_triple( triple value, std::uint32_t salt )
{
	return triple{ value.y ^ salt, value.z + salt, value.x * 3u };
}

__device__ __noinline__ triple mix_triple( triple value, std::uint32_t salt )
{
	return triple{ value.z - salt, value.x ^ ( value.y >> 3 ), value.y * salt + 1u };
}

__device__ __noinline__ quad blend_quad( quad left, quad right )
{
	return quad{ left.a + right.d, left.b * right.c, left.c - right.b, left.d + right.a };
}

__device__ __noinline__ wide widen( triple value, wide base )
{
	return wide{
	    base.lo + value.x, base.mid ^ value.y, base.hi * static_cast<double>( value.z ) };
}

__global__ void struct_calls(
    const std::uint32_t* input, std::uint32_t* output, std::uint32_t count )
{
	const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
	if ( index >= count )
	{
		return;
	}
	const std::uint32_t word = input[ index ];
	const triple value{ word, word * 7u, word + 5u };
	const triple_transform transform = ( word & 1u ) != 0 ? rotate_triple : mix_triple;
	const triple turned = transform( value, index );
	const quad mixed = blend_quad(
	    quad{ 1.5f * static_cast<float>( turned.x & 0xffffu ), static_cast<float>( word >> 24 ),
	        -0.25f * static_cast<float>( turned.z & 0xffu ),
	        static_cast<float>( turned.y & 0xffu ) },
	    quad{ 0.5f, static_cast<float>( turned.z & 0xffffu ), 3.0f,
	        static_cast<float>( index ) } );
	const wide grown = widen( turned,
	    wide{ 0x100000000ull * index + word, turned.z,
	        static_cast<double>( word & 0xfffu ) / 8.0 } );
	std::uint32_t* row = output + 10u * index;
	row[ 0 ] = turned.x;
	row[ 1 ] = turned.y;
	row[ 2 ] = turned.z;
	row[ 3 ] = __float_as_uint( mixed.a );
	row[ 4 ] = __float_as_uint( mixed.b );
	row[ 5 ] = __float_as_uint( mixed.c );
	row[ 6 ] = __float_as_uint( mixed.d );
	row[ 7 ]
	    = static_cast<std::uint32_t>( grown.lo >> 32 ) ^ static_cast<std::uint32_t>( grown.lo );
	row[ 8 ] = grown.mid;
	row[ 9 ] = static_cast<std::uint32_t>( __double_as_longlong( grown.hi ) >> 20 );
}
