#include <cstdint>

extern "C" __global__ void loop_shapes(
    const unsigned* a, const unsigned* b, unsigned* out, unsigned n )
{
	const auto i = static_cast<std::uint64_t>( blockIdx.x ) * blockDim.x + threadIdx.x;
	if ( i >= n )
	{
		return;
	}

	const unsigned x = a[ i ];
	const unsigned y = b[ i ];
	unsigned value = ( x ^ y ) + static_cast<unsigned>( i );
	const int count = static_cast<int>( x & 31u ) - static_cast<int>( ~y & 31u );
#pragma unroll 1
	for ( int j = 0; j < count; ++j )
	{
		value = value * 33u ^ static_cast<unsigned>( j );
	}

	const unsigned end = 2u + 3u * ( y & 31u );
#pragma unroll 1
	for ( unsigned j = 2; j < end; j += 3 )
	{
		value = value * 17u ^ j;
	}

	unsigned remaining = ( x >> 6 ) & 31u;
#pragma unroll 1
	while ( remaining != 0 )
	{
		value = value * 5u ^ remaining;
		--remaining;
	}

	const unsigned limit = ( x >> 11 ) & 31u;
	unsigned bit = 0;
#pragma unroll 1
	for ( ; bit < limit; ++bit )
	{
		if ( ( y & ( 1u << bit ) ) == 0 )
		{
			break;
		}
		value = value * 13u + bit;
	}
	value ^= bit;

	const unsigned rows = ( x >> 16 ) & 31u;
	const unsigned columns = ( y >> 5 ) & 31u;
#pragma unroll 1
	for ( unsigned row = 0; row < rows; ++row )
	{
		value = value * 7u + row;
#pragma unroll 1
		for ( unsigned column = 0; column < columns; ++column )
		{
			value = value * 11u ^ column;
		}
	}
	out[ i ] = value;
}
