#include <thrust/execution_policy.h>
#include <thrust/transform.h>

struct mix_words
{
	__host__ __device__ unsigned operator()( unsigned x, unsigned y ) const
	{
		return ( x ^ ( y >> 7 ) ) * 2654435761u + ( y ^ ( x << 5 ) );
	}
};

extern "C" __global__ void thrust_transform(
    const unsigned* a, const unsigned* b, unsigned* out, unsigned n )
{
	constexpr unsigned block_size = 64;
	const auto first = static_cast<unsigned long long>( blockIdx.x ) * block_size;
	if ( threadIdx.x == 0 && first < n )
	{
		const unsigned remaining = n - static_cast<unsigned>( first );
		const unsigned count = remaining < block_size ? remaining : block_size;
		thrust::transform( thrust::seq, a + first, a + first + count, b + first,
		    out + first, mix_words{} );
	}
}
