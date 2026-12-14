#include <cub/block/block_scan.cuh>

extern "C" __global__ void cub_block_scan(
    const unsigned* a, const unsigned* b, unsigned* out, unsigned n )
{
	constexpr unsigned block_size = 64;
	using scan = cub::BlockScan<unsigned, block_size>;
	__shared__ scan::TempStorage storage;
	const auto i = static_cast<unsigned long long>( blockIdx.x ) * block_size + threadIdx.x;
	const unsigned value = i < n ? a[ i ] ^ b[ i ] : 0u;
	unsigned sum;
	scan( storage ).InclusiveSum( value, sum );
	if ( i < n )
	{
		out[ i ] = sum;
	}
}
