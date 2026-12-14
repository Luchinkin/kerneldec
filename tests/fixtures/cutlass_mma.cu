#include <cutlass/gemm/thread/mma.h>

#include <cstdint>

extern "C" __global__ void cutlass_mma(
    const std::uint32_t* a, const std::uint32_t* b, std::uint32_t* out, std::uint32_t n )
{
	const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= n )
	{
		return;
	}

	using layout = cutlass::layout::RowMajor;
	using mma = cutlass::gemm::thread::Mma<cutlass::gemm::GemmShape<2, 2, 2>, float, layout,
	    float, layout, float, layout>;
	const auto x = a[ i ];
	const auto y = b[ i ];
	mma::FragmentA left;
	mma::FragmentB right;
	for ( int j = 0; j < 4; ++j )
	{
		left[ j ] = static_cast<float>( ( x >> ( 8 * j ) ) & 255u );
		right[ j ] = static_cast<float>( ( y >> ( 8 * j ) ) & 255u );
	}

	mma::FragmentC result;
	mma{}( result, left, right, left );
	std::uint32_t checksum = 0;
	for ( int j = 0; j < 4; ++j )
	{
		checksum = checksum * 257u + static_cast<std::uint32_t>( result[ j ] );
	}
	out[ i ] = checksum;
}
