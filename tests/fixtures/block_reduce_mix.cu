#include <cstdint>

__device__ __noinline__ std::uint32_t mix( std::uint32_t value, std::uint32_t salt )
{
	return ( value ^ salt ) * 2654435761u + ( value >> 7 );
}

extern "C" __global__ void block_reduce_mix(
    const std::uint32_t* input, std::uint32_t* output, std::uint32_t salt )
{
	__shared__ std::uint32_t partial[ 256 ];
	const std::uint32_t lane = threadIdx.x;
	partial[ lane ] = mix( input[ blockIdx.x * blockDim.x + lane ], salt );
	__syncthreads();
	for ( std::uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2 )
	{
		if ( lane < stride )
		{
			partial[ lane ] += partial[ lane + stride ];
		}
		__syncthreads();
	}
	if ( lane == 0 )
	{
		output[ blockIdx.x ] = partial[ 0 ];
	}
}
