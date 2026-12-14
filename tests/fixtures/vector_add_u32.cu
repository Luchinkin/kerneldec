#include <cstdint>

extern "C" __global__ void vector_add_u32( const std::uint32_t* left, const std::uint32_t* right,
    std::uint32_t* output, std::uint32_t count )
{
	const auto index = static_cast<std::uint64_t>( blockIdx.x ) * blockDim.x + threadIdx.x;

	if ( index < count )
	{
		output[ index ] = left[ index ] + right[ index ];
	}
}
