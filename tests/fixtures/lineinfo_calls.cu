#include <cstdint>

using transform = std::uint32_t ( * )( std::uint32_t, std::uint32_t );

__device__ __noinline__ std::uint32_t rotate_mix( std::uint32_t value, std::uint32_t salt )
{
	return ( ( value << 5 ) | ( value >> 27 ) ) ^ salt;
}

__device__ __noinline__ std::uint32_t multiply_mix( std::uint32_t value, std::uint32_t salt )
{
	return value * 2654435761u + salt;
}

__device__ __noinline__ std::uint32_t subtract_mix( std::uint32_t value, std::uint32_t salt )
{
	return salt - ( value >> 3 );
}

__global__ void __launch_bounds__( 128, 2 ) lineinfo_calls(
	const std::uint32_t* input, std::uint32_t* output, std::uint32_t count, std::uint32_t salt )
{
	const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
	if ( index >= count )
	{
		return;
	}
	const std::uint32_t value = input[ index ];
	transform selected;
	switch ( value % 3 )
	{
	case 0:
		selected = rotate_mix;
		break;
	case 1:
		selected = multiply_mix;
		break;
	default:
		selected = subtract_mix;
		break;
	}
	std::uint32_t result = selected( value, salt );
	switch ( result & 7 )
	{
	case 0:
		result += 11;
		break;
	case 1:
		result ^= 0x5a5a;
		break;
	case 2:
		result *= 3;
		break;
	case 3:
		result -= 77;
		break;
	case 4:
		result = ~result;
		break;
	case 5:
		result >>= 2;
		break;
	case 6:
		result <<= 1;
		break;
	default:
		break;
	}
	output[ index ] = result;
}
