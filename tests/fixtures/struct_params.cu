#include <cstdint>

struct particle
{
	float position[ 3 ];
	std::int32_t id;
	double mass;
	std::uint8_t flags[ 3 ];
	std::int16_t level;
};

struct table
{
	std::uint32_t values[ 16 ];
};

// Contrast dynamic indexing of a by-value array with an address-taken grid constant.
extern "C" __global__ void struct_params( particle body, table weights,
    const __grid_constant__ table lookup, float scale, double offset, std::uint32_t* output,
    std::uint32_t count )
{
	const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
	if ( index >= count )
	{
		return;
	}
	const std::uint32_t* row = &lookup.values[ 0 ];
	const std::uint32_t mixed = weights.values[ index % 16 ] ^ row[ index * 7 % 16 ];
	output[ index * 4 ] = mixed;
	output[ index * 4 + 1 ] = __float_as_uint( body.position[ index % 3 ] * scale );
	output[ index * 4 + 2 ]
	    = static_cast<std::uint32_t>( static_cast<std::int64_t>( body.mass * offset ) )
	    + static_cast<std::uint32_t>( body.id );
	output[ index * 4 + 3 ]
	    = body.flags[ index % 3 ] + static_cast<std::uint32_t>( body.level );
}

__global__ void scaled_values(
    const float* input, float scale, double bias, std::uint32_t* output, std::uint32_t count )
{
	const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
	if ( index < count )
	{
		output[ index ]
		    = __float_as_uint( static_cast<float>( input[ index ] * bias ) * scale );
	}
}
