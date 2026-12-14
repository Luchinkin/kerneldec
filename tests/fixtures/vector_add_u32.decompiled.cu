#include <cstdint>

template <typename T>
static __device__ inline T* kd_global(std::uint64_t address)
{
    return static_cast<T*>(__cvta_global_to_generic(address));
}

static __device__ inline std::uint64_t kd_to_global(std::uint64_t address)
{
    return static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(address)));
}

extern "C" __global__ void vector_add_u32(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint32_t kd_p3)
{
    std::uint64_t index_x = (static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x)) + static_cast<std::uint64_t>(threadIdx.x);
    if (index_x >= static_cast<std::uint64_t>(kd_p3)) return;
    std::uint64_t rd9 = index_x << 2u;
    std::uint32_t r6 = *kd_global<const std::uint32_t>(kd_to_global(kd_p1) + rd9) + *kd_global<const std::uint32_t>(kd_to_global(kd_p0) + rd9);
    *kd_global<std::uint32_t>(kd_to_global(kd_p2) + rd9) = r6;
}
