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

extern "C" __global__ void loop_shapes(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint32_t kd_p3)
{
    std::uint64_t index_x = (static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x)) + static_cast<std::uint64_t>(threadIdx.x);
    if (index_x >= static_cast<std::uint64_t>(kd_p3)) return;
    std::uint64_t rd9 = index_x << 2u;
    std::uint32_t r1 = *kd_global<const std::uint32_t>(kd_to_global(kd_p1) + rd9);
    std::uint32_t r2 = *kd_global<const std::uint32_t>(kd_to_global(kd_p0) + rd9);
    std::uint32_t r72 = (r1 ^ r2) + static_cast<std::uint32_t>(index_x);
    std::uint32_t r4 = r1 & 31u;
    std::uint32_t r5 = (r2 & 31u) - (r4 ^ 31u);
    for (std::uint32_t r67 = std::uint32_t{0u}; static_cast<std::int32_t>(r67) < static_cast<std::int32_t>(r5); ++r67)
    {
        r72 = (r72 * 33u) ^ r67;
    }
    std::uint32_t r11 = (r4 * 3u) + 2u;
    for (std::uint32_t r70 = std::uint32_t{2u}; r70 < r11; r70 += 3u)
    {
        r72 = (r72 * 17u) ^ r70;
    }
    std::uint32_t r73 = (r2 >> 6u) & 31u;
    while (r73 != 0u)
    {
        r72 = (r72 * 5u) ^ r73;
        r73 = r73 + 4294967295u;
    }
    std::uint32_t r23 = (r2 >> 11u) & 31u;
    std::uint32_t r79{};
    for (r79 = std::uint32_t{0u}; r79 < r23; ++r79)
    {
        if ((((r79 < 32u ? 1u << r79 : 0u)) & r1) == 0u) break;
        r72 = (r72 * 13u) + r79;
    }
    std::uint32_t r84 = r79 ^ r72;
    std::uint32_t r31 = (r2 >> 16u) & 31u;
    std::uint32_t r32 = (r1 >> 5u) & 31u;
    for (std::uint32_t r80 = std::uint32_t{0u}; r80 < r31; ++r80)
    {
        r84 = (r84 * 7u) + r80;
        for (std::uint32_t r82 = std::uint32_t{0u}; r82 < r32; ++r82)
        {
            r84 = (r84 * 11u) ^ r82;
        }
    }
    *kd_global<std::uint32_t>(kd_to_global(kd_p2) + rd9) = r84;
}
