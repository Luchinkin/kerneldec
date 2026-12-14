#include <cstdint>

extern "C" __global__ void __launch_bounds__(64) triton_masked(void* kd_p0, void* kd_p1, void* kd_p2, std::uint32_t kd_p3, void* kd_p4, void* kd_p5)
{
    std::uint32_t r9 = (blockIdx.x << 6u) | (threadIdx.x & 63u);
    bool p1 = r9 < kd_p3;
    std::uint64_t rd7 = static_cast<std::uint64_t>(r9) * 4u;
    std::uint32_t r1 = std::uint32_t{0u};
    if (p1) r1 = *static_cast<const std::uint32_t*>(__cvta_global_to_generic(reinterpret_cast<std::uint64_t>(kd_p0) + rd7));
    std::uint32_t r2 = std::uint32_t{0u};
    if (p1) r2 = *static_cast<const std::uint32_t*>(__cvta_global_to_generic(reinterpret_cast<std::uint64_t>(kd_p1) + rd7));
    std::uint32_t r12 = (((r2 >> 7u) ^ r1) * 33u) + r9;
    std::uint32_t r3 = (r1 < r2 ? (r12 + r2) : (r12 ^ (r1 << 3u)));
    if (p1) *static_cast<std::uint32_t*>(__cvta_global_to_generic(reinterpret_cast<std::uint64_t>(kd_p2) + rd7)) = r3;
}
