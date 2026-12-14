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

extern "C" __global__ void cutlass_mma(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint32_t kd_p3)
{
    std::uint32_t index_x = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index_x >= kd_p3) return;
    std::uint64_t rd6 = static_cast<std::uint64_t>(index_x) * 4u;
    std::uint32_t r6 = *kd_global<const std::uint32_t>(kd_to_global(kd_p0) + rd6);
    float f1 = __uint2float_rn(r6 & 255u);
    std::uint32_t r8 = *kd_global<const std::uint32_t>(kd_to_global(kd_p1) + rd6);
    float f2 = __uint2float_rn(r8 & 255u);
    float f3 = __uint2float_rn((r6 >> 8u) & 255u);
    float f4 = __uint2float_rn((r8 >> 8u) & 255u);
    float f5 = __uint2float_rn((r6 >> 16u) & 255u);
    float f6 = __uint2float_rn((r8 >> 16u) & 255u);
    float f7 = __uint2float_rn(r6 >> 24u);
    float f8 = __uint2float_rn(r8 >> 24u);
    std::uint32_t r21 = static_cast<std::uint32_t>(__float2uint_rz(__fmaf_rn(f3, f8, __fmaf_rn(f1, f4, f3))));
    std::uint32_t r22 = (static_cast<std::uint32_t>(__float2uint_rz(__fmaf_rn(f3, f6, __fmaf_rn(f1, f2, f1)))) * 257u) + r21;
    std::uint32_t r24 = (r22 * 257u) + static_cast<std::uint32_t>(__float2uint_rz(__fmaf_rn(f7, f6, __fmaf_rn(f5, f2, f5))));
    std::uint32_t r25 = static_cast<std::uint32_t>(__float2uint_rz(__fmaf_rn(f7, f8, __fmaf_rn(f5, f4, f7))));
    std::uint32_t r26 = (r24 * 257u) + r25;
    *kd_global<std::uint32_t>(kd_to_global(kd_p2) + rd6) = r26;
}
