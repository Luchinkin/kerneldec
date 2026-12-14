#include <cstdint>

static __device__ inline std::uint64_t kd_to_global(std::uint64_t address)
{
    return static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(address)));
}

template <typename T>
static __device__ inline T* kd_global(std::uint64_t address)
{
    return static_cast<T*>(__cvta_global_to_generic(address));
}

extern "C" __global__ void thrust_transform(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint32_t kd_p3)
{
    std::uint64_t rd1 = kd_to_global(kd_p0);
    std::uint64_t rd2 = static_cast<std::uint64_t>(blockIdx.x) * 64u;
    if ((threadIdx.x != 0u) | (rd2 >= static_cast<std::uint64_t>(kd_p3))) return;
    std::uint32_t r5 = kd_p3 - static_cast<std::uint32_t>(rd2);
    std::uint32_t r6 = (r5 < 64u ? r5 : std::uint32_t{64u});
    std::uint64_t rd3 = static_cast<std::uint64_t>(r6);
    if (r6 == 0u) return;
    std::uint64_t rd35 = rd2 << 2u;
    std::uint64_t rd50 = rd1 + rd35;
    std::uint64_t rd49 = kd_to_global(kd_p1) + rd35;
    std::uint64_t rd48 = kd_to_global(kd_p2) + rd35;
    std::uint64_t rd7 = static_cast<std::uint64_t>(static_cast<std::uint32_t>(rd3) << 2u) + std::uint64_t{18446744073709551612ull};
    std::uint64_t rd8 = ((rd7 >> 2u) + 1u) & 3u;
    if (rd8 != 0u)
    {
        std::uint64_t rd44 = 0u - rd8;
        do
        {
            std::uint32_t r9 = *kd_global<const std::uint32_t>(rd49);
            std::uint32_t r11 = *kd_global<const std::uint32_t>(rd50);
            *kd_global<std::uint32_t>(rd48) = (((r9 >> 7u) ^ r11) * 2654435761u) + ((r11 << 5u) ^ r9);
            rd50 = rd50 + 4u;
            rd49 = rd49 + 4u;
            rd48 = rd48 + 4u;
            rd44 = rd44 + 1u;
        } while (rd44 != 0u);
    }
    if (rd7 < 12u) return;
    std::uint64_t rd51 = (rd1 + ((rd2 + rd3) << 2u)) - rd50;
    do
    {
        std::uint32_t r16 = *kd_global<const std::uint32_t>(rd49);
        std::uint32_t r18 = *kd_global<const std::uint32_t>(rd50);
        *kd_global<std::uint32_t>(rd48) = (((r16 >> 7u) ^ r18) * 2654435761u) + ((r18 << 5u) ^ r16);
        std::uint32_t r23 = *kd_global<const std::uint32_t>(rd49 + 4u);
        std::uint32_t r25 = *kd_global<const std::uint32_t>(rd50 + 4u);
        *kd_global<std::uint32_t>(rd48 + 4u) = (((r23 >> 7u) ^ r25) * 2654435761u) + ((r25 << 5u) ^ r23);
        std::uint32_t r30 = *kd_global<const std::uint32_t>(rd49 + 8u);
        std::uint32_t r32 = *kd_global<const std::uint32_t>(rd50 + 8u);
        *kd_global<std::uint32_t>(rd48 + 8u) = (((r30 >> 7u) ^ r32) * 2654435761u) + ((r32 << 5u) ^ r30);
        std::uint32_t r37 = *kd_global<const std::uint32_t>(rd49 + 12u);
        std::uint32_t r39 = *kd_global<const std::uint32_t>(rd50 + 12u);
        *kd_global<std::uint32_t>(rd48 + 12u) = (((r37 >> 7u) ^ r39) * 2654435761u) + ((r39 << 5u) ^ r37);
        rd51 = rd51 + std::uint64_t{18446744073709551600ull};
        rd50 = rd50 + 16u;
        rd49 = rd49 + 16u;
        rd48 = rd48 + 16u;
    } while (rd51 != 0u);
    return;
}
