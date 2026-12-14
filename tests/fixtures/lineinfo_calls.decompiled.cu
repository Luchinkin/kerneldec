#include <cstdint>

#include <cstring>

template <typename T>
struct kd_global_array
{
    std::uint64_t base;
    __device__ inline T operator[](std::uint64_t index) const
    {
        const std::uint64_t address = base + index * sizeof(T);
        T value;
        memcpy(&value, static_cast<const void*>(__cvta_global_to_generic(address)), sizeof(value));
        return value;
    }
    __device__ inline void store(std::uint64_t index, T value) const
    {
        const std::uint64_t address = base + index * sizeof(T);
        memcpy(static_cast<void*>(__cvta_global_to_generic(address)), &value, sizeof(value));
    }
};

__device__ std::uint32_t kd_f0(std::uint32_t kd_p0, std::uint32_t kd_p1);
__device__ std::uint32_t kd_f1(std::uint32_t kd_p0, std::uint32_t kd_p1);
__device__ std::uint32_t kd_f2(std::uint32_t kd_p0, std::uint32_t kd_p1);

__device__ std::uint32_t kd_f0(std::uint32_t kd_p0, std::uint32_t kd_p1)
{
    return (static_cast<std::uint32_t>(__funnelshift_l(kd_p0, kd_p0, std::uint32_t{5u})) ^ kd_p1);
}

__device__ std::uint32_t kd_f1(std::uint32_t kd_p0, std::uint32_t kd_p1)
{
    return ((kd_p0 * 2654435761u) + kd_p1);
}

__device__ std::uint32_t kd_f2(std::uint32_t kd_p0, std::uint32_t kd_p1)
{
    return (kd_p1 - (kd_p0 >> 3u));
}

__global__ void __launch_bounds__(128, 2) lineinfo_calls(unsigned int const* kd_a0, unsigned int* kd_a1, unsigned int kd_a2, unsigned int kd_a3)
{
    const std::uint64_t kd_p0 = reinterpret_cast<std::uint64_t>(kd_a0);
    const std::uint64_t kd_p1 = reinterpret_cast<std::uint64_t>(kd_a1);
    const std::uint32_t kd_p2 = static_cast<std::uint32_t>(kd_a2);
    const std::uint32_t kd_p3 = static_cast<std::uint32_t>(kd_a3);
    std::uint32_t index_x = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index_x >= kd_p2) return;
    std::uint64_t rd1 = static_cast<std::uint64_t>(index_x);
    std::uint32_t r16 = kd_global_array<std::uint32_t>{static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(kd_p0)))}[index_x];
    std::uint32_t r19 = r16 - (static_cast<std::uint32_t>((static_cast<std::uint64_t>(r16) * 2863311531u) >> 33u) * 3u);
    std::uint64_t rd11 = (r19 == 1u ? reinterpret_cast<std::uint64_t>(&kd_f1) : reinterpret_cast<std::uint64_t>(&kd_f2));
    std::uint64_t rd13 = (r19 == 0u ? reinterpret_cast<std::uint64_t>(&kd_f0) : rd11);
    std::uint32_t r20 = reinterpret_cast<std::uint32_t (*)(std::uint32_t, std::uint32_t)>(rd13)(r16, kd_p3);
    std::uint16_t rs1 = static_cast<std::uint16_t>(static_cast<std::uint32_t>(static_cast<std::uint16_t>(r20)) & std::uint32_t{7u});
    if (static_cast<std::int16_t>(rs1) > 2)
    {
        if (static_cast<std::int16_t>(rs1) > 4)
        {
            if (rs1 == std::uint16_t{5u})
            {
                r20 = r20 >> 2u;
            }
            else if (rs1 == std::uint16_t{6u})
            {
                r20 = r20 << 1u;
            }
        }
        else if (rs1 == std::uint16_t{3u})
        {
            r20 = r20 + 4294967219u;
        }
        else if (rs1 == std::uint16_t{4u})
        {
            r20 = ~r20;
        }
    }
    else if (rs1 == std::uint16_t{0u})
    {
        r20 = r20 + 11u;
    }
    else if (rs1 == std::uint16_t{1u})
    {
        r20 = r20 ^ 23130u;
    }
    else if (rs1 == std::uint16_t{2u})
    {
        r20 = r20 * 3u;
    }
    std::uint64_t rd16 = static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(kd_p1))) + (rd1 << 2u);
    *static_cast<std::uint32_t*>(__cvta_global_to_generic(rd16)) = r20;
}
