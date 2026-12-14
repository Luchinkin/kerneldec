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

static __device__ inline std::uint64_t kd_to_global(std::uint64_t address)
{
    return static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(address)));
}

template <typename T>
static __device__ inline T* kd_shared(std::uint64_t address)
{
    return static_cast<T*>(__cvta_shared_to_generic(address));
}

__device__ std::uint32_t kd_f0(std::uint32_t kd_p0, std::uint32_t kd_p1);

__device__ std::uint32_t kd_f0(std::uint32_t kd_p0, std::uint32_t kd_p1)
{
    return (((kd_p1 ^ kd_p0) * 2654435761u) + (kd_p0 >> 7u));
}

extern "C" __global__ void block_reduce_mix(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint32_t kd_p2)
{
    __shared__ alignas(4) std::uint8_t kd_s0[1024];

    std::uint32_t r11 = kd_f0(kd_global_array<std::uint32_t>{kd_to_global(kd_p0)}[(blockIdx.x * blockDim.x) + threadIdx.x], kd_p2);
    std::uint32_t r3 = static_cast<std::uint32_t>(static_cast<std::uint64_t>(__cvta_generic_to_shared(kd_s0))) + (threadIdx.x << 2u);
    *kd_shared<std::uint32_t>(static_cast<std::uint64_t>(r3)) = r11;
    __syncthreads();
    std::uint32_t r20 = blockDim.x >> 1u;
    while (r20 != 0u)
    {
        if (threadIdx.x < r20)
        {
            std::uint32_t r17 = *kd_shared<const std::uint32_t>(static_cast<std::uint64_t>(r3 + (r20 << 2u)));
            *kd_shared<std::uint32_t>(static_cast<std::uint64_t>(r3)) = *kd_shared<const std::uint32_t>(static_cast<std::uint64_t>(r3)) + r17;
        }
        __syncthreads();
        r20 = r20 >> 1u;
    }
    if (threadIdx.x != 0u) return;
    std::uint32_t r19 = *kd_shared<const std::uint32_t>(static_cast<std::uint64_t>(__cvta_generic_to_shared(kd_s0)));
    kd_global_array<std::uint32_t>{kd_to_global(kd_p1)}.store(blockIdx.x, r19);
}
