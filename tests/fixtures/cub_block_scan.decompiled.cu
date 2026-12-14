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

template <typename T>
static __device__ inline T* kd_shared(std::uint64_t address)
{
    return static_cast<T*>(__cvta_shared_to_generic(address));
}

static __device__ inline std::uint32_t kd_shfl_up(std::uint32_t mask, std::uint32_t value, std::uint32_t b, std::uint32_t c, std::uint32_t lane, bool* in_range)
{
    const std::uint32_t offset = b & 31u;
    const std::uint32_t segment = (c >> 8) & 31u;
    const std::uint32_t bound = (lane & segment) | (c & ~segment & 31u);
    const std::uint32_t source = lane - offset;
    const bool valid = lane >= offset + bound;
    if (in_range)
    {
        *in_range = valid;
    }
    return __shfl_sync(mask, value, static_cast<int>(valid ? source : lane));
}

static __device__ inline std::uint32_t kd_laneid()
{
    std::uint32_t value;
    asm("mov.u32 %0, %%laneid;" : "=r"(value));
    return value;
}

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

extern "C" __global__ void cub_block_scan(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint32_t kd_p3)
{
    __shared__ alignas(16) std::uint8_t kd_s0[288];

    std::uint64_t rd1 = (static_cast<std::uint64_t>(blockIdx.x) * 64u) + static_cast<std::uint64_t>(threadIdx.x);
    bool p1 = rd1 >= static_cast<std::uint64_t>(kd_p3);
    std::uint32_t r57 = std::uint32_t{0u};
    if (!p1)
    {
        std::uint64_t rd9 = rd1 << 2u;
        r57 = *kd_global<const std::uint32_t>(kd_to_global(kd_p1) + rd9) ^ *kd_global<const std::uint32_t>(kd_to_global(kd_p0) + rd9);
    }
    std::uint32_t r10 = static_cast<std::uint32_t>(static_cast<std::uint64_t>(__cvta_generic_to_shared(kd_s0)));
    std::uint32_t r4 = r10 + (threadIdx.x << 2u);
    *kd_shared<std::uint32_t>(static_cast<std::uint64_t>(r4) + 16u) = r57;
    __syncthreads();
    if (threadIdx.x <= 31u)
    {
        std::uint32_t r43 = r10 + (threadIdx.x << 3u);
        std::uint32_t r44{};
        std::uint32_t r45{};
        { const uint2 kd_vector = *kd_shared<const uint2>(static_cast<std::uint64_t>(r43) + 16u); r44 = kd_vector.x; r45 = kd_vector.y; };
        std::uint32_t r15 = r45 + r44;
        std::uint32_t kd_r79{};
        bool p{};
        kd_r79 = kd_shfl_up(std::uint32_t{4294967295u}, r15, std::uint32_t{1u}, std::uint32_t{0u}, kd_laneid(), &p);
        if (p) kd_r79 = kd_r79 + r15;
        std::uint32_t r11 = kd_r79;
        std::uint32_t kd_r81{};
        bool kd_r82{};
        kd_r81 = kd_shfl_up(std::uint32_t{4294967295u}, r11, std::uint32_t{2u}, std::uint32_t{0u}, kd_laneid(), &kd_r82);
        if (kd_r82) kd_r81 = kd_r81 + r11;
        std::uint32_t r17 = kd_r81;
        std::uint32_t kd_r83{};
        bool kd_r84{};
        kd_r83 = kd_shfl_up(std::uint32_t{4294967295u}, r17, std::uint32_t{4u}, std::uint32_t{0u}, kd_laneid(), &kd_r84);
        if (kd_r84) kd_r83 = kd_r83 + r17;
        std::uint32_t r23 = kd_r83;
        std::uint32_t kd_r85{};
        bool kd_r86{};
        kd_r85 = kd_shfl_up(std::uint32_t{4294967295u}, r23, std::uint32_t{8u}, std::uint32_t{0u}, kd_laneid(), &kd_r86);
        if (kd_r86) kd_r85 = kd_r85 + r23;
        std::uint32_t r29 = kd_r85;
        std::uint32_t kd_r87{};
        bool kd_r88{};
        kd_r87 = kd_shfl_up(std::uint32_t{4294967295u}, r29, std::uint32_t{16u}, std::uint32_t{0u}, kd_laneid(), &kd_r88);
        if (kd_r88) kd_r87 = kd_r87 + r29;
        std::uint32_t r49{};
        std::uint32_t r50{};
        { const uint2 kd_vector = *kd_shared<const uint2>(static_cast<std::uint64_t>(r43) + 16u); r49 = kd_vector.x; r50 = kd_vector.y; };
        std::uint32_t r54 = r49 + (threadIdx.x == 0u ? std::uint32_t{0u} : (kd_r87 - r15));
        *kd_shared<uint2>(static_cast<std::uint64_t>(r43) + 16u) = make_uint2(r54, r54 + r50);
    }
    __syncthreads();
    if (p1) return;
    kd_global_array<std::uint32_t>{kd_to_global(kd_p2)}.store(rd1, *kd_shared<const std::uint32_t>(static_cast<std::uint64_t>(r4) + 16u));
}
