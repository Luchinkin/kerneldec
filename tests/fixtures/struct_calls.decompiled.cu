#include <cstdint>

#include <cstring>

static __device__ inline float kd_fp_f32(std::uint32_t x)
{
    return __uint_as_float(x);
}

static __device__ inline std::uint32_t kd_fp_bits(float x)
{
    return __float_as_uint(x);
}

static __device__ inline double kd_fp_f64(std::uint64_t x)
{
    double value;
    memcpy(&value, &x, sizeof(value));
    return value;
}

static __device__ inline std::uint64_t kd_fp_bits(double x)
{
    return static_cast<std::uint64_t>(__double_as_longlong(x));
}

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

static __device__ inline std::uint64_t kd_bfi64(std::uint64_t insert, std::uint64_t base, std::uint32_t start, std::uint32_t size)
{
    if (start >= 64u)
    {
        return base;
    }
    const std::uint64_t field = (size < 64u ? (1ull << size) - 1ull : ~0ull) << start;
    return (base & ~field) | ((insert << start) & field);
}

template <typename T>
static __device__ inline T* kd_global(std::uint64_t address)
{
    return static_cast<T*>(__cvta_global_to_generic(address));
}

struct kd_t64_32
{
    std::uint64_t v0;
    std::uint32_t v1;
};

struct kd_t64_64
{
    std::uint64_t v0;
    std::uint64_t v1;
};

struct kd_t64_64_64
{
    std::uint64_t v0;
    std::uint64_t v1;
    std::uint64_t v2;
};

struct alignas(4) kd_b12_4
{
    std::uint8_t b[12];
};

__device__ kd_t64_32 kd_f0(std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint32_t kd_p2);
static __device__ __noinline__ kd_b12_4 kd_abi0(kd_b12_4 kd_a0, std::uint32_t kd_a1)
{
    std::uint64_t kd_p0{};
    memcpy(&kd_p0, kd_a0.b + 0, 8);
    std::uint32_t kd_p1{};
    memcpy(&kd_p1, kd_a0.b + 8, 4);
    const auto kd_result = kd_f0(kd_p0, kd_p1, kd_a1);
    kd_b12_4 kd_bytes;
    memcpy(kd_bytes.b + 0, &kd_result.v0, 8);
    memcpy(kd_bytes.b + 8, &kd_result.v1, 4);
    return kd_bytes;
}
static __device__ kd_t64_32 kd_f0(decltype(&kd_abi0) kd_target, std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint32_t kd_p2)
{
    kd_b12_4 kd_a0;
    memcpy(kd_a0.b + 0, &kd_p0, 8);
    memcpy(kd_a0.b + 8, &kd_p1, 4);
    const auto kd_bytes = kd_target(kd_a0, kd_p2);
    kd_t64_32 kd_result{};
    memcpy(&kd_result.v0, kd_bytes.b + 0, 8);
    memcpy(&kd_result.v1, kd_bytes.b + 8, 4);
    return kd_result;
}
__device__ kd_t64_32 kd_f1(std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint32_t kd_p2);
static __device__ __noinline__ kd_b12_4 kd_abi1(kd_b12_4 kd_a0, std::uint32_t kd_a1)
{
    std::uint64_t kd_p0{};
    memcpy(&kd_p0, kd_a0.b + 0, 8);
    std::uint32_t kd_p1{};
    memcpy(&kd_p1, kd_a0.b + 8, 4);
    const auto kd_result = kd_f1(kd_p0, kd_p1, kd_a1);
    kd_b12_4 kd_bytes;
    memcpy(kd_bytes.b + 0, &kd_result.v0, 8);
    memcpy(kd_bytes.b + 8, &kd_result.v1, 4);
    return kd_bytes;
}
__device__ kd_t64_64 kd_f2(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint64_t kd_p3);
__device__ kd_t64_64_64 kd_f3(std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint64_t kd_p2, std::uint64_t kd_p3, std::uint64_t kd_p4);

__device__ kd_t64_32 kd_f0(std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint32_t kd_p2)
{
    std::uint64_t kd_r8{};
    kd_r8 = (kd_r8 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(static_cast<std::uint32_t>(kd_p0 >> 32u) ^ kd_p2);
    return kd_t64_32{ (kd_r8 & 4294967295u) | (static_cast<std::uint64_t>(kd_p1 + kd_p2) << 32u), (static_cast<std::uint32_t>(kd_p0) * 3u) };
}

__device__ kd_t64_32 kd_f1(std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint32_t kd_p2)
{
    std::uint32_t r4 = static_cast<std::uint32_t>(kd_p0 >> 32u);
    std::uint64_t kd_r9{};
    kd_r9 = (kd_r9 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(kd_p1 - kd_p2);
    kd_r9 = (kd_r9 & 4294967295u) | (static_cast<std::uint64_t>((r4 >> 3u) ^ static_cast<std::uint32_t>(kd_p0)) << 32u);
    return kd_t64_32{ kd_r9, ((r4 * kd_p2) + 1u) };
}

__device__ kd_t64_64 kd_f2(std::uint64_t kd_p0, std::uint64_t kd_p1, std::uint64_t kd_p2, std::uint64_t kd_p3)
{
    float f7 = __fsub_rn(kd_fp_f32(static_cast<std::uint32_t>(kd_p1)), kd_fp_f32(static_cast<std::uint32_t>(kd_p2 >> 32u)));
    float f8 = __fadd_rn(kd_fp_f32(static_cast<std::uint32_t>(kd_p0)), kd_fp_f32(static_cast<std::uint32_t>(kd_p3 >> 32u)));
    float f9 = __fadd_rn(kd_fp_f32(static_cast<std::uint32_t>(kd_p1 >> 32u)), 0.5f);
    float f10 = __fmul_rn(kd_fp_f32(static_cast<std::uint32_t>(kd_p0 >> 32u)), 3.0f);
    std::uint64_t kd_r11{};
    kd_r11 = (kd_r11 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(kd_fp_bits(f8));
    std::uint64_t kd_r12{};
    kd_r12 = (kd_r12 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(kd_fp_bits(f7));
    kd_r12 = (kd_r12 & 4294967295u) | (static_cast<std::uint64_t>(kd_fp_bits(f9)) << 32u);
    return kd_t64_64{ (kd_r11 & 4294967295u) | (static_cast<std::uint64_t>(kd_fp_bits(f10)) << 32u), kd_r12 };
}

__device__ kd_t64_64_64 kd_f3(std::uint64_t kd_p0, std::uint32_t kd_p1, std::uint64_t kd_p2, std::uint64_t kd_p3, std::uint64_t kd_p4)
{
    std::uint32_t r4 = static_cast<std::uint32_t>(kd_p3) ^ static_cast<std::uint32_t>(kd_p0 >> 32u);
    std::uint64_t kd_r13 = kd_p2 + static_cast<std::uint64_t>(static_cast<std::uint32_t>(kd_p0));
    std::uint64_t kd_r14{};
    kd_r14 = (kd_r14 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(r4);
    return kd_t64_64_64{ kd_r13, kd_r14, kd_fp_bits(__dmul_rn(kd_fp_f64(kd_p4), __uint2double_rn(kd_p1))) };
}

__global__ void struct_calls(unsigned int const* kd_a0, unsigned int* kd_a1, unsigned int kd_a2)
{
    const std::uint64_t kd_p0 = reinterpret_cast<std::uint64_t>(kd_a0);
    const std::uint64_t kd_p1 = reinterpret_cast<std::uint64_t>(kd_a1);
    const std::uint32_t kd_p2 = static_cast<std::uint32_t>(kd_a2);
    std::uint32_t index_x = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index_x >= kd_p2) return;
    std::uint32_t r6 = kd_global_array<std::uint32_t>{kd_to_global(kd_p0)}[index_x];
    std::uint64_t rd8 = ((r6 & 1u) == 1u ? reinterpret_cast<std::uint64_t>(&kd_abi0) : reinterpret_cast<std::uint64_t>(&kd_abi1));
    std::uint64_t kd_r64{};
    kd_r64 = (kd_r64 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(r6);
    kd_r64 = (kd_r64 & 4294967295u) | (static_cast<std::uint64_t>(r6 * 7u) << 32u);
    std::uint32_t kd_r65 = r6 + 5u;
    std::uint32_t kd_r66 = index_x;
    std::uint64_t kd_r67{};
    std::uint32_t kd_r68{};
    { const kd_t64_32 kd_results = kd_f0(reinterpret_cast<decltype(&kd_abi0)>(rd8), kd_r64, kd_r65, kd_r66); kd_r67 = kd_results.v0; kd_r68 = kd_results.v1; };
    std::uint32_t r10 = static_cast<std::uint32_t>(kd_r67);
    std::uint32_t r11 = static_cast<std::uint32_t>(kd_r67 >> 32u);
    std::uint32_t r12 = kd_r68;
    float f4 = __fmul_rn(__uint2float_rn(r10 & 65535u), 1.5f);
    float f5 = __fmul_rn(__uint2float_rn(r12 & 255u), -0.25f);
    std::uint64_t kd_r69{};
    kd_r69 = (kd_r69 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(kd_fp_bits(f4));
    kd_r69 = (kd_r69 & 4294967295u) | (static_cast<std::uint64_t>(__float_as_uint(__uint2float_rn(r6 >> 24u))) << 32u);
    std::uint64_t kd_r70{};
    kd_r70 = (kd_r70 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(kd_fp_bits(f5));
    kd_r70 = (kd_r70 & 4294967295u) | (static_cast<std::uint64_t>(__float_as_uint(__uint2float_rn(r11 & 255u))) << 32u);
    std::uint64_t kd_r71{};
    kd_r71 = (kd_r71 & std::uint64_t{18446744069414584320ull}) | 1056964608u;
    kd_r71 = (kd_r71 & 4294967295u) | (static_cast<std::uint64_t>(__float_as_uint(__uint2float_rn(r12 & 65535u))) << 32u);
    std::uint64_t kd_r72{};
    kd_r72 = (kd_r72 & std::uint64_t{18446744069414584320ull}) | 1077936128u;
    kd_r72 = (kd_r72 & 4294967295u) | (static_cast<std::uint64_t>(__float_as_uint(__uint2float_rn(index_x))) << 32u);
    std::uint64_t kd_r73{};
    std::uint64_t kd_r74{};
    { const kd_t64_64 kd_results = kd_f2(kd_r69, kd_r70, kd_r71, kd_r72); kd_r73 = kd_results.v0; kd_r74 = kd_results.v1; };
    std::uint64_t kd_r75{};
    kd_r75 = (kd_r75 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(r10);
    kd_r75 = (kd_r75 & 4294967295u) | (static_cast<std::uint64_t>(r11) << 32u);
    std::uint32_t kd_r76 = r12;
    std::uint64_t kd_r77 = kd_bfi64(static_cast<std::uint64_t>(index_x), static_cast<std::uint64_t>(r6), std::uint32_t{32u}, std::uint32_t{32u});
    std::uint64_t kd_r78{};
    kd_r78 = (kd_r78 & std::uint64_t{18446744069414584320ull}) | static_cast<std::uint64_t>(r12);
    std::uint64_t kd_r79 = kd_fp_bits(__dmul_rn(__uint2double_rn(r6 & 4095u), 0.125));
    std::uint64_t rd12{};
    std::uint64_t kd_r81{};
    std::uint64_t kd_r82{};
    { const kd_t64_64_64 kd_results = kd_f3(kd_r75, kd_r76, kd_r77, kd_r78, kd_r79); rd12 = kd_results.v0; kd_r81 = kd_results.v1; kd_r82 = kd_results.v2; };
    std::uint64_t rd15 = kd_to_global(kd_p1) + (static_cast<std::uint64_t>(index_x * 10u) * 4u);
    *kd_global<std::uint32_t>(rd15) = r10;
    *kd_global<std::uint32_t>(rd15 + 4u) = r11;
    *kd_global<std::uint32_t>(rd15 + 8u) = r12;
    *kd_global<std::uint32_t>(rd15 + 12u) = static_cast<std::uint32_t>(kd_r73);
    *kd_global<std::uint32_t>(rd15 + 16u) = static_cast<std::uint32_t>(kd_r73 >> 32u);
    *kd_global<std::uint32_t>(rd15 + 20u) = static_cast<std::uint32_t>(kd_r74);
    *kd_global<std::uint32_t>(rd15 + 24u) = static_cast<std::uint32_t>(kd_r74 >> 32u);
    *kd_global<std::uint32_t>(rd15 + 28u) = static_cast<std::uint32_t>((rd12 >> 32u) ^ rd12);
    *kd_global<std::uint32_t>(rd15 + 32u) = static_cast<std::uint32_t>(kd_r81);
    *kd_global<std::uint32_t>(rd15 + 36u) = static_cast<std::uint32_t>(kd_r82 >> 20u);
}
