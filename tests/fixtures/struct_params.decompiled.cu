#include <cstdint>

#include <cstddef>

template <typename T>
static __device__ inline T* kd_local(std::uint64_t address)
{
    return static_cast<T*>(__cvta_local_to_generic(address));
}

#include <cstring>

static __device__ inline std::uint32_t kd_param32(const void* parameter, std::uint32_t offset)
{
    std::uint32_t value;
    memcpy(&value, static_cast<const unsigned char*>(parameter) + offset, sizeof(value));
    return value;
}

template <typename T>
static __device__ inline T* kd_grid_constant(std::uint64_t address)
{
    return static_cast<T*>(__cvta_grid_constant_to_generic(address));
}

static __device__ inline std::uint64_t kd_to_global(std::uint64_t address)
{
    return static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(address)));
}

template <typename T>
static __device__ inline T* kd_global(std::uint64_t address)
{
    return static_cast<T*>(__cvta_global_to_generic(address));
}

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
static __device__ inline void kd_store_global(std::uint64_t address, T value)
{
    memcpy(static_cast<void*>(__cvta_global_to_generic(address)), &value, sizeof(value));
}

template <typename T>
static __device__ inline T kd_load_global(std::uint64_t address)
{
    T value;
    memcpy(&value, static_cast<const void*>(__cvta_global_to_generic(address)), sizeof(value));
    return value;
}

struct alignas(8) kd_b32_8
{
    std::uint32_t field_0;
    std::uint32_t field_4;
    std::uint32_t field_8;
    std::uint32_t field_12;
    std::uint64_t field_16;
    std::uint8_t field_24;
    std::uint8_t field_25;
    std::uint8_t field_26;
    std::uint8_t pad_27[1];
    std::uint16_t field_28;
    std::uint8_t field_30;
    std::uint8_t field_31;
};
static_assert(sizeof(kd_b32_8) == 32);
static_assert(alignof(kd_b32_8) == 8);
static_assert(offsetof(kd_b32_8, field_0) == 0);
static_assert(offsetof(kd_b32_8, field_4) == 4);
static_assert(offsetof(kd_b32_8, field_8) == 8);
static_assert(offsetof(kd_b32_8, field_12) == 12);
static_assert(offsetof(kd_b32_8, field_16) == 16);
static_assert(offsetof(kd_b32_8, field_24) == 24);
static_assert(offsetof(kd_b32_8, field_25) == 25);
static_assert(offsetof(kd_b32_8, field_26) == 26);
static_assert(offsetof(kd_b32_8, field_28) == 28);
static_assert(offsetof(kd_b32_8, field_30) == 30);
static_assert(offsetof(kd_b32_8, field_31) == 31);

struct alignas(4) kd_b64_4
{
    std::uint8_t b[64];
};

extern "C" __global__ void struct_params(kd_b32_8 kd_p0, kd_b64_4 kd_p1, __grid_constant__ kd_b64_4 const kd_p2, float kd_p3, double kd_p4, std::uint64_t kd_p5, std::uint32_t kd_p6)
{
    alignas(8) std::uint8_t kd_s0[96]{};

    std::uint64_t kd_r1 = static_cast<std::uint64_t>(__cvta_generic_to_local(kd_s0));
    std::uint64_t rd3 = static_cast<std::uint64_t>(__cvta_generic_to_grid_constant(&kd_p2));
    std::uint16_t rs1 = kd_p0.field_28;
    std::uint64_t fd1 = kd_p0.field_16;
    std::uint64_t rd1 = kd_r1;
    std::uint64_t rd2 = kd_r1 + 32u;
    std::uint64_t kd_r0{};
    std::uint32_t f2{};
    std::uint32_t f3{};
    { f2 = kd_p0.field_0; f3 = kd_p0.field_4; };
    *kd_local<uint2>(rd1) = make_uint2(f2, f3);
    std::uint32_t r2 = kd_p0.field_12;
    std::uint32_t r1 = kd_p0.field_8;
    *kd_local<uint2>(rd1 + 8u) = make_uint2(r1, r2);
    *kd_local<std::uint64_t>(rd1 + 16u) = fd1;
    std::uint16_t rs3{};
    std::uint16_t rs4{};
    { rs3 = static_cast<std::uint16_t>(kd_p0.field_24); rs4 = static_cast<std::uint16_t>(kd_p0.field_25); };
    *kd_local<uchar2>(rd1 + 24u) = make_uchar2(static_cast<std::uint8_t>(rs3), static_cast<std::uint8_t>(rs4));
    *kd_local<std::uint8_t>(rd1 + 26u) = kd_p0.field_26;
    *kd_local<std::uint16_t>(rd1 + 28u) = rs1;
    std::uint16_t rs7{};
    std::uint16_t rs8{};
    { rs7 = static_cast<std::uint16_t>(kd_p0.field_30); rs8 = static_cast<std::uint16_t>(kd_p0.field_31); };
    *kd_local<uchar2>(rd1 + 30u) = make_uchar2(static_cast<std::uint8_t>(rs7), static_cast<std::uint8_t>(rs8));
    *kd_local<std::uint32_t>(rd2) = kd_param32(&kd_p1, 0u);
    *kd_local<std::uint32_t>(rd2 + 4u) = kd_param32(&kd_p1, 4u);
    *kd_local<std::uint32_t>(rd2 + 8u) = kd_param32(&kd_p1, 8u);
    *kd_local<std::uint32_t>(rd2 + 12u) = kd_param32(&kd_p1, 12u);
    *kd_local<std::uint32_t>(rd2 + 16u) = kd_param32(&kd_p1, 16u);
    *kd_local<std::uint32_t>(rd2 + 20u) = kd_param32(&kd_p1, 20u);
    *kd_local<std::uint32_t>(rd2 + 24u) = kd_param32(&kd_p1, 24u);
    *kd_local<std::uint32_t>(rd2 + 28u) = kd_param32(&kd_p1, 28u);
    *kd_local<std::uint32_t>(rd2 + 32u) = kd_param32(&kd_p1, 32u);
    *kd_local<std::uint32_t>(rd2 + 36u) = kd_param32(&kd_p1, 36u);
    *kd_local<std::uint32_t>(rd2 + 40u) = kd_param32(&kd_p1, 40u);
    *kd_local<std::uint32_t>(rd2 + 44u) = kd_param32(&kd_p1, 44u);
    *kd_local<std::uint32_t>(rd2 + 48u) = kd_param32(&kd_p1, 48u);
    *kd_local<std::uint32_t>(rd2 + 52u) = kd_param32(&kd_p1, 52u);
    *kd_local<std::uint32_t>(rd2 + 56u) = kd_param32(&kd_p1, 56u);
    *kd_local<std::uint32_t>(rd2 + 60u) = kd_param32(&kd_p1, 60u);
    std::uint32_t index_x = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index_x >= kd_p6) return;
    std::uint32_t r24 = index_x << 2u;
    std::uint32_t r27 = *kd_local<const std::uint32_t>(rd2 + (static_cast<std::uint64_t>(r24) & 60u));
    std::uint32_t r28 = *kd_grid_constant<const std::uint32_t>(rd3 + (static_cast<std::uint64_t>(index_x * 28u) & 60u)) ^ r27;
    std::uint64_t rd16 = kd_to_global(kd_p5) + (static_cast<std::uint64_t>(r24) * 4u);
    *kd_global<std::uint32_t>(rd16) = r28;
    std::uint32_t r31 = index_x - (static_cast<std::uint32_t>((static_cast<std::uint64_t>(index_x) * 2863311531u) >> 33u) * 3u);
    float f7 = __fmul_rn(kd_fp_f32(*kd_local<const std::uint32_t>(rd1 + (static_cast<std::uint64_t>(r31) * 4u))), kd_p3);
    kd_store_global<float>(rd16 + 4u, f7);
    std::uint32_t r33 = static_cast<std::uint32_t>((static_cast<std::uint64_t>(r1) | (static_cast<std::uint64_t>(r2) << 32u)) >> 32u);
    std::uint32_t r34 = r33 + static_cast<std::uint32_t>(static_cast<std::uint64_t>(__double2ll_rz(__dmul_rn(kd_fp_f64(fd1), kd_p4))));
    *kd_global<std::uint32_t>(rd16 + 8u) = r34;
    std::uint32_t r35 = static_cast<std::uint32_t>(*kd_local<const std::uint8_t>((rd1 + static_cast<std::uint64_t>(r31)) + 24u));
    *kd_global<std::uint32_t>(rd16 + 12u) = static_cast<std::uint32_t>(static_cast<std::int16_t>(rs1)) + r35;
}

__global__ void scaled_values(float const* kd_a0, float kd_a1, double kd_a2, unsigned int* kd_a3, unsigned int kd_a4)
{
    const std::uint64_t kd_p0 = reinterpret_cast<std::uint64_t>(kd_a0);
    const std::uint64_t kd_p3 = reinterpret_cast<std::uint64_t>(kd_a3);
    const std::uint32_t kd_p4 = static_cast<std::uint32_t>(kd_a4);
    std::uint32_t index_x = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index_x >= kd_p4) return;
    std::uint64_t rd4 = static_cast<std::uint64_t>(index_x) * 4u;
    float f2 = kd_load_global<float>(static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(kd_p0))) + rd4);
    std::uint64_t rd7 = static_cast<std::uint64_t>(__cvta_generic_to_global(reinterpret_cast<const void*>(kd_p3))) + rd4;
    kd_store_global<float>(rd7, __fmul_rn(__double2float_rn(__dmul_rn(static_cast<double>(f2), kd_a2)), kd_a1));
}
