# kerneldec

`kerneldec` decompiles NVIDIA PTX into CUDA C++17. It runs on the CPU without a
CUDA toolkit or GPU. The goal is to preserve what a kernel does, not to recover
its original source code.

## Example

In [this PTX kernel](tests/fixtures/loop_shapes.ptx), one branch skips the
loop and another jumps back to the start:

```ptx
    setp.eq.s32 %p4, %r4, 0;
    @%p4 bra    $L__BB0_7;
    mad.lo.s32  %r11, %r4, 3, 2;
    mov.u32     %r70, 2;

$L__BB0_6:
    .pragma "nounroll";
    mul.lo.s32  %r53, %r72, 17;
    xor.b32     %r72, %r53, %r70;
    add.s32     %r70, %r70, 3;
    setp.lt.u32 %p5, %r70, %r11;
    @%p5 bra    $L__BB0_6;

$L__BB0_7:
```

`kerneldec` recovers both branches as a single `for` loop in the
[generated CUDA](tests/fixtures/loop_shapes.decompiled.cu):

```cpp
std::uint32_t r11 = (r4 * 3u) + 2u;
for (std::uint32_t r70 = std::uint32_t{2u}; r70 < r11; r70 += 3u)
{
    r72 = (r72 * 17u) ^ r70;
}
```

## Build

The build presets use CMake 3.25+, Ninja and Clang with C++23 support.

```sh
cmake --preset release -DBUILD_TESTING=OFF
cmake --build --preset release
```

## Usage

```sh
./build/release/kerneldec inspect tests/fixtures/vector_add_u32.ptx
./build/release/kerneldec decompile tests/fixtures/vector_add_u32.ptx > vector_add.cu
./build/release/kerneldec decompile --flat tests/fixtures/vector_add_u32.ptx
```

- `inspect` prints the PTX version, target and address size. It reads only the header.
- `decompile` writes CUDA to stdout. It recovers branches, loops, indexed accesses
  and structure fields where the PTX provides enough information.
- `--flat` keeps explicit labels, jumps and register assignments for comparison
  with the PTX.

Unsupported input produces a diagnostic on stderr, not partial CUDA. Exit codes
are `0` for success, `1` for input or decompilation errors and `2` for invalid usage.

## Scope

Decompilation accepts a [subset of PTX 2.3–9.5](TODO.md) with an explicit
`.address_size 64` and a compatible `.target`. The module must define a kernel
or a visible device function. SASS and cubin files are not inputs.

Generated code may use CUDA intrinsics or inline PTX to preserve instruction
semantics. Compiling it requires a CUDA toolkit and target that support those
instructions. Some forms have only been checked by compiling and assembling
them, not by running them on hardware.

## Tests

The default tests use GoogleTest 1.17. CMake downloads it if no suitable package
is installed. Set `-DKERNELDEC_FETCH_GTEST=OFF` to use only a local installation.

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

The optional `cuda` preset recompiles generated code with NVCC and compares
supported kernels against the original PTX and a CPU reference on the GPU.
With NVCC on `PATH`:

```sh
cmake --preset cuda
cmake --build --preset cuda
ctest --preset cuda -L cuda --output-on-failure
```

Set `KERNELDEC_CUDA_JOBS` to limit concurrent compiler jobs. Configure with
`-DKERNELDEC_GPU_TESTS=OFF` for compiler-only validation.
