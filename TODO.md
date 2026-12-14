# PTX support and open work

`kerneldec decompile` targets the [PTX ISA 9.5 instruction catalogue](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#instructions).
The checklist distinguishes full support (`[x]`), partial support (`[~]`) and
forms checked by compilation but not executed on hardware (`[d]`).

## Coverage

| Measure | Count |
| --- | ---: |
| PTX ISA instruction mnemonics (section 9.7, deduplicated) | 216 |
| Mnemonics with GPU-verified support (`[x]`/`[~]`) | 175 (81.0%) |
| Mnemonics supported only as doc-derived (`[d]`) | 41 (19.0%) |
| Mnemonics fully supported (`[x]`: every type and modifier) | 171 (79.2%) |
| Mnemonics partially supported (`[~]`: `ld`, `st`, `tex`, `txq`) | 4 (1.9%) |
| Mnemonics not supported at all | 0 |
| Exact instruction spellings accepted | 153949 |
| GPU-probed spellings | 132920 |
| Doc-derived spellings (all with compile-only probes) | 21029 |
| Sampled spellings (GPU-runnable, combinations of probed parts) | 0 |
| Generated GPU probe forms (164 modules, including legacy warp) | 46423 |
| Compile-only probe forms (48 modules) | 11536 |
| Total probe forms (212 modules) | 57959 |

`kerneldec_generate_probes --inventory` reports spelling counts by group, memory
space and mnemonic.
The `probe_inventory` CTest runs it without CUDA in every testing preset. It fails
on an unclassified spelling or an unprobed global or generic `ld`/`st` spelling
that the lifter accepts and that differs from a probed one by a single modifier
(`unprobed: <spelling>`).

A mnemonic is the base name of an ISA section (`add`, `ld`, `mbarrier.arrive`); integer,
floating-point, and half-precision `add` all count as `add`. A spelling is a distinct
opcode dedicated to a probe, such as `mul.hi.s32`, `ld.global.nc.L1::evict_last.u8`
or `cvt.rn.satfinite.e4m3x2.f32`. The inventory counts every opcode in `form::instruction`
and counts `form::spelling` if it occurs as an instruction in the form's kernel or
in a `.func` emitted by its module declarations. Memory opcodes use the lifter's
canonical modifier order. Other opcodes count as written except for explicit aliases:
the two `wgmma` `.satfinite` positions, trailing `cvt` modifiers (`.rn`, `.relu`,
`.sat`, `.satfinite`, `.pzo`, `.scaled::*`) and trailing `.sat`/`.relu` on integer
`add`, `sub`, `min` and `max`. Doc-derived spellings come from
rule rows marked `doc_derived`. Each is checked in original and recompiled PTX. Bulk
probes can group up to 16 instructions in one kernel; the manifest still lists every
opcode. A per-entry manifest requires the same opcode in the matching kernel
after recompilation. Optional `KERNELDEC_NVDISASM` checks selected machine
opcodes and packed FP4 selectors in both cubins.

Global and generic `ld`/`st` cover 80680 load and 18698 store spellings.
The five other non-parameter windows contribute 6084: 1560 each for `.shared`,
`.shared::cta` and `.shared::cluster`, 936 for `.local`, and 468 for `.const`.
Adding 2172 parameter transfers, 168 `st.async`, 78 `ldu` and 24 address
conversions and tests gives 107904. Global and generic batches dispatch up to
16 opcodes by `(thread / 4) % count`. Each group has its own result and runs
with both guard values. Overlaps with dedicated cluster probes count once.

A GPU-probed spelling has a dedicated probe, not just an incidental use in another probe.
Different operands, declarations and directives can give multiple forms of one spelling.
Cached caller transfers have dedicated GPU probes for 624 stores and 380 explicit
`.param::func` loads. Of these, 128 stores and 80 loads cover whole 32/64-bit scalars;
496 stores and 300 loads cover narrow scalars and vectors, plus `.b128` stores.
The 380 implicit `.param` load spellings already count as kernel parameter loads.
Across cached and uncached modes the parameter matrix has 936 kernel-window
loads, 456 explicit `::func` loads and 780 stores. Four `st.bulk` spellings
count under bulk transfers, not under plain stores.
Four managed declaration probes and five indirect call table probes add forms but
no opcodes. GPU probes cover unguarded,
`@p` and `@!p` variants where allowed; by-value `.param` accesses to call arguments
and results cannot be predicated. GPU modules by target: sm_12 (1), sm_13 (1),
sm_20 (1), sm_30 (1), sm_60 (1), sm_70 (3), sm_75 (6), sm_80 (87), sm_86 (1), sm_89 (1),
sm_90 (47), sm_100 (11), sm_120a (2), sm_120f (1). Without `KERNELDEC_LEGACY_NVCC`
the 24 forms at sm_12, sm_20 and sm_30 get compile-only checks.

| Group | Spellings | GPU-probed | Doc-derived | Sampled |
| --- | ---: | ---: | ---: | ---: |
| Integer arithmetic (carry, packed, `clmad`) | 182 | 182 | 0 | 0 |
| Single/double floating point (`.f32x2`) | 263 | 263 | 0 | 0 |
| Half-precision arithmetic | 152 | 152 | 0 | 0 |
| Bit manipulation | 37 | 37 | 0 | 0 |
| Logic and shift | 35 | 35 | 0 | 0 |
| Mixed-precision and alternate floating point | 988 | 56 | 932 | 0 |
| Comparison and selection | 4060 | 4028 | 32 | 0 |
| `mov` | 31 | 31 | 0 | 0 |
| `cvt` | 1214 | 903 | 311 | 0 |
| `cvt.pack` | 8 | 8 | 0 | 0 |
| `ld`/`ldu`/`st`/`st.async`/`cvta`/`isspacep` | 107904 | 107904 | 0 | 0 |
| Cache hints and policies | 169 | 67 | 102 | 0 |
| `atom`/`red`/`red.async` | 13793 | 13793 | 0 | 0 |
| `cp.async` | 41 | 41 | 0 | 0 |
| `mbarrier` | 227 | 187 | 40 | 0 |
| Bulk and tensor copies, `st.bulk`, `tensormap`, `fence.proxy.{async,tensormap}` | 11439 | 783 | 10656 | 0 |
| `spcompress`/`spdecompress` | 171 | 0 | 171 | 0 |
| Cluster control (`mapa`, `getctarank`, `barrier.cluster`, `fence.cluster`) | 22 | 22 | 0 | 0 |
| Warp, synchronization, thread control | 132 | 118 | 14 | 0 |
| Video | 1024 | 1024 | 0 | 0 |
| Texture and surface | 2209 | 2175 | 34 | 0 |
| `mma`/`wmma`/`ldmatrix`/`stmatrix`/`movmatrix` | 1097 | 1097 | 0 | 0 |
| `wgmma` | 1077 | 0 | 1077 | 0 |
| `tcgen05` | 1972 | 0 | 1972 | 0 |
| `multimem` | 4234 | 0 | 4234 | 0 |
| `fabric` | 1454 | 0 | 1454 | 0 |
| `bra`/`brx`/`ret`/`call` | 8 | 8 | 0 | 0 |
| `alloca`/`stacksave`/`stackrestore` | 6 | 6 | 0 | 0 |
| **Total** | **153949** | **132920** | **21029** | **0** |

`[x]` fully supported, `[~]` partially supported, `[ ]` not supported, `[d]` doc-derived:
recreated from the PTX ISA documentation where the test GPU (sm_120) or CUDA resources
cannot run them. Compile-only checks compare the expected opcodes after recompilation
and assembly with `ptxas`; they do not establish runtime equivalence. Forms that the assembler
or driver refuse are listed as rejected and do not keep a mnemonic from `[x]`. Unsupported input is always rejected with a
located diagnostic; nothing is silently dropped.

| Category | Mnemonics | GPU-verified | Doc-derived only | Fully supported |
| --- | ---: | ---: | ---: | ---: |
| Integer Arithmetic | 25 | 25 | 0 | 25 |
| Extended-Precision Arithmetic | 6 | 6 | 0 | 6 |
| Floating Point | 13 | 13 | 0 | 13 |
| Comparison and Selection | 4 | 4 | 0 | 4 |
| Logic and Shift | 9 | 9 | 0 | 9 |
| Data Movement and Conversion | 45 | 35 | 10 | 33 |
| Fabric | 10 | 0 | 10 | 0 |
| Texture | 4 | 4 | 0 | 2 |
| Surface | 4 | 4 | 0 | 4 |
| Control Flow | 5 | 5 | 0 | 5 |
| Parallel Synchronization and Communication | 31 | 30 | 1 | 30 |
| Matrix and tensor core (wmma/mma/wgmma/tcgen05) | 28 | 9 | 19 | 9 |
| Stack Manipulation | 3 | 3 | 0 | 3 |
| Scalar Video | 9 | 9 | 0 | 9 |
| SIMD Video | 14 | 14 | 0 | 14 |
| Miscellaneous | 6 | 5 | 1 | 5 |
| **Total** | **216** | **175** | **41** | **171** |

## Next priorities

1. Preserve cached callee input loads and return stores. Extend cached caller transfers
   only where missing bytes can be handled without inventing values. Revisit by-value
   scalar `.b128` loads only when the JIT preserves both halves.
2. Preserve narrow external scalar slots without NVCC promotion and array layouts that
   CUDA structs would pad. Establish the ABI for array prototypes without a known
   matching function before accepting them.
3. Find a supported link path for UUID globals before extending unified linkage or
   address initializers. Managed addresses still cannot be static initializer targets.
4. Preserve `texmode_independent` and module-scope texture and sampler references
   before enabling explicit samplers or `txq.force_unnormalized_coords`. Multisample
   textures still need a runtime resource provider outside CUDA.

## Beyond instructions

- [x] Cluster-count grids: `.blocksareclusters` (PTX 9.0, sm_90) requires both `.reqntid` and `.reqnctapercluster`. Emit `__block_size__` so the launch grid counts clusters, not individual CTAs.
- [x] Device `.param` addresses: `mov` of an input or return parameter (PTX 6.0 for results) yields a local address; indirect writes alias direct loads and stores, including aggregate slots. Caller-side temporaries are not addressable.
- [x] Pre-3.0 module `.reg` and `.local` storage in kernel-only modules, with a private instance per thread. Device functions with these declarations would require the pre-ABI calling convention.
- [x] Source metadata: `.language` on definitions (PTX 9.3), `.loc_intermediate` and `.nv_intermediate_source_section` with raw TileIR text (9.4). Like `.loc`, these carry no executable semantics.

- [~] Module: `.entry` kernels with `.visible` or no linkage directive, kernel-less device libraries (at least one `.visible .func` definition; exported under the PTX name with the `.extern .func` ABI when the name and signature are representable), `.func` device functions (direct and indirect calls, `.param` scalars, byte arrays and aggregates of any size (ordinary direct local calls use 8-byte chunks; GPU-verified by the `struct_calls` NVCC fixture with 12-, 16-, and 24-byte structs) and `.reg` parameters, multiple `.reg` returns, prototypes, recursion, `.noreturn`), module-scope `.global`/`.const`/`.shared` variables with `.visible`/`.weak` (`.common` for `.global`) linkage, `.extern .global`/`.extern .const` variables (sized or unsized; `extern __device__`/`extern __constant__`, linked through `cuLink`), unsized `.extern .shared` arrays, mangled kernel names (demangled when the parameter types round-trip), `.loc`/`.file`/`.section .debug_*` and the `debug` target option (accepted and ignored), consecutive `.target` directives (the last architecture applies, as in `ptxas`) with `texmode_unified`/`texmode_independent` (texture instructions are rejected in independent mode, where `ptxas` requires a sampler), `.maxntid`/`.reqntid`/`.minnctapersm`/`.maxnreg` (launch bounds), `.explicitcluster`/`.reqnctapercluster`/`.maxclusterrank` (cluster dimensions), and arch- (`sm_<n>a`) and family-specific (`sm_<n>f`) targets. Rejected with evidence: `map_f64_to_f32` (`ptxas`: not supported with SM 1.3 or higher; sm_1x is gone) and 32-bit addressing (`ptxas` 13.5: "32-Bit compilation is no longer supported").
- [~] External calls: `.extern .func` with naturally aligned 32/64-bit `.param` scalars and `.param .align A .b8 name[N]` arrays, at most one result. CUDA structs preserve exact array size and alignment (`A` = 1, 2, 4, 8 or 16; `N` a multiple of `A`). Rejected: layouts requiring padding, `.reg` parameters and scalar 8/16-bit slots (NVCC promotes them; small structs do not match the scalar ABI).
  - Indirect array calls can mix local and external functions with matching signatures, including array sizes and alignments. A matching `.callprototype` or target list establishes the calling convention; the runtime pointer selects the callee. `mov` and address initializers use the callable local struct wrapper or actual external symbol, not a chunk adapter. Local-only layouts that cannot use the struct ABI retain the chunk convention. Array prototypes without a known matching function are rejected.
  - `linked_module` links original and recompiled PTX against a library through `cuLink`, with the library as written and decompiled and recompiled, and compares 29 words per thread. It covers direct and indirect array calls, function address equality, cached scalar transfers and managed library data. For matching local and external 12-byte arrays it checks pointer equality and calls opposite targets via a table with cached transfers and a prototype without cache operators.
- [~] Pragmas: `nounroll`, `frequency` (PTX 9.0, optimization hint), `mma_throughput` (PTX 9.3) and `enable_smem_spilling` (PTX 9.0, sm_75) as fixed kernel-entry `asm` for the latter two. Spilling excludes relocatable device code, recursion, indirect calls, dynamic shared memory and `setmaxnreg`. `used_bytes_mask` (PTX 8.3, sm_50) stays with the immediately following eligible global or generic scalar or vector load in the same `asm`. Unknown pragmas are rejected.
- [~] Declarations: kernel `.param` scalars of any non-predicate type, typed arrays, and byte aggregates with `.align` and `.ptr` attributes (address-taken parameters become `__grid_constant__` from sm_70 and the generic address of the C++ parameter object below it); body-scope `.global`/`.const`/`.shared`/`.local`/`.param` variables in nested `{ }` blocks, `.align`, multidimensional arrays (first extent omissible with an initializer) and `.v2`/`.v4` vector variables with nested zero-padded initializers and `{}`, integer and floating-point initializers; address initializers in module- and body-scope `.u64` variables (`generic(var){+offset}` of `.global`/`.const` variables, body-scope ones also of earlier body variables, device and external function names, and kernel names (PTX 3.1; a kernel address is module-layout dependent, so it is checked by equality with `mov` of the kernel; `.const` initializers mixing kernel and variable addresses are rejected: NVCC cannot initialize them)) and `.u8` `mask()` bytes covering one whole address in order or of integer constant expressions (PTX 7.3), emitted as packed structs of `const void*` members; `.f16` registers, with `.bf16`/`.bf16x2` values held in `.b16`/`.b32` registers as `ptxas` requires. Rejected with evidence: non-generic variable addresses and `.u32` addresses in initializers (no constant CUDA C++ spelling; NVCC: "dynamic initialization is not supported"), self-referencing initializers (NVCC: "Circular dependency"), `.f16` initializers and `.bf16` variables (`ptxas` rejects both). `ptxas` also rejects `.pred` kernel parameters, multidimensional kernel parameters and vector kernel parameters without an array extent. Missing: module-scope `.local`/`.param` and `.texref`/`.surfref`/`.samplerref`.
  - Uninitialized `.b128` storage in `.global`, `.const`, `.shared`, `.local` and `.param` (PTX 8.3). Explicit `.b128` initializers are rejected: the JIT produced inconsistent high words. Kernel `.param .b128` arrays index in 16-byte units; `.v2`/`.v4` kernel parameter arrays index in scalar units, not whole vectors. By-value call loads remain restricted as below.
- [~] Managed declarations: `.global .attribute(.managed)` (PTX 4.0, sm_30) as `__device__ __managed__` data, including private body-scope definitions and private, `.visible` or `.extern` module declarations. `.weak` and `.common` have the same module-only semantics as ordinary globals, not cross-module symbol resolution. Managed storage can hold generic addresses of ordinary globals and constants, and function addresses. Rejected: combined attributes and static initializers pointing to managed data (NVCC requires dynamic initialization).
- [~] Unified declarations (compile-only): private module- and body-scope `.global .attribute(.unified(hi,lo))` (PTX 8.0, sm_90), read-only value-initialized data and direct `[symbol+offset].unified` loads. Two probes check both UUID halves, initializer bytes and accesses. `ptxas -c` accepts both versions, but `cuLink` requires a unified-symbol index file with no documented `nvlink` option to supply it. `cuLibraryLoadData` reported success but logged a compile-only requirement; `cuLibraryGetModule` failed with CUDA 218 even with unified function pointer support. Missing: non-private linkage, UUIDs on device functions and address initializers involving UUID globals.
- [~] Resource references: module-scope `.texref`/`.surfref`/`.samplerref` remain unsupported. `ptxas` rejects body-scope references. Entry `.param .texref` and `.param .surfref` assembled and loaded, but `cuModuleGetFunction` failed with CUDA 200 even for unused parameters. The `.u64` control worked with an 8-byte parameter.
- [~] Operands: vector operands `{a, b}` (`ld`/`st`/`mov`/`tex`/`suld`/`sust`/tensor-core fragments), sink `_`, `p|q` destinations, variable, parameter, and function addresses (`mov`, `cvta`, `[symbol±offset]`), video selectors and masks, `WARP_SZ`, and `0f`/`0d`/decimal floating-point literals are supported. Absolute addresses `[imm]` are rejected (`ptxas`: "Immediate addresses allowed only for .local state space", whose layout `ptxas` owns). Also supported: array-element operands `var[index]` for `ld`/`ldu`/`st` addresses and `mov`/`cvta` values (constant, register, or register+constant index; measured on sm_120: the low 32 bits of the index times the element size, `.s` index registers sign-extended, are added), `.reg .v2`/`.v4` vector registers with `.x/.y/.z/.w` (`.r/.g/.b/.a`) elements and whole-vector `ld`/`st`/`mov` pack and unpack operands. Scalar video sources accept integer immediates; SIMD requires registers. Kernel parameter arrays also support register indexes.
- [~] Constant expressions: 64-bit signed or unsigned integer arithmetic, including casts, comparisons, shifts and `?:`; binary64 arithmetic, comparisons, unary signs, parentheses and integer-conditioned `?:` (floating arms parser-only: `ptxas` 13.5 rejects them). No mixed integer/floating arithmetic, floating casts or division by zero. `0f` literals must stand alone; even parentheses are rejected. `ptxas` 13.5.1 rejects `0h3c00` and immediate operands to `add.f16`/`add.bf16`; use `mov.b16` with integer bits.
- [~] Output: single-use expression folding, literal arithmetic folding, width-aware unsigned simplification, structured `if`/`else`, guarded `while` and counted `for` recovery (gotos only where no nesting fits), first-use declarations, and PTX register names by default (`decompile --flat` keeps the labelled one-statement-per-operation form). Both modes use signed casts and signed decimal literals for signed integer comparisons. Missing: general pointer and type inference, source-level parameter and local names.
  - For a top-tested loop without a `break`, the decompiler can move the function tail out of the exit branch and place it after a `while`. NVCC's guarded constant-step `do` loop becomes a counted `for` when the guard is provably equivalent to the loop test at the initial counter value, directly or by unsigned value ranges (`n = x & 31` bounds `3 * n + 2`). If the guard also encloses the initializer, the counter must be unused outside the loop or already hold the same constant. A weak load is never folded into an operand C++ can skip (a ternary arm, or the value of a logical shift whose count is not an in-range immediate).
  - Recover nonconstant initial indices when the loop entry is proved, and separate terminal returns from post-tested loops. Keep scalar floating-point chains in their native type where possible, preserve raw bits at mixed-use boundaries, fold signed widening of constants, and share repeated address conversions through typed CUDA helpers.
  - Keep explicit `.f32` and `.f64` scalar kernel arguments and plain global and generic memory operations in floating-point form where possible. Name recognized linear thread indices by axis and shorten arithmetic literals where the operand widths permit it.
  - Preserve explicit generic and global 64-bit `.ptr` kernel arguments. Recover indexed scalar accesses and compatible fixed-offset record layouts, including direct members for by-value aggregates. Keep raw offsets or byte arrays for ambiguous layouts; do not infer pointer types from unannotated integers.
  - The `loop_shapes` NVCC fixture covers signed and unsigned counted loops, a countdown, an early `break` with the counter used afterwards, and nested loops. It is one of 10 readable goldens and 14 fixtures compiled by `cuda_compile_emitted` (226 modules including the 212 generated probe modules).

## Instruction checklist

### Integer Arithmetic (25/25)

- [x] `add` — `u16 u32 u64 s16 s32 s64`, `.sat` × `s32` (all targets) and `u32` (sm_107f/sm_120f), `u16x2 s16x2` (PTX 8.0, sm_90), `{.sat}` × `u8x4 s8x4` and `.sat` × `u16x2 s16x2` (PTX 9.2, sm_107f/sm_120f), `.f32 {.rnd}{.ftz}{.sat}`, `{.rnd}{.ftz}.f32x2` (PTX 8.6, sm_100), `.f64 {.rnd}`, `{.rn}{.ftz}{.sat}` × `f16 f16x2`, `{.rn}` × `bf16 bf16x2`; `.cc` below.
- [x] `sub` — integer types, `.sat.s32`, `{.sat}` × `u8x4 s8x4` (PTX 9.2, sm_107f/sm_120f), floating point as `add`.
- [x] `mul` — `.lo`/`.hi` × `u16 u32 u64 s16 s32 s64`, `.wide` × `u16 u32 s16 s32`, `.f32 {.rnd}{.ftz}{.sat}`, `{.rnd}{.ftz}.f32x2` (PTX 8.6, sm_100), `.f64 {.rnd}`, half precision as `add`.
- [x] `mad` — `.lo`/`.hi` × integer types, `.wide` × 16/32-bit, `.hi.sat.s32`, `.f32 .rnd{.ftz}{.sat}`, `.f64 .rnd`, unrounded `{.ftz}{.sat}.f32` on sm_1x targets (the JIT computes it as `fma.rn.ftz{.sat}.f32`, which it renders); `.cc` below.
- [x] `clmad` — `.lo`/`.hi` `.u64` (PTX 9.3, sm_80).
- [x] `mul24` — `.lo`/`.hi` × `u32 s32`.
- [x] `mad24` — `.lo`/`.hi` × `u32 s32`, `.hi.sat.s32`.
- [x] `sad` — `u16 u32 u64 s16 s32 s64`.
- [x] `div` — integer types (division by zero yields all ones), `.f32 .rnd{.ftz}`, `.approx{.ftz}.f32`, `.full{.ftz}.f32`, `.f64 .rnd`.
- [x] `rem` — `u16 u32 u64 s16 s32 s64` (remainder by zero yields the dividend).
- [x] `abs` — `s16 s32 s64`, `.f32 {.ftz}`, `.f64`, `{.ftz}` × `f16 f16x2`, `bf16 bf16x2`.
- [x] `neg` — as `abs`, and `s8x4` (PTX 9.2, sm_107f/sm_120f).
- [x] `min` — integer types, `u16x2 s16x2` and `.relu` × `s16x2 s32` (PTX 8.0, sm_90), `u8x4 s8x4` and `.relu.s8x4` (PTX 9.2, sm_107f/sm_120f), `.f32 {.ftz}{.NaN}{.xorsign.abs}`, three-input `{.ftz}{.NaN}{.abs}.f32` (PTX 8.8, sm_100), `.f64`, `{.ftz}{.NaN}{.xorsign.abs}` × `f16 f16x2`, `{.NaN}{.xorsign.abs}` × `bf16 bf16x2`.
- [x] `max` — as `min`.
- [x] `popc` — `b32 b64`.
- [x] `clz` — `b32 b64`.
- [x] `bfind` — `{.shiftamt}` × `u32 u64 s32 s64`.
- [x] `fns` — `b32`.
- [x] `brev` — `b32 b64`.
- [x] `bfe` — `u32 u64 s32 s64`.
- [x] `bfi` — `b32 b64`.
- [x] `szext` — `.clamp`/`.wrap` × `u32 s32`.
- [x] `bmsk` — `.clamp`/`.wrap` `.b32`.
- [x] `dp4a` — `u32 s32` × `u32 s32`.
- [x] `dp2a` — `.lo`/`.hi` × `u32 s32` × `u32 s32`.

### Extended-Precision Arithmetic (6/6)

- [x] `add.cc` — `u32 s32 u64 s64`.
- [x] `addc` — `{.cc}` × `u32 s32 u64 s64`.
- [x] `sub.cc` — `u32 s32 u64 s64`; the flag holds a carry, not a borrow.
- [x] `subc` — `{.cc}` × `u32 s32 u64 s64`.
- [x] `mad.cc` — `.lo`/`.hi` × `u32 s32 u64 s64`.
- [x] `madc` — `.lo`/`.hi` `{.cc}` × `u32 s32 u64 s64`.

### Floating Point (13/13)

- [x] `testp` — `finite infinite number notanumber normal subnormal` × `f32 f64`.
- [x] `copysign` — `f32 f64`.
- [x] `fma` — `.rnd{.ftz}{.sat}.f32`, `.rnd{.ftz}.f32x2` (PTX 8.6, sm_100), `.rnd.f64`, `.rn{.ftz}{.sat|.relu}` × `f16 f16x2`, `.rn{.relu}` × `bf16 bf16x2`, `.rn.oob{.relu}` × `f16 f16x2 bf16 bf16x2` (PTX 8.1, sm_90; measured: a multiplicand equal to 0x7ff7 up to sign gives +0, the addend is not tested).
- [x] `rcp` — `.rnd{.ftz}.f32`, `.approx{.ftz}.f32`, `.rnd.f64`.
- [x] `rcp.approx.ftz.f64` — identical instruction in `asm`.
- [x] `sqrt` — `.rnd{.ftz}.f32`, `.rnd.f64`. `.approx{.ftz}.f32` (identical instruction in `asm`).
- [x] `rsqrt` — `.approx{.ftz}.f32`, `.approx.f64`.
- [x] `rsqrt.approx.ftz.f64` — as `rcp.approx.ftz.f64`.
- [x] `sin` — `.approx{.ftz}.f32`, `.approx.2pi.ftz.f32`.
- [x] `cos` — as `sin`.
- [x] `lg2` — `.approx{.ftz}.f32`.
- [x] `ex2` — `.approx{.ftz}.f32`, `.approx` × `f16 f16x2`, `.approx.ftz` × `bf16 bf16x2` (identical instruction in `asm`; `hexp2`/`h2exp2` differ from the hardware).
- [x] `tanh` — `.approx` × `f32 f16 f16x2 bf16 bf16x2`.

Mixed and alternate formats of the arithmetic mnemonics above (ISA §§9.7.5–6):

- `add`, `sub`, `fma` with `.f32.{f16,bf16}`, optional `.sat`, all four rounding directions, implicit rounding only on `add`/`sub` (PTX 8.6, sm_100).
- [d] Mixed pairs: `add`/`sub`/`fma` widening `.f16x2` or `.bf16x2` to `.f32x2`, `add`/`sub`/`mul` narrowing `.f32x2`, and `mul` between half and bfloat pairs (36 spellings, PTX 9.4, sm_107f). `fma` B is a full `.f32x2`.
- [d] Four-lane `add`/`sub`/`mul`/`fma` with `e4m3x4` or `e5m2x4` results, `{.rn}{.satfinite}`, all valid combinations of `e5m2x4 e4m3x4 e3m2x4 e2m3x4 e2m1x4 e2m1p4x4 ue8m0x4` (896 spellings, PTX 9.4, sm_100a or sm_103a).

### Comparison and Selection (4/4)

- [x] `set` — every relation, `{.and,.or,.xor}`, `{.ftz}`; `u32 s32` results from bit/integer (per relation), `f32 f64`, and half sources; `f32 f16 bf16` results from bit/integer/`f32`/`f64` sources, and `f16 bf16` results also from `f16` (`bf16` also from `bf16`); `u16 s16` results from `f16 bf16`; `f16x2`/`bf16x2` results from their own type.
  - [d] Packed integer `set.CmpOp.{u8x4,s8x4,u16x2,s16x2}`: `eq ne lt le gt ge` plus `lo ls hi hs` on unsigned lanes only (32 spellings, PTX 9.4, sm_107f).
- [x] `setp` — the same relations, combinations, and `.ftz` on bit/integer, `f32 f64 f16 f16x2 bf16 bf16x2` sources, `p|q` and sink destinations.
- [x] `selp` — bit and integer types, `f32 f64`.
- [x] `slct` — bit/integer/`f32`/`f64` results × `.s32` or `{.ftz}.f32` selectors.

### Logic and Shift (9/9)

- [x] `and` — `b16 b32 b64 pred`.
- [x] `or` — `b16 b32 b64 pred`.
- [x] `xor` — `b16 b32 b64 pred`.
- [x] `not` — `b16 b32 b64 pred`.
- [x] `cnot` — `b16 b32 b64`.
- [x] `lop3` — `.b32` with an immediate table 0–255; `.and`/`.or` with `d|p` (`d` may be `_`) and `q`, `!q`, or an immediate `q`.
- [x] `shf` — `.l`/`.r` × `.clamp`/`.wrap` `.b32`; immediate amounts keep their low 32 bits.
- [x] `shl` — `b16 b32 b64`, register or immediate amount, amounts ≥ width clamp.
- [x] `shr` — `b16 b32 b64` and `u16 u32 u64 s16 s32 s64`, clamped.

### Data Movement and Conversion (45/45)

- [x] `mov` — bit/integer/`.pred`/`f32`/`f64` registers and immediates; variable, parameter, and device-function addresses; `.b16/.b32/.b64` pack/unpack of two or four elements; `%tid %ntid %ctaid %nctaid` (`.x/.y/.z/.w`), `%laneid %warpid %nwarpid %smid %nsmid %gridid %lanemask_{eq,le,lt,ge,gt} %clock %clock_hi %clock64 %globaltimer{,_lo,_hi} %dynamic_smem_size %total_smem_size %envreg<n>`, `%clusterid %nclusterid %cluster_ctaid %cluster_nctaid` (`.x/.y/.z/.w`), `%cluster_ctarank %cluster_nctarank %is_explicit_cluster`, `%pm0`–`%pm7` and `%pm0_64`–`%pm7_64` (undefined values; probed as monotonic counters, measured 0 on sm_120), `%reserved_smem_offset_{begin,end,cap,0,1}`, `%aggr_smem_size` (measured: the reserved capacity plus the exact static and dynamic bytes), `%current_graph_exec` (0 outside device graphs), `%locality_domain_id` and `%locality_domain_supplemental_sm` (PTX 9.5, sm_100; run on sm_120). Rejected: `%perctamemoryoffset`/`%perctamemorysize` (ptxas requires the entry's `.minperctamemory`, which CUDA C++ cannot declare), label addresses (ptxas: "Arguments mismatch").
  - Vector copies: `mov.v2` (16/32/64-bit) and `mov.v4` (16/32-bit) for integer, bit and f32/f64 types where the vector fits in 128 bits. Braced copies and packs can mix compatible ordinary registers and special-register components, not special registers and literals. Whole four-component special registers support 32-bit integer/bit vector copies and `mov.b128` packs. All eight `.w` components read zero; cluster target restrictions still apply.
  - `mov.b128` (PTX 8.3, sm_70): two 64-bit or four 32-bit elements (unpack sinks allowed), full register copies and integer literals zero-extended from 64 bits. Packs accept exact-width literal bits, e.g. `mov.b64` with `{0f3f800000,0f40000000}` gives `0x400000003f800000`; the JIT rejects `{1.0,2.0}` and a whole `%ntid` as `mov.b64` sources.
- [x] `shfl` — `.up/.down/.bfly/.idx.b32`, optional `|p`, targets below sm_70 (or PTX < 6.4). GPU differential with `KERNELDEC_LEGACY_NVCC` (CUDA 12.9, `compute_60`).
- [x] `shfl.sync` — `.up/.down/.bfly/.idx` `.b32`, optional `|p`.
- [x] `prmt` — `.b32` with every mode.
- [~] `ld` — `b/u/s` 8–64 bits, `f32`, `f64`, `.b128`, `.v2` and `.v4` through 128 bits; 256-bit global and generic `.v8`/`.v4` on sm_100. `.weak`, `.volatile`, `.relaxed`/`.acquire` × `.cta/.cluster/.gpu/.sys`, `.ca/.cg/.cs/.lu/.cv`, `.mmio`, `.proxy::readonly` in their supported spaces. Global and generic: L1 eviction (including `.L1::evict_unchanged`), L2 eviction on 256-bit vectors, `.L2::cache_hint` and `.L2::{64B,128B,256B}` prefetch, `[reg±off].unified` on weak loads and direct UUID global loads (compile-only).
  - For 256-bit global and generic `.v8` of 32-bit or `.v4` of 64-bit elements (PTX 8.8, sm_100), `_` skips the corresponding memory access in `ld`, `ld.global.nc` and `st`. Masked vectors retain the identical transaction in `asm`, not a full access with discarded values. All-sink vectors are rejected.
  - `.shared::cluster` includes ordered and volatile vectors, explicit `.weak`, cache operators and scalar `.b128` (PTX 8.3, 8.4 for `.sys`).
  - Kernel `ld{.weak}.param{::entry}` supports constant or register indexes, `.b128` and optional `.ca/.cg/.cs/.lu/.cv`. Taking a named kernel parameter's address requires sm_70; `.weak` requires PTX 6.0 and sm_70, explicit `::entry`/`::func` PTX 8.3.
  - Scalar transfers (`ld`, `ldu`, `st`) also accept one-element tuples. A constant index into a `.func` input array scales by the declared element size; register indexes into these parameters are rejected.
  - By-value `ld{.weak}.param{::func}` supports `.ca/.cg/.cs/.lu/.cv` on scalar and vector transfers that together read a complete scalar or array result immediately after a call (see `call`). Cached callee input loads remain unsupported. Scalar `.b128` loads are rejected in both caller and callee: the sm_120 driver JIT loses the upper half. `.v2.b64` and two `.b64` loads preserve both halves.
- [x] `ld.global.nc` — same types and vectors as `ld.global`, `.ca/.cg/.cs` combined with policy and prefetch, or L1 and L2 priorities combined with policy and prefetch. Cache operators before or after `.nc` count once (`.ca.nc` and `.nc.ca` are aliases).
- [x] `ldu` — `{.global}`, scalars including `.b128`, `.v2`/`.v4` up to 128 bits (ptxas rejects 64-bit `.v4`: "Vector type too large").
- [~] `st` — `.wb/.cg/.cs/.wt`, `.relaxed`/`.release`, `.mmio`, L1 and L2 eviction priorities and `.L2::cache_hint`. Scalar and vector widths as for `ld`; `.shared::cluster` includes ordered and volatile vectors, explicit `.weak`, cache operators and scalar `.b128`. `st{.weak}.param{::func}` supports call staging and return values, including `.b128` stores. `.wb/.cg/.cs/.wt` apply to scalar and vector transfers that together stage a complete scalar or array argument immediately before a call (see `call`), not callee return stores.
  - Vector stores accept typed integer and floating-point literals alongside registers. Only the 256-bit forms above allow `_`; skipped elements retain their previous bytes.
- [x] `st.async` — `{.weak}{.shared::cluster}.mbarrier::complete_tx::bytes`, 32/64-bit scalars and `.v2`, `.v4` of 32-bit elements, scalar `.b128` from PTX 9.2. `.{release.gpu,release.sys,mmio.release.sys}{.global}` × 14 scalar types (PTX 8.7, sm_100).
- [d] `multimem.st.async` — `.release.{gpu,sys}{.global}` × 14 types; PTX 9.3, sm_100; compile-only probes (every spelling).
- [x] `st.bulk` — `{.weak}{.shared::cta}` with a constant or register size (a multiple of 8) and `initval` 0 (`cuda::ptx::st_bulk` for `.weak.shared::cta`, otherwise `asm` of the identical instruction; sm_100, runs on sm_120).
- [d] `multimem.ld_reduce` — none/`.weak`/`.{relaxed,acquire}.{cta,cluster,gpu,sys}` × `{.global}` × integer ops and the float/fp8 `.op{.acc}{.vec}` table; PTX 8.1 (`.acc::f32` 8.2, fp8/`.acc::f16` 8.6 on sm_100f/sm_101f/sm_110f/sm_120a/sm_121a), sm_90; compile-only probes for every spelling.
- [d] `multimem.st` — none/`.weak`/`.{relaxed,release}.scope` × `{.global}` × integer and float/fp8 `.vec` types; compile-only probes.
- [d] `multimem.red` — none/`.{relaxed,release}.scope` × `{.global}` × integer ops and `.add{.vec}` half/f32/f64; compile-only probes.
- [x] `prefetch` — `{.global,.local}` × `.L1`/`.L2`, `.global.L2::evict_last`/`evict_normal`, `{.global}.L1::32B.valid_addr` (PTX 9.4, sm_90), `{.const,.param}.tensormap` (PTX 8.0, sm_90). Tensor-map parameters use 128-byte descriptors aligned to 64 bytes.
- [x] `prefetchu` — `.L1`.
- [x] `applypriority` — `{.global}.L2::evict_normal` with size 128.
- [d] `applypriority.async.bulk` — `{.global}.bulk_group.L2::evict_normal` (sm_107f).
- [d] `applypriority.async.bulk.tensor` — `.1d`–`.5d{.global}.bulk_group{.tile}.L2::evict_normal`, `.tile::gather4` (2D, five coordinates), `.im2col` (3D–5D, dimension − 2 offsets), `.im2col::w{::128}` (3D–5D, wHalo/wOffset), each `{.override::global_address}`, and tile modes with `.override::global_address.override::global_dim` (1D) or `.override::global_dim_stride` (2D–5D; 8-bit size registers bind as 16-bit `asm` operands, which the ISA allows); in `asm`; PTX 9.4, sm_107f; compile-only probes.
- [x] `discard` — `{.global}.L2` with size 128 (identical instruction in `asm`).
- [x] `createpolicy` — `.fractional` and `.range{.global}` × primary/secondary priorities, `.cvt.L2.b64`, `.range.fabric` × priorities with a 32-bit endpoint register and 64-bit offset register (PTX 9.4, sm_100; runs on sm_120, where the policy equals `.range` of the offset).
- [x] `isspacep` — `.global`, `.shared{::cta}`, `.shared::cluster`, `.local`, `.const`, `.param{::entry}`.
- [x] `cvta` — `cvta{.to}` × `.global`, `.shared{::cta}`, `.shared::cluster`, `.local`, `.const`, `.param{::entry}` `.u64`, from registers, variable names, or kernel parameter names. Rejected: `.u32` (32-bit addressing only; ptxas 13.5 fails with "32-Bit compilation is no longer supported" on every target).
- [x] `cvt` — all 64 integer pairs; integers ↔ `f16 bf16 f32 f64` and float ↔ float with the ISA-required rounding (`.rn/.rz/.rm/.rp`, `.rni/.rzi/.rmi/.rpi`), `.ftz`, `.sat`, `.relu`, `.satfinite`; `cvt.{rn,rz}{.relu}{.satfinite}.{f16x2,bf16x2}.f32`; `.tf32` from `.f32` (`.rna{.satfinite}`, `.rn/.rz{.satfinite}{.relu}`); `e4m3x2 e5m2x2 e2m3x2 e3m2x2 e2m1x2` packs from `.f32` pairs, `.f16x2`, `.bf16x2` (`.rn.satfinite{.relu}`) and unpacks to `.f16x2`/`.bf16x2`; `ue8m0x2` from `.f32`/`.bf16x2` (`.rz/.rp{.satfinite}`) and to `.bf16x2`; `s2f6x2` from `.f32`/`.bf16x2` (`.rn.satfinite{.relu}{.scaled::n2::ue8m0}`) and to `.bf16x2` (sm_120a, `asm`); `.scaled::n2::ue8m0` on `.bf16x2` results from fp8/fp6/fp4 (sm_120f, `asm`). [d]: `.rs` on `.f16x2/.bf16x2` and `e4m3x4 e5m2x4 e2m3x4 e3m2x4 e2m1x4` results (sm_100a/103a/107a, PTX 8.7); `.rz`, `.pzo` and `.scaled::n1::ue8m0` on fp8/fp6/fp4 packs, `.pzo` on `.f16/.bf16/.f16x2/.bf16x2/.tf32` results, `ue5m3x2` packs and unpacks (sm_107f, PTX 9.4); `.rz.s2f6x2` (sm_107a only: ptxas 13.5 rejects it on the other `.s2f6x2` targets). 1214 spellings. Modifiers can also follow the type pair (`cvt.rn.bf16.f32.pzo`, `cvt.bf16.f16.rz`). Directed `.ftz` `f32`→`f16` preserves the exact instruction.
- [x] `cvt.pack` — `.sat` × `u16 s16` from `.s32`, `u8 s8 u4 s4 u2 s2` from `.s32` with a `.b32` fill operand.
- [x] `mapa` — `.u64` on generic addresses, `.u32` on generic addresses (low 32 bits), `.shared::cluster.{u32,u64}` from registers or `.shared` variables.
- [x] `getctarank` — `.u32`/`.u64` on generic addresses, `.shared::cluster.{u32,u64}`.
- [x] `cp.async` — `.ca` (4, 8 or 16 bytes) and `.cg` (16 bytes) `.shared{::cta}.global` × `{.L2::cache_hint}` × `{.L2::64B,.L2::128B,.L2::256B}` with optional src-size or ignore-src (16-byte `.ca`, cache-hinted and prefetch-size copies as `asm` of the identical instruction).
- [x] `cp.async.commit_group`
- [x] `cp.async.wait_group`
- [x] `cp.async.wait_all`
- [x] `cp.async.bulk` — `.shared::cta.global{.L2::cache_hint}{.ignore_oob}`, `.shared::cluster.global{.multicast::cluster{::16b}}{.L2::cache_hint}`, `.shared::cluster.shared::cta` (faults outside cluster launches), `.global.shared::cta.bulk_group{.L2::cache_hint}{.cp_mask}`. [d]: `.weak`/`.relaxed.{cta,cluster,gpu,sys}` (`.b128`) forms (sm_100f), report mechanisms and `::32b` multicast (sm_107f); compile-only probes.
- [x] `cp.reduce.async.bulk` — `.global.shared::cta.bulk_group{.L2::cache_hint}` with every ISA operation and type, including `.noftz`, and `{.relaxed.{cta,cluster,gpu,sys}}`; `.shared::cluster.shared::cta.mbarrier::complete_tx::bytes{.relaxed.{cta,cluster}}` × the `.shared::cluster` operation/type table (cluster launches).
- [x] `cp.async.bulk.prefetch` — `.L2.global{.L2::cache_hint}`; [d] `.L2.global.L2::evict_last` (PTX 9.4, sm_107f).
- [d] `multimem.cp.async.bulk` — `{.weak,.relaxed.scope …b128}{.cp_mask}`; PTX 9.1/9.3, sm_90 (`.cp_mask` sm_100, ordered forms sm_90a/sm_100f/sm_110f); compile-only probes.
- [d] `multimem.cp.reduce.async.bulk` — `{.relaxed.scope}` × the ISA op/type table (`.add.noftz` f16/bf16/f32); compile-only probes.
- [x] `cp.async.bulk.tensor` — `.1d`–`.5d`, `{.tile}`, im2col (`.3d`–`.5d`) and gather4 (`.2d`) loads into `.shared::cta` and `.shared::cluster{.multicast::cluster{::16b}}`, `im2col::w` into `.shared::cta`, tile and `im2col_no_offs` stores, each `{.L2::cache_hint}`. [d]: gather4 multicast and `im2col::w` into `.shared::cluster`, scatter4, `im2col::w::128`, `.cta_group` (sm_100a), `im2col_no_offs::w`, report mechanisms, `::32b` multicast (sm_107f). [d] `.override::global_address`, dimension and stride overrides (sm_107f; 5514 spellings).
- [x] `cp.reduce.async.bulk.tensor` — `.1d`–`.5d`, `{.tile}` and `im2col_no_offs` (`.3d`–`.5d`), all 8 operations, `{.L2::cache_hint}`. [d]: `im2col_no_offs::w` (sm_107f). [d] Address, dimension and stride overrides (sm_107f; 416 spellings).
- [x] `cp.async.bulk.prefetch.tensor` — `.1d`–`.5d.L2.global{.tile}` and im2col (`.3d`–`.5d`), `{.L2::cache_hint}`. [d]: gather4, `im2col::w{::128}` (sm_100a), `.L2::evict_last` (sm_107f). [d] Address, dimension and stride overrides (sm_107f; 90 spellings).
- [x] `cp.async.bulk.commit_group`
- [x] `cp.async.bulk.wait_group` — `{.read}`, `.sync_restrict::proxy::async` (PTX 9.5, sm_100).
- [x] `tensormap.replace` — `.tile` × every field, ordinal and alloc class, generic/`.global`/`.shared::cta` (PTX 8.3, `.alloc_class` 9.5; sm_120a/f); [d]: `swizzle_mode` 4 (sm_103a/sm_107a).
- [x] `tensormap.query.alloc_class_large` — generic/`.global`/`.shared::cta`/`.const`/`.param{::entry}` with a 64-bit address.
- [d] `spcompress` — every `.b8/.b16 .b2/.b4 .sp::2:4 .x1–.x64` spelling (28, sm_107a).
- [d] `spdecompress` — the 143 spellings the ISA validity conditions allow (sm_107a).

### Fabric (10/10)

- [d] `fabric.try_get` — every ISA spelling (sm_100); compile-only probes.
- [d] `fabric.try_put` — every ISA spelling (sm_100); compile-only probes.
- [d] `fabric.try_red` — every ISA spelling (sm_100); compile-only probes.
- [d] `fabric.try_pullred` — every ISA spelling (sm_100); compile-only probes.
- [d] `fabric.submit` — every ISA spelling (sm_100); compile-only probes.
- [d] `fabric.wait` — every ISA spelling (sm_100); compile-only probes.
- [d] `fabric.try_get.async.tensor` — every ISA spelling (PTX 9.4, sm_107f); compile-only probes.
- [d] `fabric.try_put.async.tensor` — every ISA spelling (PTX 9.4, sm_107f); compile-only probes.
- [d] `fabric.try_red.async.tensor` — every ISA spelling (PTX 9.4, sm_107f); compile-only probes.
- [d] `fabric.try_atom` — every ISA spelling (sm_100); compile-only probes.

### Texture (4/4)

- [~] `tex` — `{.base,.level,.grad}` × `1d 2d 3d a1d a2d cube acube` `.v4.{f32,s32,u32,f16}.f32` and `.v2.f16x2.f32`, `tex{.base}.1d.v4.{f32,s32,u32}.s32` on linear buffers, register or immediate offset vectors (not on cubemaps; immediates outside -8..7 act as registers, measured), `.s32` texel fetches on `2d 3d a1d a2d` with `{.base}` (out of range reads 0) or `.level` (`.s32` level; indexes and layers clamp, levels outside the chain read 0), measured on sm_120, depth compare (not on 3d; no effect on CUDA textures), residency `d|p` on every geometry; `[d]` `tex{.base}.{2dms,a2dms}` (doc-derived: CUDA cannot create multisample textures).
  - Integer 1D buffer fetches accept offsets and `.level`; integer gradients on `2d 3d a1d a2d` interpret spatial coordinates as float bits. `tex.grad.1d.v4.{f32,s32,u32,f16}.s32` and `tex.grad.1d.v2.f16x2.s32` are preserved verbatim. On sm_120 all five returned zero with residency true for linear buffers, plain arrays and mipmapped arrays (16384 inputs per resource and result type; nonzero controls).
  - Typed coordinate, gradient, LOD and depth literals, padded coordinates and offsets, vector-register sources and partial `.v4` destinations. Integer registers can carry floating result and coordinate vectors, but not depth. Even 1D gradients require braces. `ptxas` rejects unbracketed indirect handles, all-discard results and `.f16x2` discards. Missing: module-scope references and explicit samplers.
- [x] `tld4` — `.{r,g,b,a}.{2d,a2d,cube,acube}.v4.{f32,s32,u32}.f32`, optional `d|p`, partial destinations, register or immediate offsets (2d/a2d), depth compare. Rejected: explicit samplers (as `tex`).
- [~] `txq` — `{.level}.{width,height,depth}.b32`. [d] Ten further unified queries (`channel_*`, `normalized_coords`, `array_size`, `num_mipmap_levels`, `num_samples`, `filter_mode`, `addr_mode_*`); these fault with `CUDA_ERROR_INVALID_HANDLE` on CUDA texture objects. Missing: `force_unnormalized_coords` requires a `.samplerref` in independent mode. `ptxas` accepts an indirect `.u64` in either mode, but NVCC does not preserve `texmode_independent`.
- [x] `istypep` — `.texref`, `.samplerref`, `.surfref`.

### Surface (4/4)

- [x] `suld` — `.b` × `1d 2d 3d a1d a2d` × `{,.ca,.cg,.cs,.cv}` × `b8 b16 b32 b64` scalar or `.v2`, `b8 b16 b32` `.v4`, `.trap/.clamp/.zero`. Rejected: `.v4.b64` and an omitted clamp mode (`ptxas` rejects both).
- [x] `sust` — `.b` as `suld` with `{,.wb,.cg,.cs,.wt}`; `.p` × geometries × `{,.v2,.v4}.b32` × clamp modes. Rejected: `.v4.b64`, an omitted clamp mode (`ptxas` rejects both), and `.p` with a cache operator (not in the ISA syntax).
- [x] `sured` — `.b.add.{u32,s32,u64}`, `.b.{min,max}.{u32,s32,u64,s64}`, `.b.{and,or}.b32`, `.p.{add,min,max,and,or}.b32`, `.p.{min,max}.b64` × `1d 2d 3d` × `.trap/.clamp/.zero` (ptxas rejects a1d/a2d).
- [x] `suq` — `.{width,height,depth}.b32`; [d] `channel_data_type`, `channel_order`, `array_size`, `memory_layout` (assemble but fail module load).

### Control Flow (5/5)

- [x] `bra` — `{.uni}`, guarded.
- [x] `brx.idx` — `{.uni}` `.u32` index with `.branchtargets` lists.
- [x] `call` — `{.uni}`, direct and indirect, zero or more results, `.param` staging blocks, registers, or literals as arguments. External byte-array arguments and results require an exact CUDA ABI layout (see Beyond instructions).
  - Named vector-register arguments and results (`.reg .v2`/`.v4`, 32–128 bits) pass lane by lane, including through matching prototypes. A scalar `.reg .b128` is not interchangeable with `.v2 .b64`.
  - A direct local call can omit a final `.param .b8 args[]` or supply a sized byte array of the declared alignment (PTX 6.0, sm_30). Indirect, external, address-taken and cached variadic calls remain unsupported.
  - Indirect calls take a `.callprototype`, a `.calltargets` list or a call table, e.g. `call (ret), %ptr, (arg), table;`. The table is an earlier module- or body-scope `.global` or `.const` `.u64` array initialized entirely with names of previously declared functions with matching signatures. `%ptr` holds the function address, not a table index.
  - Cached caller transfers retain adjacent argument stores, the real call and result loads together in scoped `asm volatile`. Direct and indirect calls support naturally aligned 32/64-bit scalar `.param` slots and arrays with an exact CUDA struct layout, at most one result, void calls and discarded results. No cached staging with a `.reg` ABI or `enable_smem_spilling`.
  - Transfers use `b/u/s` 8–64 bits or `f32/f64`, scalar or `.v2`/`.v4` through 128 bits, plus scalar `.b128` stores only. Pieces may mix widths and appear out of offset order, but must be naturally aligned and cover each staged slot exactly once, without gaps, overlaps or aliases. Transfers must be unguarded in one straight-line sequence with no intervening labels. The call itself may be guarded or `.uni`.
- [x] `ret` — `{.uni}`, guarded, including returns from `.func`.
- [x] `exit` — in kernels; rejected inside device functions.

### Parallel Synchronization and Communication (31/31)

- [x] `bar` — `{.cta}.sync` and `{.cta}.arrive` on barriers 0–15 with optional thread count; `{.cta}.red.{popc.u32,and.pred,or.pred}` on barriers 0–15 with optional thread count (barrier 0 without a count is `__syncthreads_*`, others inline `asm`).
- [x] `barrier` — `barrier{.cta}.sync{.aligned}`, `{.cta}.arrive{.aligned}`, `{.cta}.red.*{.aligned}` (unaligned reductions as inline `asm`, probed with divergent arrivals).
- [x] `bar.warp.sync`
- [x] `barrier.cluster` — `.arrive{.release,.relaxed}{.aligned}`, `.wait{.acquire}{.aligned}`.
- [x] `membar` — `.cta .gl .sys`, `membar.proxy.{alias,async}` (inline `asm`; `membar.proxy.async.<space>` is rejected by ptxas).
- [x] `fence` — `{.sc,.acq_rel}` × `.cta .cluster .gpu .sys`, `{.acquire,.release}` × `.cta .cluster .gpu .sys`, `fence.proxy.async{.global,.shared::cta,.shared::cluster}`, `fence.proxy.alias{.acquire.sys,.release.sys}`, `fence.proxy.async::generic.{acquire.sync_restrict::shared::cluster,release.sync_restrict::shared::cta,release.sync_restrict::shared::cluster::read}.cluster`, `fence.proxy.{generic::fabric,fabric::generic,fabric::fabric}.alias.{acquire,release}.sys` (sm_100, runs on sm_120), `fence.mbarrier_init.release.cluster`, `fence.acquire.sync_restrict::shared::cluster.cluster`, `fence.release.sync_restrict::shared::cta.cluster`, `fence.alias.sync_restrict::read.release.sys`, `fence.proxy.tensormap::generic.release.{cta,cluster,gpu,sys}` and `.acquire.{cta,cluster,gpu,sys} [a], 128`.
- [x] `atom` — `.global`, `.shared{::cta}`, `.shared::cluster`, generic; `{.relaxed,.acquire,.release,.acq_rel}{.cta,.cluster,.gpu,.sys}`: `and or xor exch cas` × `b32 b64`, `cas.b16`, `add` × `u32 s32 u64 f32 f64`, `min max` × `u32 s32 u64 s64`, `inc dec` × `u32`, `add.noftz` × `f16 f16x2 bf16 bf16x2` and `.f32` (PTX 9.4, sm_90; also on `.shared::cluster`); `exch cas` × `.b128` on `.global`/`.shared{::cta}`/generic (PTX 8.3/8.4 for `.sys`, sm_90); `.L2::cache_hint` on `.global`/generic for every operation but `cas` (PTX 7.4, sm_80); vectors on `.global`/generic (PTX 8.1, sm_90): `add{.noftz}.v2/.v4.f32`, `{add,min,max}.noftz` × `.v2/.v4/.v8` `f16 bf16` and `.v2/.v4` `f16x2 bf16x2`, destination sinks allowed. Ordered/scoped counters and half adds, `.noftz.f32`, cache hints and vectors other than relaxed `float2`/`float4` `atomicAdd` render as the identical asm. Measured: vector half `min`/`max` order -0 below +0; packed half adds on another CTA's `.shared::cluster` window give wrong results on sm_120 (probes address the own window).
  - `.shared::cluster` also supports `.b128` exchange and CAS with every legal scope and order (PTX 8.3, 8.4 for `.sys`). Discarding the result with `_` does not turn an atomic into `red`.
  - Ordinary `.b128` stores, exchange inputs and CAS comparands accept integer literals, zero-extended from 64 bits. A CAS replacement must be a register. So must `st.async.b128`: a literal gives an eight-byte completion and can stall a barrier.
- [x] `red` — as `atom` without `exch`/`cas`, semantics `.relaxed`/`.release`.
- [x] `red.async` — `.relaxed.cluster{.shared::cluster}.mbarrier::complete_tx::bytes` × `inc dec` `.u32`, `min max` `u32 s32`, `and or xor` `.b32`, `add` `u32 s32 u64`; `.{release.gpu,release.sys,mmio.release.sys}{.global}.add` × `u32 s32 u64 s64` (PTX 8.7, sm_100).
- [d] `multimem.red.async` — `.release.{gpu,sys}{.global}.add.{u32,s32,u64}`; PTX 9.3, sm_100; compile-only probes.
- [x] `vote` — `.all/.any/.uni.pred`, `.ballot.b32`, negated source, targets below sm_70 (or PTX < 6.4); tested with the same compiler as `shfl`.
- [x] `vote.sync` — `.all .any .uni` `.pred`, `.ballot.b32`, negated source.
- [x] `match.sync` — `.any`/`.all` × `b32 b64`, optional `|p`.
- [x] `activemask`
- [x] `redux.sync` — `add min max` × `u32 s32`, `and or xor` × `b32`; [d] `min max` `{.abs}{.NaN}.f32` (sm_100a/sm_100f, not runnable on the test GPU: compile-only probes).
- [x] `griddepcontrol` — `.launch_dependents`, `.wait`.
- [x] `elect.sync`
- [x] `mbarrier.init` — `{.shared{::cta}}.b64`.
- [x] `mbarrier.inval` — `{.shared{::cta}}.b64`.
- [x] `mbarrier.expect_tx` — `{.relaxed.{cta,cluster}}{.shared{::cta},.shared::cluster}.b64`.
- [x] `mbarrier.complete_tx` — as `mbarrier.expect_tx`.
- [x] `mbarrier.arrive` — `{.noComplete}`, `.expect_tx`, `.release`/`.relaxed` × `.cta`/`.cluster`, `{.shared{::cta}}.b64` with a state register or `_`, `.shared::cluster` sink arrivals with implicit, CTA or cluster scope, optional count. [d] `.multicast::cluster::32b` (sm_107f).
- [x] `mbarrier.arrive_drop` — same arrival scopes, counts and applicable multicast forms.
- [x] `cp.async.mbarrier.arrive` — `{.noinc}{.shared{::cta}}.b64`.
- [x] `mbarrier.test_wait` — `{.parity}`, `.acquire`/`.relaxed` × `.cta`/`.cluster`, `{.shared{::cta}}.b64`.
- [x] `mbarrier.try_wait` — as `mbarrier.test_wait`, with optional time hint.
- [x] `mbarrier.pending_count` — `.b64`.
- [x] `mbarrier.check_layout` — `.layout::v0`/`.layout::v1`, `{.shared::cta}.b64` (generic addresses render as the `.shared::cta` form).
- [x] `tensormap.cp_fenceproxy` — `.global.shared::cta.tensormap::generic.release.{cta,cluster,gpu,sys}.sync.aligned`, size 128 (warp-cooperative on sm_120).
- [x] `clusterlaunchcontrol.try_cancel` — `{.shared::cta}{.multicast::cluster::all}.b128` (sm_100; multicast requires an architecture- or family-specific target).
- [x] `clusterlaunchcontrol.query_cancel` — `.is_canceled.pred`, `.get_first_ctaid{.v4,::x,::y,::z}.b32` `.b128`. GPU probes check scalar/vector agreement and exact coverage of the grid by started and canceled clusters.

### Matrix and tensor core (wmma/mma/wgmma/tcgen05) (28/28)

`wmma`, `mma`, `ldmatrix`, `stmatrix`, `movmatrix` and `wgmma` use inline PTX
to preserve fragment layouts. `tcgen05` uses a libcu++ wrapper when it emits
the same instruction, and inline PTX otherwise.

- [x] `wmma.load` — `.a/.b` × `.row/.col` × `.m16n16k16/.m8n32k16/.m32n8k16` × `f16 s8 u8 bf16`, `.m16n16k8.tf32`, `.m8n8k4.f64`, `.row` A/`.col` B `.m8n8k32` × `s4 u4` and `.m8n8k128.b1`; `.c` × `f16 f32 s32` on the three shapes, `.m16n16k8.f32`, `.m8n8k4.f64`, `.m8n8k32/.m8n8k128.s32`; generic, `.global`, `.shared{::cta}`; optional stride (register or immediate).
- [x] `wmma.store` — `.d` with the `.c` types and shapes.
- [x] `wmma.mma` — every layout pair: `.f16`/`.f32` × `.f16`/`.f32` and `.s32.{s8,u8}{.satfinite}` on the three shapes, `.bf16`, `.m16n16k8.tf32`, `.m8n8k4{.rn,.rz,.rm,.rp}.f64`; `.row.col` `.m8n8k32.{s4,u4}{.satfinite}`, `.xor/.and.popc` `.m8n8k128.b1`.
- [x] `mma` — `.m8n8k4` `.f16` (every layout, `f16/f32` accumulators), `.m16n8k8/k16` `.f16`, `.bf16`, `.tf32` (`.m16n8k4/k8`), `.e4m3/.e5m2` `.m16n8k16/k32` with `f16/f32` accumulators (sm_89), `.f64` `.m8n8k4` (sm_80) and `.m16n8k4/k8/k16` (sm_90) with optional `.rn/.rz/.rm/.rp`, `{.satfinite}` `.u8/.s8` (`.m8n8k16`, `.m16n8k16/k32`) and `.u4/.s4` (`.m8n8k32`, `.m16n8k32/k64`), `.b1` `.xor/.and.popc` (`.m8n8k128`, `.m16n8k128/k256`), `.kind::f8f6f4` `.m16n8k32` (sm_120a/sm_120f). `.kind::{mxf8f6f4,mxf4,mxf4nvf4}.block_scale{.scale_vec::NX}` `.m16n8k32/k64` with `ue8m0`/`ue4m3` scales and `.f32` accumulators (sm_120a/sm_120f).
- [x] `ldmatrix` — `.m8n8.{x1,x2,x4}{.trans}{.shared{::cta}}.b16`; `.m16n16.{x1,x2}.trans` and `.m8n16.{x1,x2,x4}` `.b8` and `.b8x16.{b6x16_p32,b4x16_p64}` (PTX 8.6, sm_100f/sm_120f), `.m8n16.s8.s4` (PTX 9.4, sm_90a/sm_120f).
- [x] `stmatrix` — `.m8n8.{x1,x2,x4}{.trans}{.shared{::cta}}.b16` (sm_90). `.m16n8.{x1,x2,x4}.trans.b8` (PTX 8.6, sm_100f/sm_120f).
- [x] `movmatrix` — `.m8n8.trans.b16`.
- [x] `mma.sp` — `.m16n8k16/k32` `.f16` (`f16`/`f32` accumulators) and `.bf16`, `.m16n8k8/k16.tf32`, `.m16n8k64` `.e4m3/.e5m2` (`.f32`), `{.satfinite}` `.u8/.s8` (`.m16n8k32/k64`) and `.u4/.s4` (`.m16n8k64/k128`); the sparsity selector must be a literal in the ISA range.
- [x] `mma.sp::ordered_metadata` — the `mma.sp` forms, `.m16n8k64` `.e4m3/.e5m2` with `.f16` accumulators and `.kind::f8f6f4` (sm_120a/sm_120f). `.block_scale` as `mma` (sparse `.kind::mxf4/.kind::mxf4nvf4` on sm_120a only).
- [d] `wgmma.mma_async` — `.sync.aligned.m64nNk16` `.f16` (`.f16`/`.f32` accumulators) and `.bf16`, `.m64nNk8.tf32`, `.m64nNk32` `.e4m3/.e5m2` pairs (`.f16`/`.f32`) with N = 8..256 step 8; `.m64nNk32` `.s32` × `.s8/.u8` pairs with `.satfinite` absent, after the shape, or after the types, and `.m64nNk256.s32.b1.b1.and.popc`, N = 8, 16, 24, 32..256 step 16; A from four registers or a 64-bit descriptor, B descriptor, `scale-d` predicate or 0/1, `imm-scale-a/b` ±1, `imm-trans-a/b` 0/1 (`.f16`/`.bf16`; no `imm-trans-a` with register A); PTX 8.0 (`.s8.u8`/`.u8.s8` 8.4), sm_90a; not runnable on the test GPU: compile-only probes, one per spelling, sampling A source × `scale-d` × immediates × register types × guards.
- [d] `wgmma.mma_async.sp` — the floating and integer forms with doubled K (`k32` `.f16`/`.bf16`, `k16` `.tf32`, `k64` fp8 and integer), `sp-meta` 32-bit register, `sp-sel` 0..1 (`.f16`/`.bf16`/`.tf32`) or 0; PTX 8.2 (`.s8.u8`/`.u8.s8` 8.4), sm_90a; compile-only probes.
- [d] `wgmma.fence` — `.sync.aligned`; PTX 8.0, sm_90a; compile-only probes.
- [d] `wgmma.commit_group` — `.sync.aligned`; PTX 8.0, sm_90a; compile-only probes.
- [d] `wgmma.wait_group` — `.sync.aligned N`, N an integer constant 0..2^32-1; PTX 8.0, sm_90a; compile-only probes.
- [d] `tcgen05.alloc` — `{.exclusive}.cta_group::{1,2}.sync.aligned{.shared::cta}.b32` (`.exclusive` PTX 9.4, sm_100f/sm_110f); `.shared::cta` destination (variable, 32- or 64-bit register, offset) through `cuda::ptx::tcgen05_alloc{_exclusive}`, a generic 64-bit destination in `asm`; `nCols` register or literal. PTX 8.6, sm_100a/sm_101a/sm_110a and the sm_100f/sm_101f/sm_110f families; compile-only probes.
- [d] `tcgen05.dealloc` — `{.exclusive}.cta_group::{1,2}.sync.aligned.b32`; compile-only probes.
- [d] `tcgen05.relinquish_alloc_permit` — `.cta_group::{1,2}.sync.aligned`; compile-only probes.
- [d] `tcgen05.ld` — `.sync.aligned` × `.16x64b/.16x128b/.16x256b/.32x32b/.16x32bx2` × every `.num` of the ISA register-count table × `{.pack::16b}`, `.b32`; 32-bit registers of any type, Tensor Memory address `[r]`/`[r+imm]` (32-bit wrapping), `immHalfSplitoff` a literal 0..2^31-1; `.red` on `.32x32b`/`.16x32bx2` `.x2`–`.x128` spelled `.{u32,s32}.{min,max}` and `.f32.{min,max}{.abs}{.NaN}` with a written `redval` (PTX 8.8, sm_101a/sm_110a and the sm_101f/sm_103f/sm_110f families; libcu++ `tcgen05_ld_red_*` wrappers, `.NaN` in `asm`); `{.red}.spcompress.32x32b.x4`–`.x128.{min,max}.sp::2:4{.abs}.f32.b2` with `mdata`/`cdata` lists (`.NaN` with `.red` only; PTX 9.4, sm_107a; `tcgen05_ld_red_spcompress_*`, the rest in `asm`); compile-only probes.
- [d] `tcgen05.st` — the `tcgen05.ld` shapes and counts with `{.unpack::16b}`; compile-only probes.
- [d] `tcgen05.wait` — `::ld`/`::st` `.sync.aligned`; compile-only probes.
- [d] `tcgen05.cp` — `.cta_group::{1,2}` × `.128x256b`/`.4x256b`/`.128x128b`/`.64x128b.warpx2::{02_13,01_23}`/`.32x128b.warpx4` × `{.b8x16.b6x16_p32, .b8x16.b4x16_p64}`; compile-only probes.
- [d] `tcgen05.shift` — `.cta_group::{1,2}.down` (sm_100a/sm_101a/sm_103a/sm_107a/sm_110a); compile-only probes.
- [d] `tcgen05.mma` — `.cta_group::{1,2}` with `.kind::{f16,tf32,f8f6f4,i8}{.ashift}{.collector::a::{fill,use,lastuse,discard}}` (no `fill`/`use` with `.ashift`, which needs A in Tensor Memory), A from a descriptor or Tensor Memory, optional disable-output-lane (4/8 registers), `enable-input-d` predicate or 0/1, `scale-input-d` 0..15 (`f16`/`tf32`, sm_100a/sm_100f only); `.kind::{mxf8f6f4,mxf4,mxf4nvf4}.block_scale` with the ISA scale-vector combinations (`.scale_vec::NX` sm_100a, `.block16/.block32` PTX 8.8 sm_100f/sm_110f) and `{.collector::a::*}`; `.kind::i8` sm_100a/sm_101a/sm_110a, `.kind::mxf4nvf4` PTX 8.7; PTX 9.4 sm_107f, in `asm`: `.collector::b::{fill,use,lastuse,discard}` after a collector_a usage or `.ashift` (block-scaled kinds: after a collector_a usage), `.kind::ti16` with a mandatory collector_b usage, `.kind::f8f6f4.decompress::lut::b` and `.kind::mxf8f6f4.block_scale.decompress::lut::b{.block32}` with optional collector usages and `[b-decompress-metadata]` after b-desc; compile-only probes.
- [d] `tcgen05.mma.sp` — the `tcgen05.mma` forms with `[sp-meta-tmem]` (`.kind::ti16` too, where the ISA syntax omits it and `ptxas` requires it) except `.decompress::lut::b`; `.kind::mxf4/.kind::mxf4nvf4` on sm_100a/sm_101a/sm_103a/sm_107a/sm_110a (sm_107a with `.collector::b::*`); compile-only probes.
- [d] `tcgen05.mma.ws` — `.cta_group::1.kind::{f16,tf32,f8f6f4,i8,ti16}{.collector::b{0,1,2,3}::{fill,use,lastuse,discard}}` (`.kind::ti16` PTX 9.4, sm_107f), optional zero-column-mask-desc (register or literal); compile-only probes.
- [d] `tcgen05.mma.ws.sp` — the `tcgen05.mma.ws` forms with `[sp-meta-tmem]`; compile-only probes.
- [d] `tcgen05.fence` — `::before_thread_sync`/`::after_thread_sync`; compile-only probes.
- [d] `tcgen05.commit` — `.cta_group::{1,2}.mbarrier::arrive::one{.sync_restrict::shared::read::mma::a}{.shared::cluster}{.multicast::cluster{::16b,::32b}}.b64` (`::16b` PTX 9.4; `::32b` with a 32-bit `ctaMask` and `.sync_restrict` PTX 9.4, sm_107f) with a 16-bit `ctaMask`, in `asm`; compile-only probes.

### Stack Manipulation (3/3)

- [x] `stacksave` — `u32 u64` (identical instruction in `asm`; GPU-verified).
- [x] `stackrestore` — as `stacksave`; a guarded `stackrestore` restores even when the guard is false, which the identical instruction reproduces.
- [x] `alloca` — `u32 u64`, register or immediate size, alignment up to 16 through CUDA `alloca`, larger power-of-two alignments up to 2^23 as the identical instruction in `asm`.

### Scalar Video (9/9)

Scalar sources take registers with byte/half selectors or integer immediates without selectors.
Destination selectors require no secondary operation. SIMD operands remain register-only.

- [x] `vadd` — `.dtype.atype.btype{.sat}{.add,.min,.max}` over `u32 s32`.
- [x] `vsub` — as `vadd`.
- [x] `vabsdiff` — as `vadd`.
- [x] `vmin` — as `vadd`.
- [x] `vmax` — as `vadd`.
- [x] `vshl` — `.dtype.atype.u32{.sat}.{clamp,wrap}{.add,.min,.max}`.
- [x] `vshr` — as `vshl`.
- [x] `vmad` — `.dtype.atype.btype{.po}{.sat}{.shr7,.shr15}`, operand negation.
- [x] `vset` — `.atype.btype.{eq,ne,lt,le,gt,ge}{.add,.min,.max}`.

### SIMD Video (14/14)

Register operands with lane selectors (except `.b1024`, a `ptxas` syntax error) and destination masks.

- [x] `vadd2` — `.dtype.atype.btype{.sat|.add}` over `u32 s32`.
- [x] `vsub2` — as `vadd2`.
- [x] `vavrg2` — as `vadd2`.
- [x] `vabsdiff2` — as `vadd2`.
- [x] `vmin2` — as `vadd2`.
- [x] `vmax2` — as `vadd2`.
- [x] `vset2` — `.atype.btype.{eq,ne,lt,le,gt,ge}{.add}`.
- [x] `vadd4` — as `vadd2`.
- [x] `vsub4` — as `vadd2`.
- [x] `vavrg4` — as `vadd2`.
- [x] `vabsdiff4` — as `vadd2`.
- [x] `vmin4` — as `vadd2`.
- [x] `vmax4` — as `vadd2`.
- [x] `vset4` — as `vset2`.

### Miscellaneous (6/6)

- [x] `brkpt`
- [x] `nanosleep` — `.u32` register or immediate (`__nanosleep` takes immediates through a register).
- [x] `pmevent` — event `0..15` (`__prof_trigger`), `.mask` `0..0xffff` (inline `asm`).
- [x] `trap`
- [x] `setmaxnreg` — `.inc`/`.dec` `.sync.aligned.u32` `24..256` (multiple of 8) on sm_90a, sm_100f, sm_110f, sm_120f.
- [d] `trace.mark` — `{.cond}{.b32,.b64}` with optional negated predicate (sm_107f). Missing: event labels (they select a module-level `.metadata_section`, which CUDA C++ cannot emit: NVCC drops file-scope `asm` from device code and `ptxas` rejects the directive inside a function).
