import os
from pathlib import Path

os.environ["TRITON_DISABLE_LINE_INFO"] = "1"

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def triton_masked(a, b, out, n):
    i = tl.program_id(0).to(tl.uint32) * 64 + tl.arange(0, 64).to(tl.uint32)
    valid = i < n
    x = tl.load(a + i, mask=valid, other=0)
    y = tl.load(b + i, mask=valid, other=0)
    mixed = (x ^ (y >> 7)) * 33 + i
    result = tl.where(x < y, mixed + y, mixed ^ (x << 3))
    tl.store(out + i, result, mask=valid)


if __name__ == "__main__":
    source = ASTSource(triton_masked, signature={"a": "*u32", "b": "*u32", "out": "*u32", "n": "u32"})
    kernel = triton.compile(source, target=GPUTarget("cuda", 80, 32), options={"num_warps": 2})
    Path(__file__).with_suffix(".ptx").write_bytes(kernel.asm["ptx"].encode("utf-8"))
