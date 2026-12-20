"""Small independent correctness and ISA checks on actual gfx1010 hardware."""
import os
import sys
from pathlib import Path
from importlib.metadata import version
import torch
import triton
import triton.language as tl


@triton.jit
def vector(A, B, C, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(C + i, tl.load(A + i) + tl.load(B + i))


@triton.jit
def native_fp16(A, B, C, D, N: tl.constexpr):
    i = tl.arange(0, N)
    a, b, c = tl.load(A + i), tl.load(B + i), tl.load(C + i)
    tl.store(D + i, a * b + c)


@triton.jit
def bf16_mul(A, B, C, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(C + i, tl.load(A + i) * tl.load(B + i))


@triton.jit
def dot(A, B, C, D, N: tl.constexpr):
    r, k, c = tl.arange(0, N), tl.arange(0, N), tl.arange(0, N)
    a = tl.load(A + r[:, None] * N + k[None, :])
    b = tl.load(B + k[:, None] * N + c[None, :])
    acc = tl.load(C + r[:, None] * N + c[None, :])
    # Deliberately do NOT cast the operands: this is the failing path upstream.
    result = tl.dot(a, b, acc, out_dtype=tl.float32)
    tl.store(D + r[:, None] * N + c[None, :], result)


def save_and_check(kernel, name, directory, *, forbid_dot=False, packed=False):
    for kind in ("ttir", "ttgir", "llir", "amdgcn"):
        asm = kernel.asm[kind]
        (directory / f"{name}.{kind}").write_text(asm)
    if forbid_dot:
        assert "llvm.amdgcn.fdot2" not in kernel.asm["llir"], name
    if packed:
        assert "v_pk_fma_f16" in kernel.asm["amdgcn"], name
    print("ISA saved and checked:", name)


def main():
    mode, directory = sys.argv[1:]
    directory = Path(directory)
    overlay = Path(os.environ["PRISMML_TRITON_OVERLAY"]).resolve()
    assert Path(triton.__file__).resolve().is_relative_to(overlay)
    assert not Path(torch.__file__).resolve().is_relative_to(overlay)
    assert version("triton") == "3.8.0+git669b31ac.prismml.rdna1.v2a"
    assert torch.__version__ == "2.14.0+rocm10.1.0", torch.__version__
    assert os.environ["AMDGCN_USE_BUFFER_OPS"] == "0"
    target = triton.runtime.driver.active.get_current_target()
    assert target.backend == "hip" and target.arch == "gfx1010", target
    print("GPU:", torch.cuda.get_device_name(0))
    print("Target:", target)
    print("Triton:", version("triton"), triton.__file__)
    print("PyTorch:", torch.__version__)
    torch.manual_seed(42)
    if mode == "vector":
        a, b = torch.arange(256, dtype=torch.float32), torch.ones(256)
        d = torch.empty(256, device="cuda", dtype=torch.float32)
        kernel = vector[(1,)](a.cuda(), b.cuda(), d, N=256)
        torch.cuda.synchronize()
        torch.testing.assert_close(d.cpu(), a+b, rtol=0, atol=0)
        save_and_check(kernel, mode, directory)
    elif mode == "native-fp16":
        n = 1024
        i = torch.arange(n)
        a = ((i % 31).float()-15).half()/8
        b = ((i % 7).float()+1).half()/8
        c = torch.full((n,), .25, dtype=torch.float16)
        d = torch.empty_like(a, device="cuda")
        kernel = native_fp16[(1,)](a.cuda(), b.cuda(), c.cuda(), d, N=n)
        torch.cuda.synchronize()
        torch.testing.assert_close(d.cpu(), (a.float()*b.float()+c.float()).half(),
                                   rtol=0, atol=0)
        save_and_check(kernel, mode, directory, packed=True)
    elif mode == "bf16-mul":
        n = 1024
        a, b = (torch.randn(n).bfloat16() for _ in range(2))
        d = torch.empty_like(a, device="cuda")
        kernel = bf16_mul[(1,)](a.cuda(), b.cuda(), d, N=n)
        torch.cuda.synchronize()
        torch.testing.assert_close(d.cpu(), (a.float()*b.float()).bfloat16(),
                                   rtol=0, atol=0)
        save_and_check(kernel, mode, directory, forbid_dot=True)
    elif mode in ("fp16-dot", "bf16-dot"):
        dtype = torch.float16 if mode == "fp16-dot" else torch.bfloat16
        for n in (16, 32):
            a, b = (torch.randn(n,n).to(dtype) for _ in range(2))
            c = torch.randn(n,n)
            d = torch.empty_like(c, device="cuda")
            kernel = dot[(1,)](a.cuda(), b.cuda(), c.cuda(), d, N=n, num_warps=4)
            torch.cuda.synchronize()
            expected = a.float() @ b.float() + c
            assert torch.isfinite(d.cpu()).all().item()
            torch.testing.assert_close(d.cpu(), expected, rtol=.005, atol=.02)
            print("Max absolute error:", (d.cpu()-expected).abs().max().item())
            save_and_check(kernel, f"{mode}-{n}", directory, forbid_dot=True)
            actual_mixed = "v_fma_mix_f32" in kernel.asm["llir"]
            assert actual_mixed == (mode == "fp16-dot"), (mode, actual_mixed)
            if actual_mixed:
                assert "v_fma_mix_f32" in kernel.asm["amdgcn"]
                print("NATIVE MIXED FMA: VERIFIED")
            else:
                print("BF16 FP32 FALLBACK: VERIFIED")
    else:
        raise ValueError(mode)
    print(mode.upper() + ": PASS")


if __name__ == "__main__":
    main()
