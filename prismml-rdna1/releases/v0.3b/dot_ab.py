"""Compare genuine tl.dot v0.2a versus v0.3b; no Python inline asm."""
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl
from packed_reference import packed32_reference, self_test


@triton.jit
def matmul(A, B, C, D, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           BK: tl.constexpr):
    batch = tl.program_id(0)
    r = tl.arange(0, M)
    c = tl.arange(0, N)
    k = tl.arange(0, BK)
    oi = batch*M*N+r[:, None]*N+c[None, :]
    acc = tl.load(C+oi)
    for base in range(0, K, BK):
        a = tl.load(A+batch*M*K+r[:, None]*K+(base+k[None, :]))
        b = tl.load(B+batch*K*N+(base+k[:, None])*N+c[None, :])
        acc = tl.dot(a,b,acc,input_precision="ieee",out_dtype=tl.float32)
    tl.store(D+oi,acc)


BATCH = 256
CONFIGS = [
    ("fp16-bk16", "fp16", 32,32,128,16, ("normal","dyadic")),
    ("fp16-bk32", "fp16", 32,32,128,32, ("normal","dyadic","small","cancellation")),
    ("fp16-bk64", "fp16", 32,32,128,64, ("normal","dyadic","reset","subnormal","overflow")),
    ("fp16-wide", "fp16", 32,64,128,32, ("normal",)),
    ("bf16-control", "bf16", 32,32,128,16, ("normal","bf16-wide")),
    ("fp32-control", "fp32", 32,32,128,16, ("normal","zero-accumulator")),
]
DTYPES = {"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32}
STRESS = {"cancellation","subnormal","overflow"}


def inputs(dtype,m,n,k,case):
    gen = torch.Generator(device="cpu").manual_seed(42)
    a = torch.randn(BATCH,m,k,generator=gen)
    b = torch.randn(BATCH,k,n,generator=gen)
    c = torch.randn(BATCH,m,n,generator=gen)
    if case == "dyadic":
        a = (a*4).round().clamp(-8,8)/8
        b = (b*4).round().clamp(-8,8)/8
        c = (c*4).round()/8
    elif case == "small":
        a *= .125
        b *= .125
        c *= .015625
    elif case == "cancellation":
        a.fill_(1)
        b *= .02
        b[:,:k//2,:] += 16
        b[:,k//2:,:] -= 16
        c.fill_(.25)
    elif case == "reset":
        a.fill_(64)
        b.fill_(32)
        c.fill_(.25)
    elif case == "overflow":
        a.fill_(65504)
        b.fill_(65504)
        c.fill_(32)
    elif case == "subnormal":
        a.fill_(2**-20)
        b.fill_(1)
        c.fill_(2**-24)
    elif case == "bf16-wide":
        a.fill_(2**30)
        b.fill_(2**-20)
        c.fill_(.25)
    elif case == "zero-accumulator":
        c.zero_()
    return a.to(dtype).contiguous(),b.to(dtype).contiguous(),c.contiguous()


def metrics(a,b):
    a,b=a.double(),b.double()
    assert a.shape==b.shape
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return {"finite":False,"nonfinite_actual":int((~torch.isfinite(a)).sum()),
                "nonfinite_reference":int((~torch.isfinite(b)).sum())}
    diff=a-b
    return {"finite":True,
            "relative_l2":float(diff.norm()/b.norm().clamp_min(1e-30)),
            "scaled_max":float(diff.abs().max()/b.abs().max().clamp_min(1e-30)),
            "max_abs":float(diff.abs().max()),"exact":bool(torch.equal(a,b))}


def require_close(rec,limit,key):
    assert rec["finite"] and rec["relative_l2"] <= limit and rec["scaled_max"] <= limit, (key,rec,limit)


def raw_equal(a,b):
    return torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))


def isa(kernel,name,kind,variant,directory):
    raw=kernel.asm["amdgcn"]
    llir=kernel.asm["llir"]
    for k in ("ttir","ttgir","llir","amdgcn"):
        (directory/f"{name}.{k}").write_text(kernel.asm[k])
    assert "llvm.amdgcn.fdot2" not in llir
    packed=kind=="fp16" and variant=="B"
    mixed=kind=="fp16" and variant=="A"
    assert ("v_pk_fma_f16" in llir)==packed,(name,variant,"packed")
    assert ("v_fma_mix_f32" in llir)==mixed,(name,variant,"mixed")
    if packed:
        assert "v_pk_fma_f16" in raw
    if mixed:
        assert "v_fma_mix_f32" in raw
    ops=Counter(re.findall(r"^\s*(v_[a-z0-9_]+)\b",raw,re.M))
    relevant={k:v for k,v in sorted(ops.items()) if re.match(r"v_(?:pk_fma|fma|fmac|cvt|dot)",k)}
    return {"arithmetic":relevant,"registers":None if kernel.n_regs is None else int(kernel.n_regs),
            "spills":None if kernel.n_spills is None else int(kernel.n_spills),
            "packed":packed,"mixed":mixed}


def timing(run):
    def measure():
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record()
        t=time.perf_counter()
        for _ in range(32):
            run()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)/32,(time.perf_counter()-t)*1000/32
    for _ in range(4):
        measure()
    samples=[measure() for _ in range(12)]
    return {"gpu_samples_ms":[p[0] for p in samples],"wall_samples_ms":[p[1] for p in samples],
            "gpu_ms":statistics.median(p[0] for p in samples)}


def main():
    label,dest,baseline,previous=sys.argv[1:]
    variant=label[0]
    assert label in ("A1","A2","B1","B2")
    directory=Path(dest)
    overlay=Path(os.environ["PRISMML_TRITON_OVERLAY"]).resolve()
    assert Path(triton.__file__).resolve().is_relative_to(overlay)
    wanted="3.8.0+git669b31ac.prismml.rdna1."+("v2a" if variant=="A" else "v3b")
    assert version("triton")==wanted
    assert torch.__version__=="2.14.0+rocm10.1.0"
    assert os.environ["AMDGCN_USE_BUFFER_OPS"]=="0"
    target=triton.runtime.driver.active.get_current_target()
    assert target.backend=="hip" and target.arch=="gfx1010" and target.warp_size==32,target
    torch.set_num_threads(4)
    self_test()
    print("GPU:",torch.cuda.get_device_name(0),"Target:",target)
    print("COMPILER:",wanted,triton.__file__)
    ref_outputs=None if baseline=="-" else torch.load(baseline,map_location="cpu",weights_only=True)
    prior=None if previous=="-" else torch.load(previous,map_location="cpu",weights_only=True)
    outputs={}
    report={"label":label,"version":wanted,"tests":{}}
    for name,kind,m,n,k,bk,cases in CONFIGS:
        info={"kind":kind,"shape":[BATCH,m,n,k,bk],"cases":{}}
        for case in cases:
            a,b,c=inputs(DTYPES[kind],m,n,k,case)
            ref=a.double()@b.double()+c.double()
            packed_ref=None
            if kind=="fp16" and variant=="B":
                packed_ref=torch.from_numpy(packed32_reference(
                    a.numpy(),b.numpy(),c.numpy(),bk))
            ag,bg,cg=a.cuda(),b.cuda(),c.cuda()
            d=torch.full(c.shape,float("nan"),dtype=torch.float32,device="cuda")
            def run():
                return matmul[(BATCH,)](ag,bg,cg,d,m,n,k,bk,num_warps=4,num_stages=1)
            kernel=run()
            torch.cuda.synchronize()
            assert kernel.metadata.num_stages==1
            out=d.cpu()
            key=f"{name}-{case}"
            outputs[key]=out
            for i in range(63):
                run()
                torch.cuda.synchronize()
                assert raw_equal(out,d.cpu()),(key,"nondeterministic",i+2)
            check={"reference":metrics(out,ref),"repeat_count":64,"stress_only":case in STRESS}
            if kind!="fp16" or variant=="A":
                require_close(check["reference"],1e-5,key)
            else:
                check["packed_cpu"]=metrics(out,packed_ref)
                if case not in STRESS:
                    require_close(check["reference"],.01,key)
                    require_close(check["packed_cpu"],.0002,key)
                    if case in ("dyadic","reset"):
                        assert raw_equal(out,packed_ref),(key,"expected exact")
            if ref_outputs is not None:
                check["v02a"]=metrics(out,ref_outputs[key])
                if kind!="fp16" or variant=="A":
                    assert raw_equal(out,ref_outputs[key]),(key,"unchanged control regression")
            if prior is not None:
                assert raw_equal(out,prior[key]),(key,"cross-process reproducibility")
                check["repeat_exact"]=True
            print("NUMERICS",key,json.dumps(check,sort_keys=True))
            info["cases"][case]=check
            if case=="normal":
                info["isa"]=isa(kernel,name,kind,variant,directory)
                info["timing"]=timing(run)
                print("ISA",name,json.dumps(info["isa"],sort_keys=True))
                print("WARM TIMING",name,json.dumps(info["timing"],sort_keys=True))
                assert raw_equal(d.cpu(),out),(key,"timing output mismatch")
        report["tests"][name]=info
    torch.save(outputs,directory/"outputs.pt")
    (directory/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    print("BOUNDED DOT CORRECTNESS AND REPEATABILITY: PASS",label)
    print("Stress cases are diagnostic only. This is NOT a general accuracy certificate.")


if __name__ == "__main__":
    main()
