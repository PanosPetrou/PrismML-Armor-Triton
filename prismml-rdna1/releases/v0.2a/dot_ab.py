"""Actual tl.dot A/B (no Python inline asm), FP32 accumulation."""
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def matmul(A, B, C, D, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           BK: tl.constexpr):
    batch = tl.program_id(0)
    r = tl.arange(0, M)
    c = tl.arange(0, N)
    k = tl.arange(0, BK)
    out_index = batch*M*N+r[:, None]*N+c[None, :]
    acc = tl.load(C+out_index)
    for base in range(0, K, BK):
        a = tl.load(A+batch*M*K+r[:, None]*K+(base+k[None, :]))
        b = tl.load(B+batch*K*N+(base+k[:, None])*N+c[None, :])
        acc = tl.dot(a,b,acc,input_precision="ieee",out_dtype=tl.float32)
    tl.store(D+out_index,acc)


BATCH = 256
# Identical shapes/dtypes in all four independent processes.
CONFIGS = [
    ("fp16-base", "fp16", 32, 32, 128, 16, ("normal","cancellation","wide","subnormal")),
    ("fp16-wide-tile", "fp16", 32, 64, 128, 32, ("normal",)),
    ("bf16-control", "bf16", 32, 32, 128, 16, ("normal","bf16-wide")),
    ("fp32-control", "fp32", 32, 32, 128, 16, ("normal",)),
]
DTYPES = {"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32}

def inputs(dtype, m,n,k,case):
    gen = torch.Generator(device="cpu").manual_seed(42)
    a = torch.randn(BATCH,m,k,generator=gen)
    b = torch.randn(BATCH,k,n,generator=gen)
    c = torch.randn(BATCH,m,n,generator=gen)
    if case == "cancellation":
        a.fill_(1)
        b *= .02
        b[:,:k//2,:] += 16
        b[:,k//2:,:] -= 16
        c.fill_(.25)
    elif case == "wide":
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
    return a.to(dtype).contiguous(),b.to(dtype).contiguous(),c.contiguous()

def metrics(a,b,*,limit=1e-5):
    a,b=a.double(),b.double()
    assert a.shape==b.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    diff=a-b
    rel=float(diff.norm()/b.norm().clamp_min(1e-30))
    maxabs=float(diff.abs().max())
    scaled_max=maxabs/max(float(b.abs().max()),1e-30)
    assert rel<=limit and scaled_max<=limit, (rel,scaled_max,limit)
    return {"relative_l2":rel,"max_abs":maxabs,"scaled_max_abs":scaled_max,"exact":bool(torch.equal(a,b))}

def isa(kernel,name,kind,variant,directory):
    raw=kernel.asm["amdgcn"]
    llir=kernel.asm["llir"]
    for k in ("ttir","ttgir","llir","amdgcn"):
        (directory/f"{name}.{k}").write_text(kernel.asm[k])
    assert "llvm.amdgcn.fdot2" not in llir
    expected=(kind=="fp16" and variant=="B")
    assert ("v_fma_mix_f32" in llir)==expected,(name,variant)
    if expected:
        assert "v_fma_mix_f32" in raw
    ops=Counter(re.findall(r"^\s*(v_[a-z0-9_]+)\b",raw,re.M))
    relevant={k:v for k,v in sorted(ops.items()) if re.match(r"v_(?:pk_fma|fma|fmac|cvt|dot)",k)}
    regs=getattr(kernel,"n_regs",None)
    spills=getattr(kernel,"n_spills",None)
    info={"arithmetic":relevant,"mixed_inline":expected,
          "registers":None if regs is None else int(regs),
          "spills":None if spills is None else int(spills)}
    print("ISA",name,json.dumps(info,sort_keys=True))
    return info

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
    # Throw away four batches; do not time compilation.
    for _ in range(4):
        measure()
    samples=[measure() for _ in range(12)]
    gpu=[p[0] for p in samples]
    wall=[p[1] for p in samples]
    assert min(gpu)>0 and min(wall)>0
    return {"gpu_ms":statistics.median(gpu),"wall_ms":statistics.median(wall),
            "gpu_samples_ms":gpu,"wall_samples_ms":wall}

def main():
    label,dest,baseline,previous=sys.argv[1:]
    variant=label[0]
    assert label in ("A1","A2","B1","B2")
    directory=Path(dest)
    overlay=Path(os.environ["PRISMML_TRITON_OVERLAY"]).resolve()
    assert Path(triton.__file__).resolve().is_relative_to(overlay)
    wanted="3.8.0+git669b31ac.prismml.rdna1."+("v1" if variant=="A" else "v2a")
    assert version("triton")==wanted
    assert torch.__version__=="2.14.0+rocm10.1.0"
    assert os.environ["AMDGCN_USE_BUFFER_OPS"]=="0"
    target=triton.runtime.driver.active.get_current_target()
    assert target.backend=="hip" and target.arch=="gfx1010" and target.warp_size==32,target
    torch.set_num_threads(4)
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
            ag,bg,cg=a.cuda(),b.cuda(),c.cuda()
            d=torch.full(c.shape,float("nan"),dtype=torch.float32,device="cuda")
            def run():
                return matmul[(BATCH,)](ag,bg,cg,d,m,n,k,bk,num_warps=4)
            kernel=run()
            torch.cuda.synchronize()
            out=d.cpu()
            key=f"{name}-{case}"
            outputs[key]=out
            check={"reference":metrics(out,ref)}
            if ref_outputs is not None:
                check["v01"]=metrics(out,ref_outputs[key])
                if kind!="fp16" or variant=="A":
                    assert check["v01"]["exact"],(key,"unchanged control regression")
            if prior is not None:
                assert torch.equal(out,prior[key]),(key,"cross-process reproducibility")
                check["repeat_exact"]=True
            print("NUMERICS",key,json.dumps(check,sort_keys=True))
            info["cases"][case]=check
            if case=="normal":
                info["isa"]=isa(kernel,name,kind,variant,directory)
                info["timing"]=timing(run)
                print("WARM TIMING",name,json.dumps(info["timing"],sort_keys=True))
                torch.testing.assert_close(d.cpu(),out,rtol=0,atol=0)
        report["tests"][name]=info
    torch.save(outputs,directory/"outputs.pt")
    (directory/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    print("DOT A/B PASS:",label)


if __name__=="__main__":
    main()
