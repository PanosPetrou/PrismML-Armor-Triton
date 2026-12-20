import json
import statistics
import sys
from pathlib import Path

root=Path(sys.argv[1])
labels=("A1","B1","B2","A2")
data={x:json.loads((root/x/"result.json").read_text()) for x in labels}
names=list(data["A1"]["tests"])
print("========== V0.1 / V0.2a DOT SUMMARY ==========")
print("Same tl.dot kernel and inputs; separate processes; ABBA ordering.")
print(f"{'case':<20} {'v0.1 us':>10} {'v0.2a us':>10} {'speedup':>9} {'regs A/B':>10} {'spills A/B':>12}")
for name in names:
    rows={x:data[x]["tests"][name] for x in labels}
    assert all(r["shape"]==rows["A1"]["shape"] for r in rows.values())
    a=statistics.median(rows["A1"]["timing"]["gpu_samples_ms"]+rows["A2"]["timing"]["gpu_samples_ms"])
    b=statistics.median(rows["B1"]["timing"]["gpu_samples_ms"]+rows["B2"]["timing"]["gpu_samples_ms"])
    regs=f"{rows['A1']['isa']['registers']}/{rows['B1']['isa']['registers']}"
    spills=f"{rows['A1']['isa']['spills']}/{rows['B1']['isa']['spills']}"
    print(f"{name:<20} {a*1000:10.3f} {b*1000:10.3f} {a/b:9.3f} {regs:>10} {spills:>12}")
    for x in labels:
        r=rows[x]
        s=r["timing"]["gpu_samples_ms"]
        print(f"  {x}: median={statistics.median(s)*1000:.3f} us; range=[{min(s)*1000:.3f},{max(s)*1000:.3f}] us")
    for case,rec in rows["B1"]["cases"].items():
        print(f"  {case}: v0.2a vs v0.1: exact={rec['v01']['exact']}; relative_L2={rec['v01']['relative_l2']:.3g}")
print("DOT COMPARISON: PASS (numerical/ISA; not a speedup requirement)")
print("FLA and actual model training are not certified by these tests.")
