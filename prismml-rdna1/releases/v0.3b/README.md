# PrismML-Triton v0.3b — experimental gfx1010 packed FP16 / FP32 groups of 32

This is an isolated successor to v0.2a, pinned to upstream ROCm/triton
commit 669b31acc1dd1b3fd93286afd5db67f65d9f7557.
The archive contains both earlier patches plus one experimental patch.

## What changes

Only the blocked/FMA gfx1010 FP16 × FP16 -> FP32 dot lowering is changed.
For one output dot, a packed 32-bit register holds two independent FP16
partials (even and odd K indices). Each v_pk_fma_f16 consumes two products.
After at most 32 K terms (16 packed FMAs), both halves are extended to FP32,
added in FP32, and then added to the original FP32 accumulator. The packed
partial is reset at every group boundary. If the dot K tile is smaller than
32, it is reset at the tile boundary; it is not carried across tl.dot calls.
No truncation of the incoming C or final FP32 result. Odd final lane is
zero-padded. Other architectures and BF16/FP32 dot paths are unchanged.

This is deliberately **not equivalent to an ordinary FP32-accumulated
tl.dot**, and cannot be treated as a general compiler fix. FP16 partials
may overflow, lose precision under cancellation, or behave differently at
subnormals. In particular 65504 × 65504 is beyond FP16 range even though it
is a valid FP32 product. The package does not attempt to dynamically detect
or repair overflow. Do not select this overlay for production training.

## CPU-only build

Extract into a new staging directory, verify SHA256SUMS, and run

    bash build_experimental.sh /usr/local/src/triton-rdna1-upstream-669b31ac /tmp/PrismML-Triton-upstream-669b31ac.tar.gz

Uses the exact upstream archive SHA and the already established v0.1
build dependency lock/cache. The baseline v0.1 and v0.2a overlays and
training venv are never modified. The build may need network access
for pinned dependencies, and substantial disk space if reflink is not
supported. MAX_JOBS defaults to 12. Does not stop services or KDE.
The four targeted native lit tests must pass before an overlay is installed.
The additional K=64 lit case checks a group boundary, in addition to the
short K=16 case and unchanged BF16/FP32 and other-architecture paths.
The builder creates BUILD_READY, BUILD_VERSION and wheel.sha256 only after
the required checks.

## Hardware verification (separate action)

Run the command printed by the successful build, for example:

    bash /usr/local/PrismML-Training-overlays/triton-rdna1-v03b.<suffix>/verify_experimental.sh

Requires the existing v0.2a overlay at
/usr/local/PrismML-Training-overlays/triton-rdna1-v02a.OlVb9J.
The hardware phase stops only PrismML inference services and checks that
training/known benchmarks are not running; it does not stop KDE.
Services remain stopped until the operator explicitly restarts them.
AMDGCN_USE_BUFFER_OPS=0 and num_stages=1 are used for every tested kernel,
following the earlier gfx1010 silent-error diagnostics. Fresh isolated
JIT caches are created per compiler version.

Real tl.dot A/B: v0.2a / v0.3b / v0.3b / v0.2a (ABBA), fixed input
seed, identical layouts, batch=256, K=128, BK=16/32/64, including a wider
output tile. 64 consecutive identical launches per case, independent
process reproducibility, warmed GPU event samples and ISA/register/spill
reporting. BF16 and FP32 control paths must be bit-exact between versions.
FP16 v0.2a baseline must agree with the independent FP64 CPU reference
within 1e-5. Normal and bounded-range v0.3b cases must be finite, relative
L2 and scaled maximum error <=1% vs FP64 and <=0.02% vs independent
two-lane CPU reference; exact dyadic and group-reset inputs must agree
bit-for-bit with the packed reference. These are exploratory thresholds,
not model-convergence guarantees.
Cancellation, subnormal and deliberate overflow cases are reported even
if the candidate has large numerical errors or nonfinite results. They
are not ignored silently or certified as correct; their raw output must
still repeat deterministically. This permits measuring the bounded-input
speedup while exposing the known limitations. No performance threshold
is imposed and no FLA or Qwen training is automatically started.

The separate CPU reference self-test (numpy) explicitly checks rounding,
groups, reset, cancellation and overflow. Native compiler and hardware
validation require Armor; they have not been performed in the packaging
environment. See TEST-RESULTS.txt.

## Next gate, if the measured speedup justifies it

Test actual Qwen-scale FLA FP16 forward/backward against reference,
including input dynamic range, finite results, per-tensor gradient error
and repeatability. Preserve FP32 CPU AdamW, frozen base and current
production BF16. A passed bounded-input dot benchmark is not sufficient
to enable the new compiler in training.
