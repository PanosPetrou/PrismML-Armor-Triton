# PrismML-Triton v0.2a — gfx1010 native mixed FP16/FP32 FMA

Experimental successor to the verified PrismML-Triton v0.1. Source is the
exact ROCm/triton commit 669b31acc1dd1b3fd93286afd5db67f65d9f7557.
The two-patch series applies the existing v0.1 patch then a minimal new
patch changing two compiler files and the existing two RDNA regression tests.

## Scope

- ONLY the blocked/FMA FP16 x FP16 -> FP32 dot lowering on gfx1010 changes.
  The matmul legalizer retains FP16 inputs, instead of promoting them to FP32.
- One native v_fma_mix_f32 performs each product and FP32 accumulation.
  Source modifiers select the low half of raw A and B register bit patterns
  and all 32 bits of the accumulator. This exact instruction/constraint form
  has already passed the explicit-inline-assembly experiments on Armor.
- No FP16 accumulation or packed dot is introduced. BF16 behavior remains
  v0.1 (FP32 fallback), FP32 input dot remains normal, and other arch paths
  retain their previous behavior. LLVM source pin is unchanged.
- The new lowering uses LLVM pure inline asm with explicit register
  constraints. It may add bit-extraction/register-packing instructions or
  alter scheduling; a performance gain is not guaranteed.
- The full numerical/model behavior of this new compiler patch has not yet
  been certified. No FLA, PyTorch, training or default environment changes.

## CPU-only build

Extract ZIP into a fresh directory, verify SHA256SUMS, then run:

    bash build_experimental.sh /usr/local/src/triton-rdna1-upstream-669b31ac /tmp/PrismML-Triton-upstream-669b31ac.tar.gz

The exact old source archive is checked against its known SHA256.
The builder creates a new triton-rdna1-v02a.* directory, creates an isolated
venv using the existing v0.1 build dependency versions, and copies/reflinks
the already downloaded pinned dependencies. This may require substantial
additional disk space if reflinks are unavailable. The baseline v0.1
source/build/wheel/overlay and the main training venv are not modified.
The build may use pip/network access if pinned packages are not cached.
MAX_JOBS defaults to 12; adjust if desired. Neither desktop nor inference
is stopped during the build.

Four targeted native lit tests must pass (the wheel build and make
triton-opt precede lit; includes the same lit internal shell configuration
fix already verified on Armor). Then install only into the isolated new
packages directory, verify version and write BUILD_READY/BUILD_VERSION.
Do not use the wheel if these markers are absent.

## Hardware verification (separate action)

After successful build, run the exact verify_experimental.sh command
printed by the build. It checks active training/test processes and stops
prismml-armor and prismml-armor-image-worker, without touching KDE. It
leaves inference services stopped afterward, including after failure.
The verified gfx1010 environment uses AMDGCN_USE_BUFFER_OPS=0. All caches
are separate from production and from the baseline caches.

Five basic smoke modes: vector add, native packed FP16 elementwise FMA,
BF16 multiply, FP16 dot and BF16 dot. Check the expected new mixed FMA in
the FP16 dot's LLVM IR and ISA, and its absence in the BF16 dot's LLVM IR.

Then an ABBA comparison uses identical real tl.dot kernels (no explicit
assembly in Python), deterministic inputs and FP32 storage/accumulation.
Two FP16 tile shapes, BF16 and FP32 control paths. Stress tests on finite
inputs include cancellation, maximum finite FP16, FP16 subnormal operands,
and BF16 values that cannot be represented in FP16. CPU reference uses
FP64 math on the exact input values. The relative L2 and scaled maximum
absolute error must be <=1e-5. Unchanged BF16 and FP32 control results must
be EXACT against the baseline. Both compilers must reproduce their results
across their two independent processes. A mismatch stops the test.
Initial JIT compile is excluded from warmed timings. Timing ranges and
medians, register/spill data and generated assembly are saved. The ABBA
sequence reduces simple order bias, but GPU event times may still include
launch gaps and clocks/thermal changes. Speedup is not an acceptance gate;
the benchmark prints numerical/ISA PASS independently of speed.

All GPU testing is experimental: an attempted kernel can fail or even
hang the GPU, as with any compiler experiment on this older hardware.
If the basic or A/B checks fail, do not enable v0.2a for training.
Use the known-good v0.1 environment, which remains installed.

## After hardware verification

Only if the result is satisfactory, design a separate FP16 FLA experiment
and compare forward/backward accuracy and performance against v0.1 and
the reference kernels. The present Qwen training uses BF16 and is not
expected to benefit directly from this FP16-only lowering.
