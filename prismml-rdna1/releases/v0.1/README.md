# PrismML-Triton v0.1 — RDNA1 experimental compiler patch

Target system: Armor, AMD Radeon Pro W5700 (gfx1010), PyTorch
2.14.0+rocm10.1.0, Python 3.13. Source: ROCm/triton
669b31acc1dd1b3fd93286afd5db67f65d9f7557 (Triton 3.8.0).
The source archive submitted by the operator has SHA-256
60f8c48fbb00f93e1dad0777f362afd761a1af8a5b681a522129f788c61f8895.
The upstream LLVM pin is 5f07f818b51b786b0a87b4e514882600ecba112f.
The patch does not change it.

## Scope

* gfx1010 FP16 x FP16 -> FP32 dot: the matmul legalization pass promotes
  operands to FP32 instead of selecting the unsupported packed dot intrinsic.
* The direct FMA dot lowerer also promotes FP16 operands on gfx1010 and
  BF16 operands on RDNA1/RDNA2 when accumulating in FP32.
* BF16 elementwise multiply: do not emit BF16-result V_DOT2 on GFX10;
  reuse the existing FP32 multiply/round-to-BF16 path instead.
* Native packed FP16 elementwise arithmetic is not disabled.
* Existing normal paths on newer architectures are otherwise retained by
  the patch. No simulated GPU architecture or global PyTorch dtype change.
* Integer dot and other instructions are out of scope. The known silent
  buffer-ops problem is handled by explicitly setting AMDGCN_USE_BUFFER_OPS=0
  during hardware verification, NOT by changing global compiler defaults.

This is a correctness-first patch, not a performance claim. Full model
training and flash-linear-attention (FLA) are not yet validated. The patch
is based on static source inspection and known working explicit FP32
promotion experiments. No native compiler/GPU execution was possible in
the authoring workspace. See TEST-RESULTS.txt.

## Build on Armor (CPU only)

Unpack this ZIP, run sha256sum -c SHA256SUMS, then:

    bash build_experimental.sh /usr/local/src/triton-rdna1-upstream-669b31ac /tmp/PrismML-Triton-upstream-669b31ac.tar.gz

The archive argument may be omitted to recreate the archive from the
exact upstream commit; SHA256 must still match. No source modification
is made to the original Git checkout. The build downloads the pinned
upstream LLVM and other build dependencies as needed; internet access,
compiler and Python development headers, disk space and RAM are required.
MAX_JOBS defaults to 12; set MAX_JOBS=6 or another value before calling
the script if desired. Build logs are written beneath the unique
/usr/local/PrismML-Training-overlays/triton-rdna1-v01.* directory.
The wheel, private build venv, LLVM cache and packages overlay are there.
This experimental wheel excludes the optional Proton profiler and native
C++ unit-test build; targeted compiler lit tests are included and run
before installation into the new packages overlay. The original training
venv is not modified. No service is stopped at this stage.

A successful build and compiler tests print BUILD AND COMPILER TESTS:
PASS and the absolute path for the next step. A failure is fatal; do not
try the wheel until the tests are resolved. BUILD_READY is written only
after successful build, lit tests, overlay installation and identity check.

## Hardware verification (separate step)

After the build succeeds, run the exact verify_experimental.sh command
printed by the script. It checks for active training and stops
prismml-armor and prismml-armor-image-worker, but does not touch KDE.
It sources the existing TF 5.27 training environment and adds only the
new Triton overlay; the base Triton stays installed. It exercises:
vector add, native packed FP16 elementwise FMA, BF16 multiply, and direct
FP16/BF16 inputs to tl.dot with FP32 accumulation (no explicit promotion
in Python). Every mode uses a new process and a timeout, with fresh
per-run caches and buffer ops disabled. CPU references are checked,
and generated IR and ISA are saved for inspection. This is a small
hardware smoke test, not a guarantee of full model correctness.
Inference services remain stopped after the test; restart as appropriate.
If a GPU hang is possible, run over SSH or in a terminal multiplexer;
this cannot prevent a kernel-level GPU hang or desktop freeze.

## Next milestone

If these pass, repeat the isolated FLA 0.6.1 forward/backward numerical
comparison at T=64,128, then representative Qwen lengths and head sizes.
Compare end-to-end losses, gradients, reproducibility, memory and
throughput against the currently working reference-PyTorch runtime.
Do not enable the new compiler in the production training environment
or globally install the wheel until those checks pass. No changes are
needed to roll back: leave the current training environment unchanged.
