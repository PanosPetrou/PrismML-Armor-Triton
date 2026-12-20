#!/usr/bin/env bash
# Build the isolated experimental wheel. CPU-only build; no service changes.
set -euo pipefail
umask 022
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT=669b31acc1dd1b3fd93286afd5db67f65d9f7557
SOURCE_SHA=60f8c48fbb00f93e1dad0777f362afd761a1af8a5b681a522129f788c61f8895
SRC="${1:-/usr/local/src/triton-rdna1-upstream-669b31ac}"
TRAIN=/usr/local/src/PrismML-Training/venv/bin/python
PARENT=/usr/local/PrismML-Training-overlays
JOBS="${MAX_JOBS:-12}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]]
test -x "$TRAIN"
test "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT"
test -z "$(git -C "$SRC" status --porcelain --untracked-files=no)"
(cd "$PKG"; sha256sum -c SHA256SUMS)
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV
unset TRITON_OFFLINE_BUILD LLVM_SYSPATH JSON_SYSPATH TRITON_PLUGIN_DIRS
unset TRITON_LLVM_SYSTEM_SUFFIX TRITON_WHEEL_NAME TRITON_BUILD_WITH_CLANG_LLD
unset TRITON_BUILD_WITH_ASAN TRITON_BUILD_TYPE DEBUG REL_WITH_DEB_INFO
export PYTHONNOUSERSITE=1
mkdir -p "$PARENT"
WORK="$(mktemp -d "$PARENT/triton-rdna1-v01.XXXXXX")"
chmod 755 "$WORK"
echo "EXPERIMENTAL BUILD ROOT: $WORK"
exec > >(tee -a "$WORK/build.log") 2>&1
trap 'rc=$?; echo "Build ended with exit=$rc; logs: $WORK/build.log"' EXIT

# Use the exact source archive exported by the user. Recreate it if omitted.
if [ "$#" -ge 2 ]; then
    cp -- "$2" "$WORK/upstream.tar.gz"
else
    git -C "$SRC" archive --format=tar.gz --prefix=triton/ \
        --output="$WORK/upstream.tar.gz" "$COMMIT"
fi
# gzip/archive output is reproducible with the originally used Git command.
echo "$SOURCE_SHA  $WORK/upstream.tar.gz" | sha256sum -c -
tar -xzf "$WORK/upstream.tar.gz" -C "$WORK"
TREE="$WORK/triton"
git -C "$TREE" apply --check "$PKG/0001-rdna1-dot-lowering.patch"
git -C "$TREE" apply "$PKG/0001-rdna1-dot-lowering.patch"
cp "$PKG/0001-rdna1-dot-lowering.patch" "$WORK/"
echo "SOURCE AND PATCH: PASS"

"$TRAIN" -m venv "$WORK/build-venv"
BUILD_PY="$WORK/build-venv/bin/python"
export PATH="$WORK/build-venv/bin:$PATH"
"$BUILD_PY" -m pip install -r "$TREE/python/requirements.txt"
export TRITON_HOME="$WORK/cache-home"
export TRITON_BUILD_DIR="$WORK/cmake-build"
export TRITON_WHEEL_VERSION_SUFFIX="+git669b31ac.prismml.rdna1.v1"
export TRITON_BUILD_PROTON=OFF
export TRITON_BUILD_WITH_CCACHE=OFF
export TRITON_PARALLEL_LINK_JOBS=1
export TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF"
export MAX_JOBS="$JOBS"
mkdir -p "$TRITON_HOME" "$WORK/wheels"
echo "========== BUILD WHEEL (jobs=$MAX_JOBS) =========="
cd "$TREE"
"$BUILD_PY" -m pip wheel --no-build-isolation --no-deps -v \
    --wheel-dir "$WORK/wheels" .
# Native compiler regression tests (wheel build already ran Ninja).
make PYTHON="$BUILD_PY" triton-opt
echo "========== COMPILER REGRESSION TESTS =========="
"$WORK/build-venv/bin/lit" -v \
    --filter='(accelerate-amd-matmul-gfx1010|tritongpu_to_llvm_gfx10_dot|accelerate-amd-matmul-fma|tritongpu_to_llvm_rdna)\.mlir$' \
    "$TRITON_BUILD_DIR/test"
shopt -s nullglob
wheels=("$WORK"/wheels/triton-*.whl)
test "${#wheels[@]}" -eq 1
sha256sum "${wheels[0]}" > "$WORK/wheel.sha256"
mkdir "$WORK/packages"
"$TRAIN" -m pip install --no-deps --only-binary=:all: \
    --target "$WORK/packages" "${wheels[0]}"
# No torch/GPU imports here; validate overlay metadata without running kernels.
PYTHONPATH="$WORK/packages" "$TRAIN" - "$WORK/packages" <<'PY'
import sys
from pathlib import Path
from importlib.metadata import distribution
d = distribution("triton")
assert d.version == "3.8.0+git669b31ac.prismml.rdna1.v1", d.version
assert Path(d.locate_file("triton")).resolve().is_relative_to(Path(sys.argv[1]).resolve())
print("OVERLAY DISTRIBUTION:", d.version)
PY
cp "$PKG/verify_rdna1.py" "$PKG/verify_experimental.sh" "$WORK/"
printf '%s\n' "$COMMIT" > "$WORK/BUILD_READY"
echo "BUILD AND COMPILER TESTS: PASS"
echo "EXPERIMENTAL BUILD ROOT: $WORK"
echo "Next, run: bash '$WORK/verify_experimental.sh'"
