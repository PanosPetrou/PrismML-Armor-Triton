#!/usr/bin/env bash
# CPU-only isolated build. No inference service changes.
set -euo pipefail
umask 022
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT=669b31acc1dd1b3fd93286afd5db67f65d9f7557
SOURCE_SHA=60f8c48fbb00f93e1dad0777f362afd761a1af8a5b681a522129f788c61f8895
SRC="${1:-/usr/local/src/triton-rdna1-upstream-669b31ac}"
ARCHIVE="${2:-/tmp/PrismML-Triton-upstream-669b31ac.tar.gz}"
V1="/usr/local/PrismML-Training-overlays/triton-rdna1-v01.vkWCB6"
TRAIN="/usr/local/src/PrismML-Training/venv/bin/python"
PARENT="/usr/local/PrismML-Training-overlays"
JOBS="${MAX_JOBS:-12}"
VERSION="3.8.0+git669b31ac.prismml.rdna1.v3b"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]]
test -x "$TRAIN"
test "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT"
test -z "$(git -C "$SRC" status --porcelain --untracked-files=no)"
test "$(cat "$V1/BUILD_READY")" = "$COMMIT"
sha256sum -c "$V1/wheel.sha256"
test -x "$V1/build-venv/bin/python"
test -d "$V1/cache-home/.triton"
(cd "$PKG"; sha256sum -c SHA256SUMS)
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV
unset TRITON_OFFLINE_BUILD LLVM_SYSPATH JSON_SYSPATH TRITON_PLUGIN_DIRS
unset TRITON_LLVM_SYSTEM_SUFFIX TRITON_WHEEL_NAME TRITON_BUILD_WITH_CLANG_LLD
unset TRITON_BUILD_WITH_ASAN TRITON_BUILD_TYPE DEBUG REL_WITH_DEB_INFO
export PYTHONNOUSERSITE=1
WORK="$(mktemp -d "$PARENT/triton-rdna1-v03b.XXXXXX")"
chmod 755 "$WORK"
echo "EXPERIMENTAL BUILD ROOT: $WORK"
exec > >(tee -a "$WORK/build.log") 2>&1
trap 'rc=$?; echo "Build ended with exit=$rc; logs: $WORK/build.log"' EXIT

if [ -f "$ARCHIVE" ]; then
    cp -- "$ARCHIVE" "$WORK/upstream.tar.gz"
elif [ "$#" -ge 2 ]; then
    echo "Specified source archive missing: $ARCHIVE"
    exit 1
else
    git -C "$SRC" archive --format=tar.gz --prefix=triton/ \
        --output="$WORK/upstream.tar.gz" "$COMMIT"
fi
echo "$SOURCE_SHA  $WORK/upstream.tar.gz" | sha256sum -c -
tar -xzf "$WORK/upstream.tar.gz" -C "$WORK"
TREE="$WORK/triton"
for patch in 0001-rdna1-dot-lowering.patch 0002-gfx1010-native-mixed-fma.patch 0003-gfx1010-packed-fp16-32.patch; do
    git -C "$TREE" apply --check "$PKG/$patch"
    git -C "$TREE" apply "$PKG/$patch"
    cp -- "$PKG/$patch" "$WORK/"
done
echo "SOURCE AND PATCHES: PASS"

# Use the same build tool versions as the already verified v0.1 build.
# A fresh venv is used so the baseline build environment remains untouched.
"$V1/build-venv/bin/python" -m pip freeze --all > "$WORK/build-requirements.lock"
"$TRAIN" -m venv "$WORK/build-venv"
BUILD_PY="$WORK/build-venv/bin/python"
export PATH="$WORK/build-venv/bin:$PATH"
"$BUILD_PY" -m pip install --no-deps -r "$WORK/build-requirements.lock"
"$BUILD_PY" -m pip check

# Copy/reflink the pinned dependencies (not the baseline build outputs).
# Upstream's cache helper refreshes its stable LLVM symlink in the new cache.
echo "========== REUSE PINNED DEPENDENCY CACHE (COPY) =========="
cp -a --reflink=auto "$V1/cache-home" "$WORK/cache-home"
export TRITON_HOME="$WORK/cache-home"
export TRITON_BUILD_DIR="$WORK/cmake-build"
export TRITON_WHEEL_VERSION_SUFFIX="+git669b31ac.prismml.rdna1.v3b"
export TRITON_BUILD_PROTON=OFF
export TRITON_BUILD_WITH_CCACHE=OFF
export TRITON_PARALLEL_LINK_JOBS=1
export TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF"
export MAX_JOBS="$JOBS"
mkdir "$WORK/wheels"
# lit 23.1.8 compatibility, the same fix previously verified on Armor.
"$BUILD_PY" - "$TREE/test/lit.cfg.py" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
old="lit.formats.ShTest(not llvm_config.use_lit_shell)"
new="lit.formats.ShTest(execute_external=False)"
assert s.count(old)==1
p.write_text(s.replace(old,new))
PY
echo "========== BUILD WHEEL (jobs=$MAX_JOBS) =========="
cd "$TREE"
"$BUILD_PY" -m pip wheel --no-build-isolation --no-deps -v \
    --wheel-dir "$WORK/wheels" .
# AGENTS.md: rebuild native compiler before lit (wheel already ran Ninja).
make PYTHON="$BUILD_PY" triton-opt
echo "========== COMPILER REGRESSION TESTS =========="
"$WORK/build-venv/bin/lit" -v \
    --filter='(accelerate-amd-matmul-gfx1010|tritongpu_to_llvm_gfx10_dot|accelerate-amd-matmul-fma|tritongpu_to_llvm_rdna)\.mlir$' \
    "$TRITON_BUILD_DIR/test" 2>&1 | tee "$WORK/regression-tests.log"
grep -Eq '^[[:space:]]*Passed[[:space:]]*:[[:space:]]*4([[:space:]]|$)' "$WORK/regression-tests.log"
shopt -s nullglob
wheels=("$WORK"/wheels/triton-*.whl)
test "${#wheels[@]}" -eq 1
sha256sum "${wheels[0]}" > "$WORK/wheel.sha256"
mkdir "$WORK/packages"
"$TRAIN" -m pip install --no-deps --only-binary=:all: \
    --target "$WORK/packages" "${wheels[0]}"
PYTHONPATH="$WORK/packages" "$TRAIN" - "$WORK/packages" "$VERSION" <<'PY'
import sys
from pathlib import Path
from importlib.metadata import distribution
d=distribution("triton")
assert d.version==sys.argv[2], d.version
assert Path(d.locate_file("triton")).resolve().is_relative_to(Path(sys.argv[1]).resolve())
print("OVERLAY DISTRIBUTION:", d.version)
PY
cp "$PKG/verify_experimental.sh" "$PKG/dot_ab.py" "$PKG/compare_ab.py" "$PKG/packed_reference.py" "$WORK/"
printf '%s\n' "$COMMIT" > "$WORK/BUILD_READY"
printf '%s\n' "$VERSION" > "$WORK/BUILD_VERSION"
echo "BUILD AND COMPILER TESTS: PASS"
echo "EXPERIMENTAL BUILD ROOT: $WORK"
echo "Next, run: bash '$WORK/verify_experimental.sh'"
