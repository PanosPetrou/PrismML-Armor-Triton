#!/usr/bin/env bash
# Separate explicitly invoked hardware verification phase.
set -eo pipefail
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V1="/usr/local/PrismML-Training-overlays/triton-rdna1-v01.vkWCB6"
test "$(cat "$WORK/BUILD_READY")" = 669b31acc1dd1b3fd93286afd5db67f65d9f7557
test "$(cat "$WORK/BUILD_VERSION")" = 3.8.0+git669b31ac.prismml.rdna1.v2a
test "$(cat "$V1/BUILD_READY")" = 669b31acc1dd1b3fd93286afd5db67f65d9f7557
sha256sum -c "$WORK/wheel.sha256"
sha256sum -c "$V1/wheel.sha256"
cd /usr/local/src/PrismML-Training
source /etc/PrismML-Training/training_tf527_env.sh
if pgrep -af '[t]rain_domain_v05.py|[p]rismml_dpo_v01.py|[p]robe_qwen_gdr.py|[t]est_fla(_qwen)?\.py|[b]enchmark.py (dot-v01|fp32|mixed|packed|partial16)|[c]ompute.py (dependency|throughput-c[148])|[d]ot_ab.py (A1|A2|B1|B2)|[v]erify_rdna1.py (vector|native-fp16|bf16-mul|fp16-dot|bf16-dot)'; then
    echo "ERROR: Training or benchmark active"
    exit 1
fi
systemctl stop prismml-armor prismml-armor-image-worker
for SERVICE in prismml-armor prismml-armor-image-worker; do
    if systemctl is-active --quiet "$SERVICE"; then
        echo "ERROR: $SERVICE is active"
        exit 1
    fi
done
ulimit -c 0
unset PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1
BASE_PATH="${PYTHONPATH:-}"
export AMDGCN_USE_BUFFER_OPS=0
VERIFY="$(mktemp -d "$WORK/hardware.XXXXXX")"
echo "RESULT DIRECTORY: $VERIFY"
export PYTHONPATH="$WORK/packages${BASE_PATH:+:$BASE_PATH}"
export PRISMML_TRITON_OVERLAY="$WORK/packages"
export TRITON_CACHE_DIR="$VERIFY/smoke-triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$VERIFY/smoke-inductor-cache"
for MODE in vector native-fp16 bf16-mul fp16-dot bf16-dot; do
    echo "========== V0.2a BASIC: $MODE =========="
    timeout --signal=TERM --kill-after=10s 600s \
        ./venv/bin/python -u "$WORK/verify_rdna1.py" "$MODE" "$VERIFY" \
        2>&1 | tee "$VERIFY/$MODE.log"
done
echo "V0.2a BASIC HARDWARE: PASS"
# Warmed cache reused within each compiler only; ABBA avoids simple order bias.
for LABEL in A1 B1 B2 A2; do
    if [[ "$LABEL" == A* ]]; then
        ROOT="$V1"
    else
        ROOT="$WORK"
    fi
    export PYTHONPATH="$ROOT/packages${BASE_PATH:+:$BASE_PATH}"
    export PRISMML_TRITON_OVERLAY="$ROOT/packages"
    export TRITON_CACHE_DIR="$VERIFY/cache-${LABEL:0:1}/triton"
    export TORCHINDUCTOR_CACHE_DIR="$VERIFY/cache-${LABEL:0:1}/inductor"
    BASE="-"
    PREV="-"
    if [ "$LABEL" != A1 ]; then
        BASE="$VERIFY/A1/outputs.pt"
    fi
    if [ "$LABEL" = B2 ]; then
        PREV="$VERIFY/B1/outputs.pt"
    fi
    mkdir "$VERIFY/$LABEL"
    echo "========== DOT A/B: $LABEL =========="
    timeout --verbose --signal=TERM --kill-after=30s 1800s \
        ./venv/bin/python -u "$WORK/dot_ab.py" "$LABEL" "$VERIFY/$LABEL" "$BASE" "$PREV" \
        2>&1 | tee "$VERIFY/$LABEL/verification.log"
done
./venv/bin/python "$WORK/compare_ab.py" "$VERIFY" | tee "$VERIFY/summary.txt"
echo "RESULT DIRECTORY: $VERIFY"
echo "Inference services remain stopped. No training configuration or baseline overlay changed."
