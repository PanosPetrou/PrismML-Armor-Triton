#!/usr/bin/env bash
# This is a separate, explicitly invoked hardware verification phase.
set -euo pipefail
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
test "$(cat "$WORK/BUILD_READY")" = 669b31acc1dd1b3fd93286afd5db67f65d9f7557
sha256sum -c "$WORK/wheel.sha256"
cd /usr/local/src/PrismML-Training
source /etc/PrismML-Training/training_tf527_env.sh
if pgrep -af '[t]rain_domain_v05.py|[p]rismml_dpo_v01.py'; then
    echo "ERROR: Training active"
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
export PYTHONPATH="$WORK/packages${PYTHONPATH:+:$PYTHONPATH}"
export PRISMML_TRITON_OVERLAY="$WORK/packages"
export AMDGCN_USE_BUFFER_OPS=0
VERIFY="$(mktemp -d "$WORK/hardware.XXXXXX")"
export TRITON_CACHE_DIR="$VERIFY/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$VERIFY/inductor-cache"
for MODE in vector native-fp16 bf16-mul fp16-dot bf16-dot; do
    echo "========== $MODE =========="
    timeout --signal=TERM --kill-after=10s 300s \
        ./venv/bin/python -u "$WORK/verify_rdna1.py" "$MODE" "$VERIFY" \
        2>&1 | tee "$VERIFY/$MODE.log"
done
echo "TRITON RDNA1 BASIC HARDWARE VERIFICATION: PASS"
echo "Logs and ISA: $VERIFY"
echo "Inference services were stopped and remain stopped."
echo "This does not certify FLA or model training."
