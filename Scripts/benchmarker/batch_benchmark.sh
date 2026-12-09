#!/bin/bash
# batch-benchmark.sh — run benchmarker.py for every scenario config
# sequentially. Run it from the folder that contains the Config-*
# directories and benchmarker.py:
#
#   chmod +x batch-benchmark.sh && ./batch-benchmark.sh
#
# Add / remove / reorder configs by editing the SETTINGS list below;
# each entry is the full path to a settings file.
#
# Notes:
# - benchmarker.py exits 1 when some answers are INVALID (expected in
#   real runs), so the script does NOT abort on a nonzero exit code;
#   it only reports it. It aborts only if the script itself cannot run.
# - Full console output of every config is kept in batch-logs/.

set -u

# --- edit this list to control the batch --------------------------------
SETTINGS=(
    "Config-1/config-1-b-ablation-v3-qwen.json"
    "Config-2/config-2-b-ablation-v3-qwen.json"
    "Config-3/config-3-b-ablation-v3-qwen.json"
    "Config-4/config-4-b-ablation-v3-qwen.json"
    "Config-5/config-5-b-ablation-v3-qwen.json"
)
# -------------------------------------------------------------------------

LOGDIR="batch-logs"
mkdir -p "$LOGDIR"

overall_start=$(date +%s)
failed=()
skipped=()

for settings in "${SETTINGS[@]}"; do
    if [[ ! -f "$settings" ]]; then
        echo "SKIP: $settings not found"
        skipped+=("$settings")
        continue
    fi
    echo
    echo "=============================================================="
    echo "[$(date '+%H:%M:%S')] running: python3 benchmarker.py --settings $settings"
    echo "=============================================================="
    logfile="$LOGDIR/$(echo "$settings" | tr '/' '_')-$(date +%Y%m%d-%H%M%S).log"
    python3 benchmarker.py --settings "$settings" 2>&1 | tee "$logfile"
    rc=${PIPESTATUS[0]}
    if [[ $rc -eq 0 ]]; then
        echo "[$(date '+%H:%M:%S')] $settings: all answers OK"
    else
        # exit 1 = some INVALID answers (normal); 2+ = real failure
        echo "[$(date '+%H:%M:%S')] $settings: exit code $rc" \
             "(1 = some invalid answers, expected; higher = check the log)"
        [[ $rc -ge 2 ]] && failed+=("$settings")
    fi
done

elapsed=$(( $(date +%s) - overall_start ))
echo
echo "=============================================================="
echo "BATCH DONE in $((elapsed / 3600))h $(((elapsed % 3600) / 60))m"
echo "=============================================================="
((${#skipped[@]})) && echo "skipped (no such file): ${skipped[*]}"
((${#failed[@]}))  && echo "FAILED (exit >= 2): ${failed[*]}" \
                   || echo "no hard failures"
