#!/usr/bin/env bash
# Project 1 bonus: re-run only the correctness checks on the laptop in WSL2, after a change to the checker.
# Builds the kernels, runs the 1000-step tests on every trace (random and real weights), the NaN negative test
# and the ggml graph test. No timings. About 2 minutes. Needs the full run (run_wsl.sh) to have run once, for
# the traces and the ggml build. In WSL (Ubuntu):
#
#     bash ~/p1-bonus/repo/bonus_mamba3/wsl/rerun_tests.sh
#
# Result: ldls\p1_bonus_tests.tgz (test logs and per-step error files).
set -euo pipefail
LDLS="${LDLS:-/mnt/c/Users/jain2/Documents/ldls}"
W="${HOME}/p1-bonus"
cd "$W/repo"
git fetch -q --depth 1 origin main && git reset -q --hard FETCH_HEAD   # keeps the traces (not in git)
echo "commit $(git log --oneline -1)"
if [ -z "${P1B_REEXEC:-}" ] && ! cmp -s "${BASH_SOURCE[0]}" bonus_mamba3/wsl/rerun_tests.sh; then
  P1B_REEXEC=1 exec bash bonus_mamba3/wsl/rerun_tests.sh
fi
[ -f bonus_mamba3/traces/mamba3_siso/y_ref.npy ] || { echo "no traces: run run_wsl.sh first"; exit 1; }
CPU="$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //; s/([^)]*)//g; s/ CPU//; s/Intel //; s/Core //; s/@.*//; s/  */ /g; s/^ //; s/ $//; s/ /-/g')"
export MACHINE="${MACHINE:-laptop-${CPU}-wsl2}" LLAMA_CPP_DIR="$W/llama.cpp" THREADS=1,2,4,8
bash bonus_mamba3/run_bonus.sh c1 c3 c4
cd bonus_mamba3/results
files="$(ls "$MACHINE"/test_step*.log "$MACHINE"/ggml_op_test.log "$MACHINE"/build.log "$MACHINE"/errors_*.csv)"
# shellcheck disable=SC2086
tar czf "$LDLS/p1_bonus_tests.tgz" $files
echo "done: $LDLS/p1_bonus_tests.tgz"
t="$MACHINE/test_step.log"; n="$MACHINE/test_step_negative.log"; g="$MACHINE/ggml_op_test.log"
echo "correctness: $(grep -c ' PASS ' "$t") PASS, $(grep -c ' FAIL ' "$t" || true) FAIL;" \
     "ggml graph: $(grep -c ' PASS ' "$g") PASS, $(grep -c ' FAIL ' "$g" || true) FAIL;" \
     "NaN negative test: $(grep -c -- '-> OK' "$n") of $(grep -c '^NEGATIVE' "$n") caught"
