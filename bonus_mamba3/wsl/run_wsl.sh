#!/usr/bin/env bash
# Project 1 bonus, all of it on the laptop in WSL2 (where Project 1 was measured): official reference and traces,
# traces from the real public Mamba-3 checkpoints, kernels, correctness, ggml graph, timings, analysis.
#
# Before starting: charger in, Windows power mode "Best performance", other programs closed. Then, in WSL (Ubuntu):
#
#     bash /mnt/c/Users/jain2/Documents/ldls/p1_bonus_wsl.sh
#
# Takes about 40 minutes (checkpoint downloads, 1.3 GB, only the first time; a ggml build; about 25 minutes of timings,
# 15 repetitions of 0.5 s each; keep the laptop plugged in and otherwise idle). Peak memory about 4.5 GB.
# Results go to ldls\p1_bonus_wsl_results.tgz and ldls\p1_bonus_wsl_summary.md. Running it again reuses what is done.
set -euo pipefail
LDLS="${LDLS:-/mnt/c/Users/jain2/Documents/ldls}"
W="${HOME}/p1-bonus"
REPO=https://github.com/harsh25023/LDLS-Project-1
LLAMA_COMMIT=2bc46baa9207d098d03741ac394e7faaf1a955b6
say() { echo; echo "== $*"; }

say "1/6 tools"
missing=""
for t in gcc g++ cmake make git python3; do command -v "$t" >/dev/null || missing="$missing $t"; done
if [ -n "$missing" ]; then
  echo "missing:$missing   install once with:  sudo apt update && sudo apt install -y build-essential cmake git python3-venv"
  exit 3
fi
echo "ok: $(gcc --version | head -1), $(python3 --version), $(nproc) CPUs, $(free -g | awk '/Mem:/{print $2}') GB in WSL"

say "2/6 repository in $W/repo"
mkdir -p "$W"
if [ -d "$W/repo/.git" ]; then   # results of an earlier run are in the repository now: take its version
  git -C "$W/repo" fetch -q --depth 1 origin main && git -C "$W/repo" reset -q --hard FETCH_HEAD
else
  git clone -q --depth 1 "$REPO" "$W/repo"
fi
cd "$W/repo"
echo "commit $(git log --oneline -1)"
if [ -z "${P1B_REEXEC:-}" ] && ! cmp -s "${BASH_SOURCE[0]}" bonus_mamba3/wsl/run_wsl.sh; then
  echo "(running the repository's copy of this script)"; P1B_REEXEC=1 exec bash bonus_mamba3/wsl/run_wsl.sh
fi

say "3/6 Python (torch CPU, einops, pandas, matplotlib, huggingface_hub)"
if [ -f "$HOME/ldls-laptop/venv/bin/activate" ]; then
  VENV="$HOME/ldls-laptop/venv"          # the final project's laptop environment already has torch (CPU)
else
  VENV="$W/venv"
  [ -d "$VENV" ] || python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c "import torch" 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cpu
python -c "import einops, pandas, matplotlib, huggingface_hub, safetensors" 2>/dev/null \
  || pip install -q einops numpy pandas matplotlib huggingface_hub safetensors
python -c "import torch, einops, pandas, matplotlib, huggingface_hub; print('torch', torch.__version__, 'from', '$VENV')"

say "4/6 one thread per performance core"
# P-cores have two hardware threads, E-cores one: take the first thread of each 2-thread core. If the VM does not
# show that, fall back to Project 1's choice (logical CPUs 0, 2, ..., 14).
PL=()
declare -A seen=()
for c in $(seq 0 $(($(nproc) - 1))); do
  f="/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list"
  [ -f "$f" ] || continue
  sib="$(cat "$f")"
  n="$(echo "$sib" | tr ',' '\n' | awk -F- '{ s += (NF == 2) ? $2 - $1 + 1 : 1 } END { print s }')"
  if [ "$n" = 2 ] && [ -z "${seen[$sib]:-}" ]; then seen[$sib]=1; PL+=("$c"); fi
done
if [ "${#PL[@]}" -lt 2 ]; then
  PL=(0 2 4 6 8 10 12 14); echo "(no SMT topology visible: using CPUs 0, 2, ..., 14 like Project 1)"
fi
PL=("${PL[@]:0:8}")
OMP_PLACES="$(printf '{%s},' "${PL[@]}")"
PLACES="${OMP_PLACES%,}"; unset OMP_PLACES   # set only for the C++ stage below (PyTorch would oversubscribe them)
THREADS="$(for t in 1 2 4 8; do [ "$t" -le "${#PL[@]}" ] && echo "$t"; done | paste -sd, -)"
export THREADS REPS="${REPS:-15}" MIN_TIME="${MIN_TIME:-0.5}"
echo "OMP_PLACES=$PLACES  threads $THREADS  repetitions $REPS x ${MIN_TIME}s"

say "5/6 run (reference, real weights, kernels, timings)"
CPU="$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //; s/([^)]*)//g; s/ CPU//; s/Intel //; s/Core //; s/@.*//; s/  */ /g; s/^ //; s/ $//; s/ /-/g')"
export MACHINE="${MACHINE:-laptop-${CPU}-wsl2}"
export MAMBA_REPO="$W/mamba-official" LLAMA_CPP_DIR="$W/llama.cpp" PYTHON=python
if [ ! -d "$MAMBA_REPO/mamba_ssm" ]; then
  git clone -q --filter=blob:none https://github.com/state-spaces/mamba.git "$MAMBA_REPO"
  git -C "$MAMBA_REPO" checkout -q e9594ce1c732d97440f0332fdc43170a2294dbfa
fi
if [ ! -d "$LLAMA_CPP_DIR/ggml" ]; then
  mkdir -p "$LLAMA_CPP_DIR"
  git -C "$LLAMA_CPP_DIR" init -q
  git -C "$LLAMA_CPP_DIR" remote add origin https://github.com/ggml-org/llama.cpp
  git -C "$LLAMA_CPP_DIR" fetch -q --depth 1 origin "$LLAMA_COMMIT"
  git -C "$LLAMA_CPP_DIR" checkout -q FETCH_HEAD
fi
bash bonus_mamba3/run_bonus.sh ref real
OMP_PLACES="$PLACES" OMP_PROC_BIND=close bash bonus_mamba3/run_bonus.sh cpu
OUT="bonus_mamba3/results/$MACHINE"
( cd bonus_mamba3/traces && find . -name '*.npy' -path './m*' | sort | xargs sha256sum | sha256sum ) > "$OUT/traces_sha256.txt"

say "6/6 results -> $LDLS"
tar czf "$LDLS/p1_bonus_wsl_results.tgz" -C bonus_mamba3/results "$MACHINE"
cp "$OUT/summary.md" "$LDLS/p1_bonus_wsl_summary.md"
echo "done: $LDLS/p1_bonus_wsl_results.tgz"
