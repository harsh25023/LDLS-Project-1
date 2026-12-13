#!/usr/bin/env bash
# Bonus: one Mamba-3 decode step on CPU (SISO and MIMO), end to end.
#
#   bonus_mamba3/run_bonus.sh ref   # needs python3 + torch (CPU build is fine) + einops + numpy + git:
#                                   #   official refs, 1000-step float64 traces, official module code on CPU
#   bonus_mamba3/run_bonus.sh real  # python3 + torch + huggingface_hub + network: traces from REAL checkpoints
#                                   #   (state-spaces/mamba3-mimo-444m and -siso-187m, layer 0) + official module check
#   bonus_mamba3/run_bonus.sh cpu   # needs g++ (gcc >= 11) with OpenMP; optional llama.cpp for the ggml test:
#                                   #   build, STREAM, correctness on the traces, ggml graph, timings, analysis
#   bonus_mamba3/run_bonus.sh all   # both, on one machine
#   bonus_mamba3/run_bonus.sh c3 c5 # single steps of the cpu stage (c0..c9, c6m, c6t), e.g. when a shell has a time limit
#
# Environment: MACHINE (results folder name, default: CPU model + thread count), THREADS (default: 1,2,..,nproc),
#   REPS (timing repetitions, default 5), MIN_TIME (seconds per timing, default 0.25),
#   TRACES (default bonus_mamba3/traces), MAMBA_REPO (a clone of state-spaces/mamba; cloned at e9594ce if absent),
#   LLAMA_CPP_DIR (llama.cpp checkout; default third_party/llama.cpp; ggml is built there if needed).
# The two stages can run on different machines: copy the traces folder from the 'ref' machine to the 'cpu' one.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/.." && pwd)"; cd "$HERE"
STAGES="${*:-all}"
want() { case " $STAGES " in *" $1 "*|*" all "*) return 0;; esac; [ "${1#c}" != "$1" ] && case " $STAGES " in *" cpu "*) return 0;; esac; return 1; }
PY="${PYTHON:-python3}"
NPROC="$(nproc 2>/dev/null || echo 4)"
CPU="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: //; s/([^)]*)//g; s/ CPU//; s/Intel //; s/Core //; s/Processor//; s/@.*//; s/  */ /g; s/^ //; s/ $//; s/ /-/g')"
MACHINE="${MACHINE:-${CPU:-cpu}-${NPROC}t}"
OUT="$HERE/results/$MACHINE"; TR="${TRACES:-$HERE/traces}"; K="$HERE/kernels/build"
MREPO="${MAMBA_REPO:-$HERE/.mamba-official}"
LLAMA="${LLAMA_CPP_DIR:-$REPO/third_party/llama.cpp}"
THREADS="${THREADS:-$(seq -s, 1 "$NPROC")}"
TMAX="$(echo "$THREADS" | tr ',' '\n' | sort -n | tail -1)"   # thread count for the correctness tests
REPS="${REPS:-5}"; MIN_TIME="${MIN_TIME:-0.25}"                    # repetitions and seconds per timing
mkdir -p "$OUT"
echo "== machine $MACHINE ($NPROC threads) -> $OUT"

if want ref; then
  if [ ! -d "$MREPO/mamba_ssm" ]; then
    git clone -q --filter=blob:none https://github.com/state-spaces/mamba.git "$MREPO"
    git -C "$MREPO" checkout -q e9594ce1c732d97440f0332fdc43170a2294dbfa
  fi
  echo "== R1. official reference functions, verbatim (state-spaces/mamba $(git -C "$MREPO" rev-parse --short=10 HEAD))"
  $PY ref/extract_official_refs.py --repo "$MREPO"
  git -C "$REPO" diff --quiet -- bonus_mamba3/ref/official_refs.py 2>/dev/null && echo "   identical to the committed copy" || true
  echo "== R2. our step (layer_ref.py) vs the authors' independent recurrent SISO reference"
  $PY ref/layer_ref.py crosscheck | tee "$OUT/crosscheck.log"
  echo "== R3. 1000-step float64 traces (d_model 512: 16 heads x 64 x 128), SISO, MIMO R=4, Mamba-2"
  $PY ref/layer_ref.py traces --out "$TR" --steps 1000 --d-model 512 | tee "$OUT/traces.log"
  echo "== R4. the official Mamba3.step / Mamba2.step module code itself on CPU vs the traces"
  $PY ref/official_module_cpu.py --repo "$MREPO" --traces "$TR" | tee "$OUT/official_module_cpu.log"
fi

if want real; then
  echo "== R5. traces with REAL weights (public Hugging Face checkpoints, layer 0) + the official module on them"
  : > "$OUT/real_weights.log"
  for M in ${REAL_MODELS:-state-spaces/mamba3-mimo-444m state-spaces/mamba3-siso-187m}; do
    n="real_$(echo "${M#*/mamba3-}" | tr -d '.-')"
    $PY ref/real_weights.py --model "$M" --out "$TR/$n" --steps 1000 2>&1 | tee -a "$OUT/real_weights.log" \
      || echo "!! $M: download or extraction failed (see above); continuing without it" | tee -a "$OUT/real_weights.log"
  done
  RW="$(cd "$TR" && ls -d real_* 2>/dev/null | paste -sd, -)"
  [ -n "$RW" ] && $PY ref/official_module_cpu.py --repo "$MREPO" --traces "$TR" --which "$RW" | tee "$OUT/real_official_module_cpu.log"
fi

if want c0; then
  [ -f "$TR/mamba3_siso/y_ref.npy" ] || { echo "no traces in $TR: run '$0 ref' first (or copy them here)"; exit 1; }
  { echo "machine: $MACHINE"; uname -a; grep -m1 'model name' /proc/cpuinfo; nproc;
    grep -o -w 'avx2\|avx512f\|fma\|avx_vnni' /proc/cpuinfo | sort | uniq -c;
    lscpu 2>/dev/null | grep -i 'cache\|MHz\|Thread\|Core'; free -m | head -2; g++ --version | head -1;
    echo "THREADS=$THREADS OMP_PLACES=${OMP_PLACES:-} OMP_PROC_BIND=${OMP_PROC_BIND:-}"; } > "$OUT/hardware.txt"
  if [ -d "$LLAMA/ggml" ] && ! ls "$LLAMA"/build/bin/libggml-cpu.* >/dev/null 2>&1; then
    echo "== C0. building ggml (CPU) in $LLAMA"
    cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF > "$OUT/ggml_build.log" 2>&1
    cmake --build "$LLAMA/build" -j "$NPROC" --target ggml ggml-base ggml-cpu >> "$OUT/ggml_build.log" 2>&1
  fi
fi
if want c1; then
  echo "== C1. build kernels"
  kernels/build.sh "$LLAMA" > "$OUT/build.log" 2>&1 || { cat "$OUT/build.log"; exit 1; }
fi
if want c2; then
  echo "== C2. STREAM (same source and size as Project 1: 40M doubles, 20 passes)"
  gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=40000000 -DNTIMES=20 "$REPO/data/stream/stream.c" -o "$K/stream" 2>/dev/null
  : > "$OUT/stream.log"
  for t in ${THREADS//,/ }; do
    echo "threads=$t $(OMP_NUM_THREADS=$t OMP_PROC_BIND=close "$K/stream" | grep -E '^(Copy|Triad):' | tr -s ' ' | tr '\n' ' ')" | tee -a "$OUT/stream.log"
  done
fi
if want c3; then
  echo "== C3. correctness: 1000 steps vs the float64 traces (tolerance 1e-5 per step, 1e-4 final states)"
  : > "$OUT/test_step.log"
  for d in "$TR"/*/; do   # random-weight traces, and real-weight ones if the 'real' stage ran
    t="$(basename "$d")"
    [ -f "$d/config.json" ] || continue
    echo "-- trace $t" >> "$OUT/test_step.log"
    OMP_NUM_THREADS="$TMAX" "$K/test_step" "$TR/$t" --csv "$OUT/errors_$t.csv" | tee -a "$OUT/test_step.log"
    if [ -x "$K/test_step_avx2" ] && ! tail -4 "$OUT/test_step.log" | grep -q 'impl=avx2 '; then   # AVX-512 host: also the laptop path
      OMP_NUM_THREADS="$TMAX" "$K/test_step_avx2" "$TR/$t" | grep -v 'impl=scalar' | tee -a "$OUT/test_step.log"
    fi
  done
  # negative test: one NaN in a weight matrix must make every check FAIL (a NaN must never be skipped as "no error")
  : > "$OUT/test_step_negative.log"
  for t0 in mamba3_siso mamba3_mimo4 mamba2; do
   [ -f "$TR/$t0/config.json" ] || continue
   for bin in "$K/test_step" "$K/test_step_avx2"; do
    [ -x "$bin" ] || continue
    for w in out_proj in_proj; do
      if OMP_NUM_THREADS="$TMAX" "$bin" "$TR/$t0" --poison "$w" > "$K/neg.out"; then st=0; else st=$?; fi
      nf="$(grep -c ' FAIL ' "$K/neg.out" || true)"; np="$(grep -c ' PASS ' "$K/neg.out" || true)"
      v="OK"; { [ "$st" = 1 ] && [ "$nf" -ge 2 ] && [ "$np" = 0 ]; } || v="BROKEN"
      echo "NEGATIVE $(basename "$bin") trace=$t0 one NaN in $w: exit $st, $nf FAIL, $np PASS -> $v" | tee -a "$OUT/test_step_negative.log"
      cat "$K/neg.out" >> "$OUT/test_step_negative.log"
      [ "$v" = OK ] || { echo "ERROR: the correctness test did not catch a NaN weight"; exit 1; }
    done
   done
  done
fi
if want c4; then
  echo "== C4. stretch: the step as ggml operators in a ggml graph"
  : > "$OUT/ggml_op_test.log"
  if [ -x "$K/ggml_op_test" ]; then
    for d in "$TR"/mamba3_*/ "$TR"/real_*/; do
      [ -f "$d/config.json" ] && "$K/ggml_op_test" "$d" "$TMAX" | tee -a "$OUT/ggml_op_test.log"
    done
  else
    echo "skipped: no ggml build (set LLAMA_CPP_DIR)" | tee "$OUT/ggml_op_test.log"
  fi
fi
if want c5; then
  echo "== C5. time per step + arithmetic intensity, equal state size (64 heads x 64 x 128 = 2 MiB fp32 per layer)"
  echo "   state update only, one layer (state cache-resident); FMA-peak clock check before and after"
  "$K/bench_step" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --modes core-cache --csv "$OUT/bench_cache.csv" | tee "$OUT/bench_cache.log"
fi
if want c6; then
  echo "== C6. state update cycling through enough layers that their states are 4x the LLC (DRAM-resident, as in decode),"
  echo "   with ablations: no software prefetch (pf0) and MIMO without operand packing"
  "$K/bench_step" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --modes core-dram --extra m2:pf0,siso:pf0,mimo4:pf0,mimo4:unpacked \
    --csv "$OUT/bench_dram.csv" | tee "$OUT/bench_dram.log"
fi
if want c6m; then
  echo "== C6m. the two public Mamba-3 MIMO shapes, cycling exactly their 24 layers (model cards on Hugging Face):"
  echo "   mamba3-mimo-1.5b: d_model 2048, 64 heads -> 24 x 2 MiB = 48 MiB of state;"
  echo "   mamba3-mimo-444m: d_model 1024, 32 heads -> 24 x 1 MiB = 24 MiB of state"
  "$K/bench_step" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --modes core-dram --layers 24 --d-model 2048 \
    --csv "$OUT/bench_model1p5b.csv" | tee "$OUT/bench_model1p5b.log"
  "$K/bench_step" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --modes core-dram --layers 24 --d-model 1024 \
    --csv "$OUT/bench_model444m.csv" | tee "$OUT/bench_model444m.log"
fi
if want c6t; then
  echo "== C6t. one whole token of the public model shapes (24 x (mixer + gated MLP) + tied head, bf16 weights):"
  echo "   444M shape (d_model 1024, MLP 1792): Mamba-2, SISO, MIMO-4; 1.5B shape (d_model 2048, MLP 3824): SISO, MIMO-4"
  "$K/bench_step" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --modes token --d-model 1024 --layers 24 \
    --d-inter 1792 --configs m2,siso,mimo4 --no-peak 1 --csv "$OUT/bench_token444m.csv" | tee "$OUT/bench_token444m.log"
  "$K/bench_step" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --modes token --d-model 2048 --layers 24 \
    --d-inter 3824 --configs siso,mimo4 --no-peak 1 --csv "$OUT/bench_token1p5b.csv" | tee "$OUT/bench_token1p5b.log"
fi
if want c7; then
  echo "== C7. full layer step (in_proj and out_proj GEMVs in bf16, preprocessing, RoPE, update, gate)"
  "$K/bench_step" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --modes layer --csv "$OUT/bench_layer.csv" | tee "$OUT/bench_layer.log"
fi
if want c9; then
  echo "== C9. is our Mamba-2 step a fair baseline? vs llama.cpp's own Mamba-2 operator (ggml SSM_SCAN), same state size"
  if [ -x "$K/ggml_ssm_scan_cmp" ]; then
    "$K/ggml_ssm_scan_cmp" --threads "$THREADS" --reps "$REPS" --min-time "$MIN_TIME" --csv "$OUT/ggml_ssm_scan_cmp.csv" \
      | tee "$OUT/ggml_ssm_scan_cmp.log"
  else
    echo "skipped: no ggml build" | tee "$OUT/ggml_ssm_scan_cmp.log"
  fi
fi
if want c8; then
  echo "== C8. analysis"
  $PY analyze.py "$OUT"
fi
