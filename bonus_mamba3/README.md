# Bonus: one Mamba-3 decode step on CPU (SISO and MIMO)

This folder is the Project 1 bonus. It contains the decode step of one Mamba-3 layer, written in C++ with
scalar and AVX2 code paths, for SISO and for MIMO at rank 4. The step is checked against the official
`state-spaces/mamba` code over 1,000 decode steps. It is timed against the Mamba-2 step at the same state size,
on a laptop CPU. The write-up is `report/bonus_report.pdf` (2 pages); `report/bonus_slides.pptx` is a 5-slide
addendum on the Project 1 talk template.

**Answer.** MIMO's extra compute comes at little cost when the decode state streams from memory. It slows the
step when the whole state fits in cache.

- **Work.** At equal state size (64 heads x 64 x 128, 2 MiB of fp32 state per layer), the rank-4 MIMO state
  update does 3.6x the FLOPs of SISO. Its arithmetic intensity is 2.74 FLOP/byte against 0.84 for SISO. Both
  are far below this CPU's ridge point: 6.7 FLOP/byte on 1 core and 17 FLOP/byte on 4 cores (FMA peak divided
  by STREAM triad).
- **State in DRAM, as in decode.** We cycled through 66 layers, so the states are 4x the 33 MiB L3. MIMO takes
  113 µs per layer on 4 threads, against 108 µs for SISO (x1.05, range 1.03-1.09) and 105 µs for Mamba-2. All
  three run at the memory roof (40-43 GB/s). On 1 core the gap is x1.17 (167 vs 144 µs), because one core's
  FMA throughput is no longer far ahead of its share of memory bandwidth.
- **The two public MIMO shapes.** The mamba3-mimo-1.5b shape has 24 layers x 2 MiB = 48 MiB of state. There
  MIMO costs x1.10-1.21 (94 vs 82 µs at 4 threads). The mamba3-mimo-444m shape has 24 x 1 MiB = 24 MiB of
  state, which fits in L3. There the update is compute-bound and MIMO doubles it (x2.0-2.1; 19.7 vs 9.5 µs at
  4 threads). With one layer's state hot in L2/L3 the gap is x2.6-2.8, with MIMO at 350 GFLOP/s, 56 % of the
  FMA peak.
- **Whole layer.** Measured with the bf16 in/out projections included, MIMO costs x1.06-1.07. Almost all of
  that is MIMO's larger `in_proj`, which holds B and C for 4 ranks: +3.1 MB of weights per layer, about 77 µs
  at the 41 GB/s the layer step reaches (measured difference: 71 µs at 4 threads). The update's extra compute is not what costs the time.

## What the brief asked, and where it is

| Bonus step (brief) | Where | Result (laptop) |
|---|---|---|
| 1. Read the recurrence | `report/bonus_report.pdf` §II | exponential-trapezoidal update, data-dependent rotation of B and C, optional rank-R MIMO |
| 2. Run the official reference on CPU; extract one layer's decode step, SISO then MIMO | `ref/extract_official_refs.py` (verbatim copies of the authors' PyTorch references, `state-spaces/mamba` e9594ce); `ref/layer_ref.py` (one layer's `Mamba3.step` built from them); `ref/official_module_cpu.py` (the unmodified `Mamba3.step` and `Mamba2.step` module code run on CPU) | the official module code equals our float64 step exactly (difference 0.0 over 1,000 steps, SISO and MIMO) |
| 3. SISO in plain C++, then SIMD, within a stated tolerance over 1,000 steps | `kernels/ssm.h` (one source; scalar, AVX2, AVX-512, NEON), `kernels/test_step.cpp` | tolerance 1e-5 relative per step (layer output and mixer output), 1e-4 final states; worst 4.4e-7 (AVX2), 1.1e-6 (scalar) |
| 4. MIMO at rank 4, same check | same kernel, R = 4 | worst 4.9e-7 (AVX2), 9.7e-7 (scalar) |
| 5. Time per step + arithmetic intensity: SISO, MIMO, Mamba-2 at the same state size | `kernels/bench_step.cpp`, `analyze.py` | `results/laptop-i7-14700HX-vm4t/summary.md`, figures there |
| 6. One-paragraph answer with numbers | above; `report/bonus_report.pdf` §V | |
| 7. Stretch: the kernel as a ggml operator in a small ggml graph | `kernels/ggml_op_test.cpp` (ggml from llama.cpp 2bc46ba, the commit used for the rest of Project 1) | `mul_mat -> custom ops -> mul_mat`; worst 4.6e-7 vs the float64 reference |

**Checkpoints.** The authors' Mamba-3 checkpoints are on Hugging Face (`state-spaces/mamba3-{siso,mimo}-{187m,
444m,894m,1.5b}`). Their model cards still say "while this repository is private", but the files can be downloaded
(`hf download state-spaces/mamba3-mimo-444m`). The brief allows random weights for speed and correctness (not for
perplexity), so the timings and the main traces use seeded random weights. `run_bonus.sh real` also builds traces
from layer 0 of `mamba3-mimo-444m` and `mamba3-siso-187m` and checks the kernel on those real weights. We used the
model cards' shapes (24 layers; d_model 2048 or 1024; 64 or 32 heads of 64 x 128) for the model-shaped timings.

## How to run

```
bash /mnt/c/Users/jain2/Documents/ldls/p1_bonus_wsl.sh   # = bonus_mamba3/wsl/run_wsl.sh: everything, in WSL2 on the laptop
bonus_mamba3/run_bonus.sh ref   # python3 + torch (CPU build) + einops + numpy + git: refs, traces, official module check
bonus_mamba3/run_bonus.sh real  # + huggingface_hub and network: traces from the real 444M MIMO and 187M SISO checkpoints
bonus_mamba3/run_bonus.sh cpu   # g++ >= 11 with OpenMP (+ llama.cpp for the ggml test): build, STREAM, tests, timings, analysis
bonus_mamba3/run_bonus.sh all   # both on one machine
bonus_mamba3/run_bonus.sh c5 c6 # single steps (c0..c8, c6m), for shells with a time limit
```

`ref` clones `state-spaces/mamba` at e9594ce if `MAMBA_REPO` is not set. It writes three 1,000-step float64
traces (SISO, MIMO R=4 and Mamba-2; d_model 512, 16 heads x 64 x 128; about 68 MB in total, not committed) to
`bonus_mamba3/traces/`. The traces are deterministic: `results/traces_sha256.txt` holds their digest, which was
the same on both machines. The `cpu` stage reads the traces, so the two stages can run on different machines. We
ran `ref` in a cloud container (Python with PyTorch) and `cpu` on the laptop, which has no PyTorch.

## Where it ran

| | |
|---|---|
| CPU | Intel Core i7-14700HX laptop (Raptor Lake-R; AVX2 + FMA + AVX-VNNI, no AVX-512; L3 33 MiB). Project 1's own measurements used an i7-13700HX laptop. |
| OS | Linux VM on that laptop, 4 vCPUs, 4 GB RAM, Ubuntu 22.04, GCC 11.4, `-O3 -march=native -fopenmp` |
| Cores | The register-only FMA peak scales 165 -> 330 -> 466 -> 623 GFLOP/s at 1-4 threads (about 5.1 GHz x 32 FLOP/cycle per core), so the 4 vCPUs are 4 separate performance cores at full turbo. We measured it before and after every benchmark; it stayed within 4 %. |
| Memory | STREAM triad, with Project 1's source and size (40 M doubles, 20 passes): 24.5 / 27.7 / 33.0 / 36.7 GB/s at 1-4 threads. Project 1's laptop measured 22.9 / 25.0 / 32.8 at 1 / 2 / 4. |
| Reference | `results/reference-cloud-container/`: Python 3.13, PyTorch 2.15 (CPU), `state-spaces/mamba` e9594ce. Its three logs are copied next to the laptop results so that `summary.md` lists every check. |

Benchmark method: we built every case of one mode first, then timed them round-robin inside each of 5
repetitions, rotating the order. Each repetition runs for at least 0.25 s. We report the median and the min-max
range. A ratio between two cases is taken inside a repetition, then summarised the same way.

## Correctness (1,000 decode steps; full logs in `results/laptop-i7-14700HX-vm4t/summary.md`)

| check | worst per-step relative error | |
|---|---:|---|
| our float64 step vs the authors' independent recurrent SISO reference (`mamba3_siso_step_ref`) | 4.4e-16 | PASS |
| official `Mamba3.step` module (SISO, MIMO R=4) and `Mamba2.step`, float64 states, vs our float64 step | 0.0 | PASS |
| official `Mamba3.step` as shipped (float32 SSM and angle states) vs float64: the yardstick for float32 kernels | 2.5e-7 / 2.3e-7 | |
| C++ SISO: scalar / AVX2 | 1.1e-6 / 4.4e-7 | PASS |
| C++ MIMO R=4: scalar / AVX2 | 9.7e-7 / 4.9e-7 | PASS |
| C++ Mamba-2: scalar / AVX2 | 1.05e-6 / 4.6e-7 | PASS |
| ggml graph, SISO / MIMO R=4 | 4.5e-7 / 4.6e-7 | PASS |

The error is the maximum absolute difference divided by the maximum of the reference, for each step. Final
states are within the 1e-4 state tolerance: SSM state up to 8.3e-6, previous-B state up to 9.5e-6, angle up to
1.6e-5 rad. The official module's own float32 state ends 9.9e-6 away from the float64 one.

## Design choices in the kernel (`kernels/ssm.h`)

- **Layout.** The state is (heads, headdim, d_state) in fp32, with each row of d_state = 128 contiguous. We
  vectorise along d_state (16 AVX2 vectors per row), loop over the 64 rows of a head, and split heads across
  OpenMP threads. Per state element: 1 multiply (decay), 2R FMAs (the trapezoidal update with this step's and
  the previous step's B), and R FMAs (readout).
- **Operand packing (MIMO).** B_r, B_prev_r and C_r of one head lie 32 KiB apart (rank stride = heads x d_state),
  so the 12 operand streams hit the same L1 sets. We pack them per head (6 KiB, about 1.5 % of the work). Without
  packing, the update is x1.14 slower on 1 thread and x1.02-1.03 on 2-4 threads.
- **Software prefetch.** We prefetch each state row 8 rows (4 KiB) ahead. Without it the DRAM-resident update is
  x1.03-1.06 slower for Mamba-2, x1.04-1.13 for SISO and x1.09-1.28 for MIMO.
- **Epilogue.** MIMO's gate needs 4 SiLUs per output element (16,384 per step at 64 heads). Computing them one
  at a time with a scalar `expf` was a visible part of the MIMO step, so the D skip, the gate and the output
  projection are vectorised over headdim with a Cephes-style `exp` (about 2 ulp).
- **Rotation angle.** We keep the angle modulo 2π, as the official recurrent test reference does. The module
  accumulates it unwrapped in float32, which loses digits over long sequences.

## Limitations

- Timings come from a 4-vCPU Linux VM on the laptop, not from WSL2 on all 8 performance cores as in Project 1.
  The FMA scaling shows 4 separate performance cores, and STREAM is within 12 % of Project 1's laptop.
- The weights are random: checkpoints were not accessible (see above). Speed and correctness do not depend on
  the weight values.
- The state is fp32, as in the official decode kernel. A bf16 state would halve the bytes and double the
  arithmetic intensity, which would push MIMO closer to compute-bound and make it relatively more expensive.
- `../ldls-p1-mamba-cpu.zip` holds an alternative implementation that we did not go with; it is not part of this
  bonus.

## Files

`ref/` official refs (verbatim, Apache-2.0, `LICENSE-mamba`), the layer step, traces, the module check ·
`kernels/` C++ kernels, tests, benchmark, ggml graph, `build.sh` · `run_bonus.sh` end to end · `analyze.py` tables,
`numbers.json`, figures · `results/<machine>/` raw CSVs, logs, `summary.md`, figures · `report/` the write-up
(`bonus_report.tex/.pdf`), the slides, and `slide_figures.py` for the slide-sized figures.
