# Bonus: one Mamba-3 decode step on CPU (SISO and MIMO)

This folder is the Project 1 bonus. It contains the decode step of one Mamba-3 layer, written in C++ with
scalar and AVX2 code paths, for SISO and for MIMO at rank 4. The step is checked against the official
`state-spaces/mamba` code over 1,000 decode steps, with random weights and with layer 0 of the public 444M MIMO
and 187M SISO checkpoints. It is timed against the Mamba-2 step at the same state size, on a laptop CPU in WSL2.
The write-up is `report/bonus_report.pdf` (2 pages); `report/bonus_slides.pptx` is a 5-slide addendum on the
Project 1 talk template.

**Answer.** MIMO's extra compute comes at little cost in decoding: the slowdown of the state update shrinks as more
of the state has to come from DRAM. At 8 threads MIMO takes 2.77x the SISO time for one layer's 2 MiB state hot in
cache, 2.03x for 24 MiB (the 444M shape, inside L3), 1.23x for 48 MiB (the 1.5B shape) and 1.05x for 132 MiB (66
layers), the usual case when decoding a deep model; the order is the same at 1, 2 and 4 threads. Per generated token
it costs 3-6 %, about what its extra weights cost to read. Numbers from WSL2, one thread per performance core, 15
repetitions of at least 0.5 s each:

- **Work.** At equal state size (64 heads x 64 x 128, 2 MiB of fp32 state per layer), the rank-4 MIMO state
  update does 3.6x the FLOPs of SISO. Its arithmetic intensity is 2.74 FLOP/byte against 0.84 for SISO. Both
  are far below this CPU's ridge point: 6.7 FLOP/byte on 1 core and 30 on 8 cores (FMA peak divided by STREAM
  triad).
- **State in DRAM, as in decode.** We cycled through 66 layers, so the states are 4x the 33 MiB L3. MIMO takes
  109 µs per layer on 8 threads, against 104 µs for SISO (x1.05, range 1.00-1.11) and 101 µs for Mamba-2. All
  three run at the memory roof (42-44 GB/s). On 1 core the gap is x1.18 (164 vs 140 µs), because one core's
  FMA throughput is no longer far ahead of its share of memory bandwidth.
- **The two public MIMO shapes, state update only.** The mamba3-mimo-1.5b shape has 24 layers x 2 MiB = 48 MiB of
  state, partly held in L3. There MIMO costs x1.12-1.38 (67 vs 54 µs at 8 threads). The mamba3-mimo-444m shape
  has 24 x 1 MiB = 24 MiB of state, which fits in L3. There the update is compute-bound and MIMO costs x2.0-2.2
  (13.6 vs 6.7 µs at 8 threads). With one layer's state hot in L2/L3 the gap is x2.5-2.8, with MIMO at up to
  485 GFLOP/s.
- **Whole layer.** With the bf16 in/out projections included, MIMO costs x1.06-1.09 per mixer layer. Most of that
  is MIMO's larger `in_proj`, which holds B and C for 4 ranks: +3.1 MB of weights per layer, about 67 µs at the
  47 GB/s the layer step reaches (measured difference: 103 µs at 8 threads).
- **Whole token.** One full token of each public shape (24 x (mixer + gated MLP) + tied output head, bf16): for the
  444M shape MIMO takes 23.4 ms against 22.1 ms for SISO and 22.2 ms for Mamba-2 (x1.05-1.06); for the 1.5B shape
  78.5 ms against 75.3 ms (x1.03-1.06). MIMO's extra weights add 4.8 % and 2.9 % to the bytes read per token, so the
  token-level cost is what reading those weights costs; the extra state-update compute stays hidden.
- **The Mamba-2 baseline is not weak.** llama.cpp's own Mamba-2 operator (ggml `SSM_SCAN`) gives the same result
  (3.6e-7) but is x1.35-1.56 slower than our Mamba-2 step with the states in DRAM (138 vs 102 µs at 8 threads) and
  x1.8 slower on 1 core with the state in cache. It writes the new state to a separate tensor; ours updates it in
  place.

A second run, in a quieter 4-vCPU Linux VM on the same laptop (`results/laptop-i7-14700HX-vm4t/`, 5 repetitions),
gives the same picture: x1.05 with the states in DRAM at 4 threads, x1.17 on 1 core, x2.6-2.8 cache-resident, x1.07
per whole layer.

## What the brief asked, and where it is

| Bonus step (brief) | Where | Result (laptop, WSL2) |
|---|---|---|
| 1. Read the recurrence | `report/bonus_report.pdf` §I | exponential-trapezoidal update, data-dependent rotation of B and C, optional rank-R MIMO |
| 2. Run the official reference on CPU; extract one layer's decode step, SISO then MIMO | `ref/extract_official_refs.py` (verbatim copies of the authors' PyTorch references, `state-spaces/mamba` e9594ce); `ref/layer_ref.py` (one layer's `Mamba3.step` built from them); `ref/official_module_cpu.py` (the unmodified `Mamba3.step` and `Mamba2.step` module code run on CPU); `ref/real_weights.py` (a layer of a real checkpoint) | the official module code equals our float64 step exactly (difference 0.0 over 1,000 steps, SISO and MIMO, random and real weights) |
| 3. SISO in plain C++, then SIMD, within a stated tolerance over 1,000 steps | `kernels/ssm.h` (one source; scalar, AVX2, AVX-512, NEON), `kernels/test_step.cpp` | tolerance 1e-5 relative per step (layer output and mixer output), 1e-4 final states; worst 1.0e-6 (AVX2), 2.8e-6 (scalar) |
| 4. MIMO at rank 4, same check | same kernel, R = 4 | worst 8.9e-7 (AVX2), 1.4e-6 (scalar) |
| 5. Time per step + arithmetic intensity: SISO, MIMO, Mamba-2 at the same state size | `kernels/bench_step.cpp` (state update, whole layer, whole token), `kernels/ggml_ssm_scan_cmp.cpp` (our Mamba-2 vs llama.cpp's), `analyze.py` | `results/laptop-i7-14700HX-wsl2/summary.md`, figures there |
| 6. One-paragraph answer with numbers | above; `report/bonus_report.pdf` §IV | |
| 7. Stretch: the kernel as a ggml operator in a small ggml graph | `kernels/ggml_op_test.cpp` (ggml from llama.cpp 2bc46ba, the commit used for the rest of Project 1) | `mul_mat -> custom ops -> mul_mat`; worst 7.8e-7 vs the float64 reference |

**Checkpoints.** The authors' Mamba-3 checkpoints are on Hugging Face (`state-spaces/mamba3-{siso,mimo}-{187m,
444m,894m,1.5b}`). Their model cards still say "while this repository is private", but the files download without
logging in (`hf download state-spaces/mamba3-mimo-444m`). The brief allows random weights for speed and correctness
(not for perplexity), so the timings and the main traces use seeded random weights. `run_bonus.sh real` also builds
1,000-step traces from layer 0 of `mamba3-mimo-444m` and `mamba3-siso-187m` (their real weights; inputs are the
model's own embedding rows for random tokens, through the block's RMSNorm) and the kernel is checked on those too.
The model cards' shapes (24 layers; d_model 2048 or 1024; 64 or 32 heads of 64 x 128) are used for the
model-shaped timings.

## How to run

```
bash /mnt/c/Users/jain2/Documents/ldls/p1_bonus_wsl.sh   # = bonus_mamba3/wsl/run_wsl.sh: everything, in WSL2 on the laptop
bonus_mamba3/run_bonus.sh ref   # python3 + torch (CPU build) + einops + numpy + git: refs, traces, official module check
bonus_mamba3/run_bonus.sh real  # + huggingface_hub and network: traces from the real 444M MIMO and 187M SISO checkpoints
bonus_mamba3/run_bonus.sh cpu   # g++ >= 11 with OpenMP (+ llama.cpp for the ggml test): build, STREAM, tests, timings, analysis
bonus_mamba3/run_bonus.sh all   # ref + cpu on one machine
bonus_mamba3/run_bonus.sh c5 c6 # single steps (c0..c8, c6m), for shells with a time limit
```

`ref` clones `state-spaces/mamba` at e9594ce if `MAMBA_REPO` is not set. It writes three 1,000-step float64 traces
(SISO, MIMO R=4 and Mamba-2; d_model 512, 16 heads x 64 x 128; about 68 MB in total, not committed) to
`bonus_mamba3/traces/`. Weights and inputs are seeded; the float64 reference outputs can differ in the last bits
between PyTorch builds, so each results folder records the digest of the traces it was tested on
(`traces_sha256.txt`). The `cpu` stage only reads traces, so the stages can also run on different machines (the
VM run used traces made in a cloud container, `results/reference-cloud-container/`).

## Where it ran

| | WSL2 run (main) | VM run (cross-check) |
|---|---|---|
| CPU | Intel Core i7-14700HX laptop (Raptor Lake-R; AVX2 + FMA + AVX-VNNI, no AVX-512; L3 33 MiB). Project 1's own measurements used an i7-13700HX laptop. | same laptop |
| OS, compiler | WSL2 (Linux 6.6.87), 28 logical CPUs, 7.6 GB; GCC 15.2, `-O3 -march=native -fopenmp` | Linux VM, 4 vCPUs, 4 GB; GCC 11.4 |
| Threads | 1, 2, 4, 8, pinned to CPUs 0, 2, ..., 14 (one per core, as in Project 1) | 1-4 |
| FMA peak (registers only, before and after every benchmark) | 168-173 GFLOP/s on 1 thread (about 5.3 GHz x 32 FLOP/cycle), 1014-1209 on 8: 8 performance cores at about 4.5 GHz | 162-168 on 1, 618-628 on 4 |
| STREAM triad (Project 1's source and size, 40 M doubles, 20 passes) | 25.5 / 28.4 / 37.6 / 38.4 GB/s at 1 / 2 / 4 / 8 threads (Project 1's laptop: 22.9 / 25.0 / 32.8 / 33.3) | 24.5 / 27.7 / 33.0 / 36.7 at 1-4 |

Benchmark method: we built every case of one mode first, then timed them round-robin inside each of 15
repetitions (5 in the VM run), rotating the order. Each repetition runs for at least 0.5 s (0.25 s in the VM run).
We report the median and the min-max range. A ratio between two cases is taken inside a repetition, then
summarised the same way. Cache-resident steps last only 7-40 µs, so at 4-8 threads in WSL2 their ranges stay wide
(Windows runs beside them); the DRAM-resident, whole-layer and whole-token ranges are narrow.

## Correctness (1,000 decode steps; logs in `results/laptop-i7-14700HX-wsl2/`)

Worst per-step error = max over steps of max|y - y_ref| / max|y_ref|, taking the larger of the layer output and
the mixer output (before `out_proj`).

| check | random weights: SISO / MIMO-4 / Mamba-2 | real weights: SISO 187M / MIMO-4 444M (layer 0) |
|---|---:|---:|
| our float64 step vs the authors' independent recurrent SISO reference | 3.8e-16 / - / - | |
| official `Mamba3.step`, `Mamba2.step` module code, float64 states, vs our float64 step | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 |
| official module as shipped (float32 SSM and angle states) vs float64: the yardstick | 2.7e-7 / 2.6e-7 / - | 6.4e-6 / 1.5e-5 |
| C++ scalar | 1.2e-6 / 1.4e-6 / 1.1e-6 | 2.8e-6 / 1.4e-6 |
| C++ AVX2 | 1.0e-6 / 6.9e-7 / 6.1e-7 | 9.4e-7 / 8.9e-7 |
| ggml graph | 4.9e-7 / 4.6e-7 / - | 7.8e-7 / 5.2e-7 |

All pass (tolerance 1e-5 per step; 1e-4 for the final states, which are within 3.6e-5). A NaN or infinity in any
output or final state counts as an infinite error, and the run lists how many there were. A negative test checks
this: with one NaN put into `in_proj` or `out_proj` (`test_step --poison`), every check must FAIL, for SISO, MIMO and
Mamba-2, scalar and AVX2 (`test_step_negative.log`); `run_bonus.sh` stops if one does not. With the real weights,
the official module's own float32 state drifts further from float64 than our kernel does. The likely reason is the
rotation angle: our kernel keeps it modulo 2π, while the module accumulates it unwrapped in float32.

## Design choices in the kernel (`kernels/ssm.h`)

- **Layout.** The state is (heads, headdim, d_state) in fp32, with each row of d_state = 128 contiguous. We
  vectorise along d_state (16 AVX2 vectors per row), loop over the 64 rows of a head, and split heads across
  OpenMP threads. Per state element: 1 multiply (decay), 2R FMAs (the trapezoidal update with this step's and
  the previous step's B), and R FMAs (readout).
- **Operand packing (MIMO).** B_r, B_prev_r and C_r of one head lie 32 KiB apart (rank stride = heads x d_state),
  so the 12 operand streams hit the same L1 sets. We pack them per head (6 KiB, about 1.5 % of the work). Without
  packing, the DRAM-resident MIMO update is x1.18 slower on 1 thread and x1.02-1.09 on 2-8 threads.
- **Software prefetch.** We prefetch each state row 8 rows (4 KiB) ahead. Without it the DRAM-resident update is
  x1.02-1.07 slower for Mamba-2, x1.01-1.15 for SISO and x1.02-1.29 for MIMO (most on 1 thread).
- **Epilogue.** MIMO's gate needs 4 SiLUs per output element (16,384 per step at 64 heads). Computing them one
  at a time with a scalar `expf` was a visible part of the MIMO step, so the D skip, the gate and the output
  projection are vectorised over headdim with a Cephes-style `exp` (about 2 ulp).
- **Rotation angle.** We keep the angle modulo 2π, as the official recurrent test reference does. The module
  accumulates it unwrapped in float32, which loses digits over long sequences (likely why the shipped module drifts
  more with the real weights, above).

## Limitations

- Cache-resident timings at 4-8 threads in WSL2 are noisy (ranges in `summary.md`); the medians agree with the
  quieter VM run. The DRAM-resident, whole-layer and whole-token timings, which answer the question, are tight.
- Speed was measured with random weights; the real checkpoints were used for correctness only. Speed does not
  depend on the weight values. The whole-token timing uses the public models' shapes with bf16 weights, as released
  (no quantisation).
- The state is fp32, as in the official decode kernel. A bf16 state would halve the bytes and double the
  arithmetic intensity, which would push MIMO closer to compute-bound and make it relatively more expensive.
- `../ldls-p1-mamba-cpu.zip` holds an alternative implementation that we did not go with; it is not part of this
  bonus.

## Files

`ref/` official refs (verbatim, Apache-2.0, `LICENSE-mamba`), the layer step, traces, real-weight traces, the
module check · `kernels/` C++ kernels, tests, benchmark, ggml graph, `build.sh` · `run_bonus.sh` end to end ·
`wsl/run_wsl.sh` the WSL2 run · `analyze.py` tables, `numbers.json`, figures · `results/<machine>/` raw CSVs,
logs, `summary.md`, figures · `report/` the write-up (`bonus_report.tex/.pdf`), the slides, and `slide_figures.py`
for the slide-sized figures.
