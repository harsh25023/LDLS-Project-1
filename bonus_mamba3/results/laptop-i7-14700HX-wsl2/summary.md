# Bonus results: one decode step at equal state size (64 heads x 64 x 128 = 2 MiB fp32 per layer)

Machine: `laptop-i7-14700HX-wsl2`. Medians of 5 repetitions, cases timed round-robin. FLOP/byte from analytical counts (bench_step.cpp: flops_core / bytes_core, + projection weights in 'layer' mode). DRAM-bound = counted bytes / STREAM triad at that thread count (does not apply to the cache-resident rows, whose state comes from L2/L3); FMA-bound = counted FLOPs / register-only FMA peak.

## State update, 1 layer (state cache-resident)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 40.4 (39.4-42.9) | 0.62 | 65.2 | 104.8 | 165.7 | 15.5 | x0.81 (0.80-0.81) |
| Mamba-3 SISO | 1 | 49.9 (48.7-53.4) | 0.84 | 74.3 | 88.2 | 172.7 | 21.8 | 1 |
| Mamba-3 MIMO R=2 | 1 | 71.8 (70.5-73.8) | 1.51 | 96.0 | 63.4 | 178.5 | 40.6 | x1.44 (1.34-1.48) |
| Mamba-3 MIMO R=4 | 1 | 127.4 (126.4-132.8) | 2.74 | 104.2 | 38.1 | 190.0 | 78.1 | x2.60 (2.49-2.64) |
| Mamba-2 | 2 | 21.5 (21.0-21.9) | 0.62 | 122.3 | 196.7 | 150.8 | 7.7 | x0.83 (0.79-0.84) |
| Mamba-3 SISO | 2 | 25.8 (25.7-26.9) | 0.84 | 143.8 | 170.8 | 157.2 | 10.9 | 1 |
| Mamba-3 MIMO R=2 | 2 | 37.8 (37.6-39.4) | 1.51 | 182.7 | 120.7 | 162.4 | 20.3 | x1.46 (1.46-1.48) |
| Mamba-3 MIMO R=4 | 2 | 69.9 (66.3-75.4) | 2.74 | 189.9 | 69.4 | 172.9 | 39.0 | x2.72 (2.56-2.85) |
| Mamba-2 | 4 | 15.4 (12.0-22.2) | 0.62 | 170.6 | 274.3 | 112.6 | 4.2 | x0.83 (0.79-1.21) |
| Mamba-3 SISO | 4 | 15.4 (15.0-21.8) | 0.84 | 241.2 | 286.5 | 117.3 | 5.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 26.4 (22.1-36.9) | 1.51 | 261.0 | 172.3 | 121.2 | 10.9 | x1.54 (1.46-1.77) |
| Mamba-3 MIMO R=4 | 4 | 39.0 (37.7-42.8) | 2.74 | 340.2 | 124.3 | 129.1 | 21.0 | x2.50 (1.96-2.54) |
| Mamba-2 | 8 | 12.4 (10.5-13.9) | 0.62 | 211.9 | 340.7 | 112.1 | 2.3 | x1.05 (0.71-1.20) |
| Mamba-3 SISO | 8 | 11.9 (9.2-16.6) | 0.84 | 312.2 | 370.8 | 116.9 | 3.2 | 1 |
| Mamba-3 MIMO R=2 | 8 | 21.4 (14.4-30.6) | 1.51 | 322.9 | 213.2 | 120.8 | 6.0 | x1.80 (1.38-2.11) |
| Mamba-3 MIMO R=4 | 8 | 33.8 (27.8-41.2) | 2.74 | 392.1 | 143.3 | 128.6 | 11.6 | x3.03 (2.04-3.62) |

## State update, cycling layers (states in DRAM, as in decode)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 142.8 (134.5-151.9) | 0.62 | 18.4 | 29.6 | 165.7 | 15.5 | x0.92 (0.81-1.01) |
| Mamba-3 SISO | 1 | 152.0 (145.4-175.3) | 0.84 | 24.4 | 29.0 | 172.7 | 21.8 | 1 |
| Mamba-3 MIMO R=2 | 1 | 158.5 (156.2-192.0) | 1.51 | 43.5 | 28.7 | 178.5 | 40.6 | x1.04 (0.91-1.29) |
| Mamba-3 MIMO R=4 | 1 | 178.3 (175.2-195.3) | 2.74 | 74.4 | 27.2 | 190.0 | 78.1 | x1.15 (1.02-1.34) |
| Mamba-2 | 2 | 115.6 (110.4-144.4) | 0.62 | 22.7 | 36.6 | 150.8 | 7.7 | x0.95 (0.92-1.11) |
| Mamba-3 SISO | 2 | 124.7 (115.8-129.6) | 0.84 | 29.7 | 35.3 | 157.2 | 10.9 | 1 |
| Mamba-3 MIMO R=2 | 2 | 123.9 (118.4-141.9) | 1.51 | 55.7 | 36.8 | 162.4 | 20.3 | x0.99 (0.97-1.13) |
| Mamba-3 MIMO R=4 | 2 | 128.9 (125.7-132.3) | 2.74 | 103.0 | 37.6 | 172.9 | 39.0 | x1.03 (1.00-1.14) |
| Mamba-2 | 4 | 115.0 (103.1-136.0) | 0.62 | 22.9 | 36.8 | 112.6 | 4.2 | x0.95 (0.89-0.97) |
| Mamba-3 SISO | 4 | 119.1 (114.2-143.2) | 0.84 | 31.2 | 37.0 | 117.3 | 5.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 123.4 (112.5-127.9) | 1.51 | 55.9 | 36.9 | 121.2 | 10.9 | x1.00 (0.79-1.07) |
| Mamba-3 MIMO R=4 | 4 | 130.0 (117.6-151.6) | 2.74 | 102.1 | 37.3 | 129.1 | 21.0 | x1.06 (0.82-1.27) |
| Mamba-2 | 8 | 108.0 (99.4-111.6) | 0.62 | 24.3 | 39.1 | 112.1 | 2.3 | x0.93 (0.83-1.01) |
| Mamba-3 SISO | 8 | 119.2 (107.9-125.0) | 0.84 | 31.1 | 37.0 | 116.9 | 3.2 | 1 |
| Mamba-3 MIMO R=2 | 8 | 113.0 (109.1-113.6) | 1.51 | 61.0 | 40.3 | 120.8 | 6.0 | x0.95 (0.90-1.02) |
| Mamba-3 MIMO R=4 | 8 | 124.7 (114.8-126.4) | 2.74 | 106.5 | 38.9 | 128.6 | 11.6 | x1.05 (1.00-1.14) |

## Whole layer step (+ bf16 in/out projections)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 2912.7 (2592.6-3140.2) | 0.97 | 18.6 | 19.2 | 2189.1 | 319.5 | x1.09 (0.89-1.17) |
| Mamba-3 SISO | 1 | 2582.6 (2522.6-3257.6) | 0.99 | 21.7 | 22.0 | 2221.8 | 329.8 | 1 |
| Mamba-3 MIMO R=2 | 1 | 2618.8 (2615.3-2994.3) | 1.04 | 23.0 | 22.1 | 2268.7 | 354.7 | x1.03 (0.87-1.08) |
| Mamba-3 MIMO R=4 | 1 | 3028.4 (2675.9-3369.3) | 1.14 | 22.7 | 19.9 | 2362.4 | 404.6 | x1.18 (0.93-1.26) |
| Mamba-2 | 2 | 1823.6 (1684.5-1979.5) | 0.97 | 29.8 | 30.6 | 1992.4 | 159.5 | x0.96 (0.90-1.08) |
| Mamba-3 SISO | 2 | 1857.1 (1756.9-2012.5) | 0.99 | 30.2 | 30.5 | 2022.1 | 164.6 | 1 |
| Mamba-3 MIMO R=2 | 2 | 1819.1 (1739.3-1997.1) | 1.04 | 33.1 | 31.8 | 2064.8 | 177.0 | x0.98 (0.95-1.14) |
| Mamba-3 MIMO R=4 | 2 | 1907.5 (1801.4-1977.2) | 1.14 | 36.0 | 31.6 | 2150.1 | 201.9 | x1.03 (0.94-1.13) |
| Mamba-2 | 4 | 1466.1 (1441.5-2227.7) | 0.97 | 37.0 | 38.1 | 1487.3 | 85.7 | x1.00 (0.93-1.47) |
| Mamba-3 SISO | 4 | 1465.2 (1445.4-1587.4) | 0.99 | 38.2 | 38.7 | 1509.5 | 88.5 | 1 |
| Mamba-3 MIMO R=2 | 4 | 1467.8 (1429.6-1529.8) | 1.04 | 41.0 | 39.4 | 1541.3 | 95.2 | x0.99 (0.92-1.06) |
| Mamba-3 MIMO R=4 | 4 | 1538.7 (1477.0-1796.0) | 1.14 | 44.7 | 39.2 | 1605.0 | 108.6 | x1.06 (0.93-1.19) |
| Mamba-2 | 8 | 1299.1 (1224.6-1558.6) | 0.97 | 41.8 | 43.0 | 1481.4 | 47.5 | x1.02 (0.84-1.24) |
| Mamba-3 SISO | 8 | 1271.8 (1239.8-1522.3) | 0.99 | 44.0 | 44.6 | 1503.6 | 49.0 | 1 |
| Mamba-3 MIMO R=2 | 8 | 1321.5 (1245.8-1610.2) | 1.04 | 45.6 | 43.8 | 1535.3 | 52.7 | x1.03 (0.94-1.07) |
| Mamba-3 MIMO R=4 | 8 | 1376.2 (1354.8-1462.1) | 1.14 | 49.9 | 43.8 | 1598.7 | 60.2 | x1.09 (0.90-1.18) |

## mamba3-mimo-1.5b shape: 24 layers x 2 MiB = 48 MiB of state

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 106.3 (103.1-113.3) | 0.62 | 24.7 | 39.8 | 165.7 | 15.5 | x0.96 (0.89-1.01) |
| Mamba-3 SISO | 1 | 113.6 (110.5-117.2) | 0.84 | 32.7 | 38.8 | 172.7 | 21.8 | 1 |
| Mamba-3 MIMO R=2 | 1 | 118.7 (115.2-129.5) | 1.51 | 58.1 | 38.4 | 178.5 | 40.6 | x1.06 (1.03-1.13) |
| Mamba-3 MIMO R=4 | 1 | 162.9 (157.3-184.7) | 2.74 | 81.5 | 29.8 | 190.0 | 78.1 | x1.43 (1.39-1.58) |
| Mamba-2 | 2 | 84.6 (75.2-143.9) | 0.62 | 31.1 | 50.0 | 150.8 | 7.7 | x1.01 (0.71-1.39) |
| Mamba-3 SISO | 2 | 86.1 (81.9-109.6) | 0.84 | 43.1 | 51.2 | 157.2 | 10.9 | 1 |
| Mamba-3 MIMO R=2 | 2 | 93.2 (78.8-123.1) | 1.51 | 74.0 | 48.9 | 162.4 | 20.3 | x1.03 (0.90-1.12) |
| Mamba-3 MIMO R=4 | 2 | 107.7 (91.0-120.4) | 2.74 | 123.2 | 45.0 | 172.9 | 39.0 | x1.14 (0.98-1.31) |
| Mamba-2 | 4 | 59.2 (56.5-68.9) | 0.62 | 44.4 | 71.4 | 112.6 | 4.2 | x0.88 (0.57-0.99) |
| Mamba-3 SISO | 4 | 64.2 (60.1-121.2) | 0.84 | 57.8 | 68.7 | 117.3 | 5.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 72.7 (66.4-79.5) | 1.51 | 94.9 | 62.7 | 121.2 | 10.9 | x1.04 (0.66-1.21) |
| Mamba-3 MIMO R=4 | 4 | 75.3 (69.4-84.8) | 2.74 | 176.3 | 64.4 | 129.1 | 21.0 | x1.08 (0.70-1.25) |
| Mamba-2 | 8 | 51.0 (46.4-82.7) | 0.62 | 51.6 | 82.9 | 112.1 | 2.3 | x0.86 (0.75-1.06) |
| Mamba-3 SISO | 8 | 60.8 (54.7-79.4) | 0.84 | 61.0 | 72.5 | 116.9 | 3.2 | 1 |
| Mamba-3 MIMO R=2 | 8 | 74.8 (66.5-92.7) | 1.51 | 92.2 | 60.9 | 120.8 | 6.0 | x1.17 (1.09-1.49) |
| Mamba-3 MIMO R=4 | 8 | 75.9 (66.4-81.8) | 2.74 | 174.9 | 63.9 | 128.6 | 11.6 | x1.21 (0.93-1.39) |

## mamba3-mimo-444m shape: 24 layers x 1 MiB = 24 MiB of state

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 31.4 (29.9-33.0) | 0.62 | 41.8 | 67.2 | 82.9 | 7.7 | x0.90 (0.87-1.06) |
| Mamba-3 SISO | 1 | 34.1 (31.1-36.4) | 0.84 | 54.3 | 64.5 | 86.3 | 10.9 | 1 |
| Mamba-3 MIMO R=2 | 1 | 43.9 (40.2-50.4) | 1.51 | 78.6 | 51.9 | 89.2 | 20.3 | x1.38 (1.10-1.54) |
| Mamba-3 MIMO R=4 | 1 | 68.5 (67.3-70.8) | 2.74 | 96.8 | 35.4 | 95.0 | 39.1 | x1.98 (1.85-2.28) |
| Mamba-2 | 2 | 15.5 (15.3-15.7) | 0.62 | 85.0 | 136.6 | 75.4 | 3.9 | x0.87 (0.75-0.94) |
| Mamba-3 SISO | 2 | 17.6 (16.5-20.7) | 0.84 | 105.5 | 125.3 | 78.6 | 5.5 | 1 |
| Mamba-3 MIMO R=2 | 2 | 21.9 (21.0-24.9) | 1.51 | 157.4 | 103.9 | 81.2 | 10.1 | x1.21 (1.20-1.28) |
| Mamba-3 MIMO R=4 | 2 | 36.8 (35.2-39.7) | 2.74 | 180.4 | 65.9 | 86.5 | 19.5 | x2.14 (1.74-2.26) |
| Mamba-2 | 4 | 9.1 (8.9-11.8) | 0.62 | 145.0 | 233.1 | 56.3 | 2.1 | x0.95 (0.86-1.22) |
| Mamba-3 SISO | 4 | 9.7 (9.6-10.4) | 0.84 | 191.7 | 227.7 | 58.7 | 2.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 13.3 (12.7-14.3) | 1.51 | 259.7 | 171.5 | 60.6 | 5.4 | x1.38 (1.22-1.48) |
| Mamba-3 MIMO R=4 | 4 | 22.7 (21.5-22.8) | 2.74 | 292.2 | 106.8 | 64.5 | 10.5 | x2.31 (2.15-2.38) |
| Mamba-2 | 8 | 7.7 (6.0-8.6) | 0.62 | 170.4 | 274.0 | 56.1 | 1.2 | x0.89 (0.81-1.12) |
| Mamba-3 SISO | 8 | 8.1 (6.7-10.2) | 0.84 | 230.4 | 273.7 | 58.4 | 1.6 | 1 |
| Mamba-3 MIMO R=2 | 8 | 12.0 (9.6-13.0) | 1.51 | 287.2 | 189.7 | 60.4 | 3.0 | x1.26 (1.07-1.78) |
| Mamba-3 MIMO R=4 | 8 | 20.9 (13.8-21.7) | 2.74 | 316.9 | 115.8 | 64.3 | 5.8 | x2.70 (1.35-3.11) |

## Ablations (state update, DRAM-resident): time with the variant / time of the default kernel

| variant | threads | ratio (median, range) |
|---|---:|---:|
| m2:pf0 | 1 | 1.17 (1.08-1.30) |
| m2:pf0 | 2 | 1.07 (0.98-1.25) |
| m2:pf0 | 4 | 1.05 (0.94-1.17) |
| m2:pf0 | 8 | 1.23 (0.96-1.29) |
| siso:pf0 | 1 | 1.16 (1.00-1.21) |
| siso:pf0 | 2 | 1.09 (1.04-1.36) |
| siso:pf0 | 4 | 1.04 (0.89-1.14) |
| siso:pf0 | 8 | 1.03 (0.91-1.53) |
| mimo4:pf0 | 1 | 1.20 (1.17-1.46) |
| mimo4:pf0 | 2 | 1.15 (1.09-1.32) |
| mimo4:pf0 | 4 | 1.04 (0.94-1.24) |
| mimo4:pf0 | 8 | 1.10 (0.92-1.23) |
| mimo4:unpacked | 1 | 1.19 (1.15-1.34) |
| mimo4:unpacked | 2 | 1.06 (0.95-1.08) |
| mimo4:unpacked | 4 | 1.02 (0.96-1.12) |
| mimo4:unpacked | 8 | 1.10 (1.01-1.35) |

## STREAM (this machine, Project 1 source and size)

| threads | Copy GB/s | Triad GB/s |
|---:|---:|---:|
| 1 | 31.7 | 25.5 |
| 2 | 34.3 | 28.0 |
| 4 | 36.6 | 37.6 |
| 8 | 37.6 | 37.7 |

## FMA peak (registers only), GFLOP/s, measured before and after each benchmark

| file | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---:|---:|---:|---:|
| bench_cache_fma_peak_after | 168 | 332 | 595 | 1059 |
| bench_cache_fma_peak_before | 169 | 334 | 618 | 1104 |
| bench_dram_fma_peak_after | 154 | 299 | 581 | 1038 |
| bench_dram_fma_peak_before | 169 | 332 | 630 | 1054 |
| bench_layer_fma_peak_after | 166 | 333 | 600 | 1064 |
| bench_layer_fma_peak_before | 170 | 340 | 633 | 1142 |
| bench_model1p5b_fma_peak_after | 159 | 317 | 605 | 1078 |
| bench_model1p5b_fma_peak_before | 157 | 318 | 604 | 1033 |
| bench_model444m_fma_peak_after | 169 | 335 | 623 | 995 |
| bench_model444m_fma_peak_before | 158 | 326 | 615 | 1077 |

## Correctness

```
crosscheck SISO: our Mamba3.step port (rotary_ref + fused_ref_v2) vs official mamba3_siso_step_ref, 64 steps, float64: max rel. diff output 3.8e-16, final state 2.5e-15 -> PASS
RESULT official Mamba3.step SISO [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (72.4 ms/step in PyTorch)
RESULT official Mamba3.step SISO [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 2.7e-07 (t=905), final ssm state 7.0e-06  (yardstick for float32 kernels)  (72.7 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (72.2 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 2.6e-07 (t=590), final ssm state 9.9e-06  (yardstick for float32 kernels)  (72.3 ms/step in PyTorch)
RESULT official Mamba2.step [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (56.2 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (88.7 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 1.5e-05 (t=913), final ssm state 3.2e-04  (yardstick for float32 kernels)  (88.7 ms/step in PyTorch)
RESULT official Mamba3.step SISO [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (73.1 ms/step in PyTorch)
RESULT official Mamba3.step SISO [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 6.4e-06 (t=707), final ssm state 5.4e-04  (yardstick for float32 kernels)  (72.7 ms/step in PyTorch)
RESULT mamba2 mamba2                impl=scalar         steps=1000 threads=8  worst step rel.err=1.05e-06 (t=330)  mean=4.99e-07  mixer-y=1.14e-06  state[conv]=3.09e-07  state[ssm]=2.87e-07  tol=1e-05/1e-04  PASS  (0.157 ms/step)
RESULT mamba2 mamba2                impl=avx2           steps=1000 threads=8  worst step rel.err=4.58e-07 (t=404)  mean=2.35e-07  mixer-y=6.10e-07  state[conv]=1.16e-07  state[ssm]=1.70e-07  tol=1e-05/1e-04  PASS  (0.029 ms/step)
RESULT mamba3_mimo4 mamba3-mimo R=4 impl=scalar         steps=1000 threads=8  worst step rel.err=1.01e-06 (t=532)  mean=5.47e-07  mixer-y=1.36e-06  state[angle (abs, mod 2pi)]=1.17e-05  state[k (prev rotated B)]=9.00e-06  state[ssm]=7.94e-06  state[v (prev x)]=2.34e-07  tol=1e-05/1e-04  PASS  (0.254 ms/step)
RESULT mamba3_mimo4 mamba3-mimo R=4 impl=avx2           steps=1000 threads=8  worst step rel.err=4.80e-07 (t=307)  mean=2.59e-07  mixer-y=6.93e-07  state[angle (abs, mod 2pi)]=1.21e-05  state[k (prev rotated B)]=9.51e-06  state[ssm]=6.43e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.038 ms/step)
RESULT mamba3_mimo4 mamba3-mimo R=4 impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=4.80e-07 (t=307)  mean=2.59e-07  mixer-y=6.93e-07  state[angle (abs, mod 2pi)]=1.21e-05  state[k (prev rotated B)]=9.51e-06  state[ssm]=6.43e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.038 ms/step)
RESULT mamba3_siso mamba3-siso      impl=scalar         steps=1000 threads=8  worst step rel.err=1.18e-06 (t=213)  mean=5.30e-07  mixer-y=1.19e-06  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=6.78e-06  state[ssm]=7.31e-06  state[v (prev x)]=2.34e-07  tol=1e-05/1e-04  PASS  (0.139 ms/step)
RESULT mamba3_siso mamba3-siso      impl=avx2           steps=1000 threads=8  worst step rel.err=4.32e-07 (t=548)  mean=2.50e-07  mixer-y=1.02e-06  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=5.46e-06  state[ssm]=4.17e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.022 ms/step)
RESULT mamba3_siso mamba3-siso      impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=4.32e-07 (t=548)  mean=2.50e-07  mixer-y=1.02e-06  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=5.46e-06  state[ssm]=4.17e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.024 ms/step)
RESULT real_mimo444m mamba3-mimo R=4 impl=scalar         steps=1000 threads=8  worst step rel.err=1.40e-06 (t=775)  mean=3.18e-07  mixer-y=9.76e-07  state[angle (abs, mod 2pi)]=2.90e-05  state[k (prev rotated B)]=1.35e-05  state[ssm]=5.54e-06  state[v (prev x)]=2.70e-07  tol=1e-05/1e-04  PASS  (0.679 ms/step)
RESULT real_mimo444m mamba3-mimo R=4 impl=avx2           steps=1000 threads=8  worst step rel.err=8.87e-07 (t=369)  mean=1.16e-07  mixer-y=4.37e-07  state[angle (abs, mod 2pi)]=2.25e-05  state[k (prev rotated B)]=8.83e-06  state[ssm]=6.95e-06  state[v (prev x)]=1.31e-07  tol=1e-05/1e-04  PASS  (0.199 ms/step)
RESULT real_mimo444m mamba3-mimo R=4 impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=8.87e-07 (t=369)  mean=1.16e-07  mixer-y=4.37e-07  state[angle (abs, mod 2pi)]=2.25e-05  state[k (prev rotated B)]=8.83e-06  state[ssm]=6.95e-06  state[v (prev x)]=1.31e-07  tol=1e-05/1e-04  PASS  (0.184 ms/step)
RESULT real_siso187m mamba3-siso    impl=scalar         steps=1000 threads=8  worst step rel.err=1.15e-06 (t=460)  mean=3.73e-07  mixer-y=2.79e-06  state[angle (abs, mod 2pi)]=3.59e-05  state[k (prev rotated B)]=7.56e-06  state[ssm]=6.88e-06  state[v (prev x)]=2.45e-07  tol=1e-05/1e-04  PASS  (0.414 ms/step)
RESULT real_siso187m mamba3-siso    impl=avx2           steps=1000 threads=8  worst step rel.err=7.76e-07 (t=984)  mean=1.83e-07  mixer-y=9.42e-07  state[angle (abs, mod 2pi)]=1.76e-05  state[k (prev rotated B)]=5.93e-06  state[ssm]=5.99e-06  state[v (prev x)]=8.71e-08  tol=1e-05/1e-04  PASS  (0.073 ms/step)
RESULT real_siso187m mamba3-siso    impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=7.76e-07 (t=984)  mean=1.83e-07  mixer-y=9.42e-07  state[angle (abs, mod 2pi)]=1.76e-05  state[k (prev rotated B)]=5.93e-06  state[ssm]=5.99e-06  state[v (prev x)]=8.71e-08  tol=1e-05/1e-04  PASS  (0.079 ms/step)
RESULT ggml-graph [mamba3_mimo4] mamba3-mimo R=4 threads=8 steps=1000: max rel.err vs official float64 trace 4.57e-07, vs direct C++ step 4.01e-07  PASS   time/step: ggml graph 0.056 ms, direct 0.040 ms
RESULT ggml-graph [mamba3_siso] mamba3-siso R=1 threads=8 steps=1000: max rel.err vs official float64 trace 4.87e-07, vs direct C++ step 4.19e-07  PASS   time/step: ggml graph 0.042 ms, direct 0.025 ms
RESULT ggml-graph [real_mimo444m] mamba3-mimo R=4 threads=8 steps=1000: max rel.err vs official float64 trace 5.23e-07, vs direct C++ step 5.85e-07  PASS   time/step: ggml graph 0.509 ms, direct 0.476 ms
RESULT ggml-graph [real_siso187m] mamba3-siso R=1 threads=8 steps=1000: max rel.err vs official float64 trace 7.76e-07, vs direct C++ step 4.25e-07  PASS   time/step: ggml graph 0.087 ms, direct 0.068 ms
```
