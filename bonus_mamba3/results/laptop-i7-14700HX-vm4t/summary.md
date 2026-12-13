# Bonus results: one decode step at equal state size (64 heads x 64 x 128 = 2 MiB fp32 per layer)

Machine: `laptop-i7-14700HX-vm4t`. Medians of 5 repetitions, cases timed round-robin. FLOP/byte from analytical counts (bench_step.cpp: flops_core / bytes_core, + projection weights in 'layer' mode). DRAM-bound = counted bytes / STREAM triad at that thread count (does not apply to the cache-resident rows, whose state comes from L2/L3); FMA-bound = counted FLOPs / register-only FMA peak.

## State update, 1 layer (state cache-resident)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 38.1 (37.9-39.4) | 0.62 | 69.0 | 110.9 | 172.3 | 15.6 | x0.88 (0.87-0.90) |
| Mamba-3 SISO | 1 | 43.8 (43.3-44.0) | 0.84 | 84.8 | 100.7 | 179.6 | 22.0 | 1 |
| Mamba-3 MIMO R=2 | 1 | 67.6 (65.9-69.2) | 1.51 | 102.0 | 67.3 | 185.6 | 40.8 | x1.55 (1.50-1.58) |
| Mamba-3 MIMO R=4 | 1 | 117.3 (116.3-120.0) | 2.74 | 113.2 | 41.3 | 197.6 | 78.6 | x2.70 (2.64-2.74) |
| Mamba-2 | 2 | 20.5 (20.3-22.4) | 0.62 | 128.1 | 206.0 | 152.6 | 8.0 | x0.80 (0.73-0.95) |
| Mamba-3 SISO | 2 | 25.2 (23.5-27.7) | 0.84 | 147.0 | 174.6 | 159.0 | 11.2 | 1 |
| Mamba-3 MIMO R=2 | 2 | 37.8 (35.0-47.8) | 1.51 | 182.7 | 120.6 | 164.4 | 20.9 | x1.56 (1.39-1.72) |
| Mamba-3 MIMO R=4 | 2 | 65.4 (61.7-70.8) | 2.74 | 202.9 | 74.1 | 175.0 | 40.1 | x2.56 (2.28-2.90) |
| Mamba-2 | 3 | 16.9 (16.1-19.4) | 0.62 | 155.2 | 249.6 | 128.2 | 5.6 | x0.90 (0.80-0.93) |
| Mamba-3 SISO | 3 | 19.0 (18.0-24.0) | 0.84 | 195.7 | 232.4 | 133.6 | 7.8 | 1 |
| Mamba-3 MIMO R=2 | 3 | 29.4 (27.5-39.6) | 1.51 | 234.8 | 155.0 | 138.1 | 14.6 | x1.54 (1.22-1.88) |
| Mamba-3 MIMO R=4 | 3 | 55.5 (48.6-63.7) | 2.74 | 239.3 | 87.4 | 147.0 | 28.0 | x2.76 (2.40-3.06) |
| Mamba-2 | 4 | 12.9 (12.5-13.1) | 0.62 | 204.0 | 328.0 | 115.1 | 4.2 | x0.88 (0.86-0.90) |
| Mamba-3 SISO | 4 | 14.6 (14.3-15.0) | 0.84 | 254.7 | 302.5 | 120.0 | 5.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 21.4 (21.3-21.9) | 1.51 | 321.9 | 212.6 | 124.0 | 10.9 | x1.48 (1.42-1.50) |
| Mamba-3 MIMO R=4 | 4 | 37.9 (37.0-39.5) | 2.74 | 350.4 | 128.1 | 132.0 | 21.0 | x2.58 (2.53-2.74) |

## State update, cycling layers (states in DRAM, as in decode)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 143.2 (141.5-144.7) | 0.62 | 18.4 | 29.5 | 172.3 | 15.6 | x1.00 (0.98-1.03) |
| Mamba-3 SISO | 1 | 143.8 (140.2-145.5) | 0.84 | 25.8 | 30.6 | 179.6 | 22.0 | 1 |
| Mamba-3 MIMO R=2 | 1 | 148.5 (147.9-153.7) | 1.51 | 46.4 | 30.7 | 185.6 | 40.8 | x1.04 (1.02-1.06) |
| Mamba-3 MIMO R=4 | 1 | 167.2 (164.1-168.5) | 2.74 | 79.4 | 29.0 | 197.6 | 78.6 | x1.17 (1.15-1.17) |
| Mamba-2 | 2 | 116.3 (116.0-116.8) | 0.62 | 22.6 | 36.4 | 152.6 | 8.0 | x0.98 (0.94-1.00) |
| Mamba-3 SISO | 2 | 118.4 (116.5-123.4) | 0.84 | 31.4 | 37.2 | 159.0 | 11.2 | 1 |
| Mamba-3 MIMO R=2 | 2 | 120.1 (119.5-123.4) | 1.51 | 57.5 | 37.9 | 164.4 | 20.9 | x1.01 (0.99-1.03) |
| Mamba-3 MIMO R=4 | 2 | 125.0 (122.7-127.0) | 2.74 | 106.2 | 38.8 | 175.0 | 40.1 | x1.05 (1.01-1.06) |
| Mamba-2 | 3 | 108.7 (108.1-115.1) | 0.62 | 24.2 | 38.9 | 128.2 | 5.6 | x1.00 (0.97-1.04) |
| Mamba-3 SISO | 3 | 110.9 (108.9-111.9) | 0.84 | 33.4 | 39.7 | 133.6 | 7.8 | 1 |
| Mamba-3 MIMO R=2 | 3 | 111.4 (110.7-117.3) | 1.51 | 61.9 | 40.9 | 138.1 | 14.6 | x1.01 (1.00-1.06) |
| Mamba-3 MIMO R=4 | 3 | 116.2 (115.0-118.8) | 2.74 | 114.2 | 41.7 | 147.0 | 28.0 | x1.05 (1.04-1.08) |
| Mamba-2 | 4 | 105.3 (104.8-107.0) | 0.62 | 25.0 | 40.2 | 115.1 | 4.2 | x0.98 (0.97-0.99) |
| Mamba-3 SISO | 4 | 108.1 (106.7-110.0) | 0.84 | 34.3 | 40.8 | 120.0 | 5.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 108.7 (107.6-114.0) | 1.51 | 63.4 | 41.9 | 124.0 | 10.9 | x1.02 (1.00-1.05) |
| Mamba-3 MIMO R=4 | 4 | 113.3 (111.9-116.3) | 2.74 | 117.1 | 42.8 | 132.0 | 21.0 | x1.05 (1.03-1.09) |

## Whole layer step (+ bf16 in/out projections)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 2849.7 (2795.0-2902.7) | 0.97 | 19.0 | 19.6 | 2277.0 | 321.3 | x1.02 (1.01-1.04) |
| Mamba-3 SISO | 1 | 2764.1 (2741.7-2836.4) | 0.99 | 20.3 | 20.5 | 2311.0 | 331.6 | 1 |
| Mamba-3 MIMO R=2 | 1 | 2801.3 (2730.3-2844.9) | 1.04 | 21.5 | 20.7 | 2359.8 | 356.7 | x1.01 (0.99-1.03) |
| Mamba-3 MIMO R=4 | 1 | 2939.5 (2877.0-2976.0) | 1.14 | 23.4 | 20.5 | 2457.3 | 406.8 | x1.07 (1.03-1.07) |
| Mamba-2 | 2 | 1728.3 (1706.8-1748.3) | 0.97 | 31.4 | 32.3 | 2016.0 | 164.2 | x1.01 (0.98-1.04) |
| Mamba-3 SISO | 2 | 1702.7 (1680.6-1764.8) | 0.99 | 32.9 | 33.3 | 2046.1 | 169.4 | 1 |
| Mamba-3 MIMO R=2 | 2 | 1709.8 (1691.1-1776.0) | 1.04 | 35.2 | 33.9 | 2089.3 | 182.2 | x1.00 (0.98-1.04) |
| Mamba-3 MIMO R=4 | 2 | 1803.5 (1796.0-1811.7) | 1.14 | 38.1 | 33.4 | 2175.6 | 207.9 | x1.06 (1.02-1.07) |
| Mamba-2 | 3 | 1569.6 (1563.2-1583.1) | 0.97 | 34.6 | 35.6 | 1693.6 | 114.6 | x1.00 (1.00-1.01) |
| Mamba-3 SISO | 3 | 1569.7 (1555.9-1575.6) | 0.99 | 35.7 | 36.1 | 1718.9 | 118.3 | 1 |
| Mamba-3 MIMO R=2 | 3 | 1587.7 (1581.5-1603.5) | 1.04 | 37.9 | 36.5 | 1755.1 | 127.2 | x1.01 (1.01-1.03) |
| Mamba-3 MIMO R=4 | 3 | 1669.7 (1661.1-1673.0) | 1.14 | 41.2 | 36.1 | 1827.6 | 145.1 | x1.06 (1.05-1.08) |
| Mamba-2 | 4 | 1403.0 (1354.4-1417.2) | 0.97 | 38.7 | 39.8 | 1520.9 | 86.1 | x1.01 (0.99-1.05) |
| Mamba-3 SISO | 4 | 1393.2 (1331.2-1403.8) | 0.99 | 40.2 | 40.7 | 1543.6 | 88.8 | 1 |
| Mamba-3 MIMO R=2 | 4 | 1424.3 (1401.7-1441.6) | 1.04 | 42.3 | 40.7 | 1576.2 | 95.5 | x1.02 (1.02-1.05) |
| Mamba-3 MIMO R=4 | 4 | 1464.3 (1447.8-1503.5) | 1.14 | 46.9 | 41.2 | 1641.3 | 109.0 | x1.07 (1.03-1.09) |

## mamba3-mimo-1.5b shape: 24 layers x 2 MiB = 48 MiB of state

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 127.7 (118.1-130.9) | 0.62 | 20.6 | 33.1 | 172.3 | 15.6 | x0.99 (0.94-1.04) |
| Mamba-3 SISO | 1 | 129.5 (116.0-136.7) | 0.84 | 28.6 | 34.0 | 179.6 | 22.0 | 1 |
| Mamba-3 MIMO R=2 | 1 | 132.7 (124.1-139.0) | 1.51 | 52.0 | 34.3 | 185.6 | 40.8 | x1.05 (1.00-1.08) |
| Mamba-3 MIMO R=4 | 1 | 160.1 (154.5-163.3) | 2.74 | 82.9 | 30.3 | 197.6 | 78.6 | x1.21 (1.19-1.33) |
| Mamba-2 | 2 | 90.8 (88.4-100.5) | 0.62 | 29.0 | 46.6 | 152.6 | 8.0 | x0.96 (0.93-1.02) |
| Mamba-3 SISO | 2 | 94.7 (89.4-98.9) | 0.84 | 39.2 | 46.5 | 159.0 | 11.2 | 1 |
| Mamba-3 MIMO R=2 | 2 | 97.5 (89.2-105.1) | 1.51 | 70.8 | 46.7 | 164.4 | 20.9 | x1.01 (1.00-1.06) |
| Mamba-3 MIMO R=4 | 2 | 105.1 (98.6-113.6) | 2.74 | 126.2 | 46.1 | 175.0 | 40.1 | x1.10 (1.07-1.15) |
| Mamba-2 | 3 | 85.0 (83.8-119.7) | 0.62 | 30.9 | 49.7 | 128.2 | 5.6 | x0.99 (0.94-1.12) |
| Mamba-3 SISO | 3 | 88.0 (83.5-106.9) | 0.84 | 42.2 | 50.1 | 133.6 | 7.8 | 1 |
| Mamba-3 MIMO R=2 | 3 | 95.0 (86.5-97.6) | 1.51 | 72.6 | 47.9 | 138.1 | 14.6 | x1.02 (0.91-1.15) |
| Mamba-3 MIMO R=4 | 3 | 103.3 (94.9-128.4) | 2.74 | 128.5 | 47.0 | 147.0 | 28.0 | x1.17 (1.01-1.37) |
| Mamba-2 | 4 | 75.1 (72.5-78.5) | 0.62 | 35.0 | 56.3 | 115.1 | 4.2 | x0.91 (0.84-0.95) |
| Mamba-3 SISO | 4 | 82.4 (77.0-93.4) | 0.84 | 45.0 | 53.5 | 120.0 | 5.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 82.1 (75.5-88.8) | 1.51 | 84.1 | 55.5 | 124.0 | 10.9 | x1.03 (0.81-1.08) |
| Mamba-3 MIMO R=4 | 4 | 93.9 (90.0-98.0) | 2.74 | 141.4 | 51.7 | 132.0 | 21.0 | x1.14 (0.97-1.24) |

## mamba3-mimo-444m shape: 24 layers x 1 MiB = 24 MiB of state

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 28.0 (27.6-28.2) | 0.62 | 46.9 | 75.4 | 86.2 | 7.8 | x0.88 (0.86-0.89) |
| Mamba-3 SISO | 1 | 31.5 (31.4-32.4) | 0.84 | 58.8 | 69.9 | 89.8 | 11.0 | 1 |
| Mamba-3 MIMO R=2 | 1 | 39.1 (38.8-39.5) | 1.51 | 88.1 | 58.2 | 92.8 | 20.4 | x1.24 (1.22-1.26) |
| Mamba-3 MIMO R=4 | 1 | 63.2 (62.1-64.8) | 2.74 | 104.9 | 38.3 | 98.8 | 39.3 | x2.00 (1.97-2.06) |
| Mamba-2 | 2 | 15.4 (15.3-15.9) | 0.62 | 85.5 | 137.6 | 76.3 | 4.0 | x0.91 (0.90-0.93) |
| Mamba-3 SISO | 2 | 17.0 (16.9-17.1) | 0.84 | 109.2 | 129.6 | 79.5 | 5.6 | 1 |
| Mamba-3 MIMO R=2 | 2 | 21.1 (20.9-21.3) | 1.51 | 163.2 | 107.8 | 82.2 | 10.4 | x1.24 (1.23-1.25) |
| Mamba-3 MIMO R=4 | 2 | 33.9 (33.8-34.4) | 2.74 | 195.6 | 71.5 | 87.5 | 20.1 | x2.00 (1.98-2.03) |
| Mamba-2 | 3 | 11.0 (10.9-11.3) | 0.62 | 119.4 | 192.0 | 64.1 | 2.8 | x0.90 (0.88-0.93) |
| Mamba-3 SISO | 3 | 12.3 (11.9-12.6) | 0.84 | 151.2 | 179.5 | 66.8 | 3.9 | 1 |
| Mamba-3 MIMO R=2 | 3 | 15.5 (15.4-16.8) | 1.51 | 221.9 | 146.6 | 69.0 | 7.3 | x1.29 (1.27-1.33) |
| Mamba-3 MIMO R=4 | 3 | 25.4 (25.0-25.7) | 2.74 | 261.5 | 95.6 | 73.5 | 14.0 | x2.07 (2.02-2.11) |
| Mamba-2 | 4 | 8.6 (8.5-8.6) | 0.62 | 153.1 | 246.2 | 57.6 | 2.1 | x0.90 (0.83-0.91) |
| Mamba-3 SISO | 4 | 9.5 (9.4-10.3) | 0.84 | 195.5 | 232.2 | 60.0 | 2.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 12.1 (11.9-12.5) | 1.51 | 285.2 | 188.3 | 62.0 | 5.5 | x1.28 (1.17-1.32) |
| Mamba-3 MIMO R=4 | 4 | 19.7 (19.2-20.7) | 2.74 | 336.9 | 123.1 | 66.0 | 10.5 | x2.08 (1.87-2.18) |

## Ablations (state update, DRAM-resident): time with the variant / time of the default kernel

| variant | threads | ratio (median, range) |
|---|---:|---:|
| m2:pf0 | 1 | 1.06 (1.04-1.20) |
| m2:pf0 | 2 | 1.03 (1.02-1.04) |
| m2:pf0 | 3 | 1.04 (1.02-1.07) |
| m2:pf0 | 4 | 1.03 (1.03-1.05) |
| siso:pf0 | 1 | 1.13 (1.11-1.22) |
| siso:pf0 | 2 | 1.04 (1.01-1.07) |
| siso:pf0 | 3 | 1.08 (1.04-1.09) |
| siso:pf0 | 4 | 1.04 (1.02-1.07) |
| mimo4:pf0 | 1 | 1.28 (1.23-1.51) |
| mimo4:pf0 | 2 | 1.09 (1.07-1.13) |
| mimo4:pf0 | 3 | 1.14 (1.11-1.20) |
| mimo4:pf0 | 4 | 1.11 (1.10-1.25) |
| mimo4:unpacked | 1 | 1.14 (1.13-1.16) |
| mimo4:unpacked | 2 | 1.03 (1.01-1.04) |
| mimo4:unpacked | 3 | 1.02 (1.00-1.07) |
| mimo4:unpacked | 4 | 1.03 (1.02-1.23) |

## STREAM (this machine, Project 1 source and size)

| threads | Copy GB/s | Triad GB/s |
|---:|---:|---:|
| 1 | 33.7 | 24.5 |
| 2 | 35.1 | 27.7 |
| 3 | 36.4 | 33.0 |
| 4 | 36.9 | 36.7 |

## FMA peak (registers only), GFLOP/s, measured before and after each benchmark

| file | 1 thr | 2 thr | 3 thr | 4 thr |
|---|---:|---:|---:|---:|
| bench_cache_fma_peak_after | 166 | 328 | 464 | 618 |
| bench_cache_fma_peak_before | 165 | 330 | 466 | 623 |
| bench_dram_fma_peak_after | 164 | 327 | 470 | 625 |
| bench_dram_fma_peak_before | 162 | 324 | 465 | 622 |
| bench_layer_fma_peak_after | 165 | 331 | 468 | 627 |
| bench_layer_fma_peak_before | 167 | 330 | 470 | 628 |
| bench_model1p5b_fma_peak_after | 158 | 328 | 473 | 631 |
| bench_model1p5b_fma_peak_before | 160 | 324 | 414 | 616 |
| bench_model444m_fma_peak_after | 168 | 328 | 472 | 630 |
| bench_model444m_fma_peak_before | 169 | 324 | 474 | 630 |

## Correctness

```
crosscheck SISO: our Mamba3.step port (rotary_ref + fused_ref_v2) vs official mamba3_siso_step_ref, 64 steps, float64: max rel. diff output 4.4e-16, final state 2.5e-15 -> PASS
RESULT official Mamba3.step SISO [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (1.3 ms/step in PyTorch)
RESULT official Mamba3.step SISO [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 2.5e-07 (t=861), final ssm state 7.0e-06  (yardstick for float32 kernels)  (1.2 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (1.6 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 2.3e-07 (t=416), final ssm state 9.9e-06  (yardstick for float32 kernels)  (1.4 ms/step in PyTorch)
RESULT official Mamba2.step [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (1.0 ms/step in PyTorch)
RESULT mamba3-siso        impl=scalar         steps=1000 threads=4  worst step rel.err=1.08e-06 (t=213)  mean=5.28e-07  mixer-y=1.19e-06  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=7.21e-06  state[ssm]=6.22e-06  state[v (prev x)]=2.34e-07  tol=1e-05/1e-04  PASS  (0.252 ms/step)
RESULT mamba3-siso        impl=avx2           steps=1000 threads=4  worst step rel.err=4.36e-07 (t=579)  mean=2.51e-07  mixer-y=9.53e-07  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=5.00e-06  state[ssm]=4.54e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.040 ms/step)
RESULT mamba3-siso        impl=avx2-unpacked  steps=1000 threads=4  worst step rel.err=4.36e-07 (t=579)  mean=2.51e-07  mixer-y=9.53e-07  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=5.00e-06  state[ssm]=4.54e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.039 ms/step)
RESULT mamba3-mimo R=4    impl=scalar         steps=1000 threads=4  worst step rel.err=9.71e-07 (t=17)  mean=5.49e-07  mixer-y=1.36e-06  state[angle (abs, mod 2pi)]=1.12e-05  state[k (prev rotated B)]=8.62e-06  state[ssm]=8.34e-06  state[v (prev x)]=2.34e-07  tol=1e-05/1e-04  PASS  (0.332 ms/step)
RESULT mamba3-mimo R=4    impl=avx2           steps=1000 threads=4  worst step rel.err=4.91e-07 (t=693)  mean=2.58e-07  mixer-y=6.93e-07  state[angle (abs, mod 2pi)]=1.21e-05  state[k (prev rotated B)]=9.51e-06  state[ssm]=7.16e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.056 ms/step)
RESULT mamba3-mimo R=4    impl=avx2-unpacked  steps=1000 threads=4  worst step rel.err=4.91e-07 (t=693)  mean=2.58e-07  mixer-y=6.93e-07  state[angle (abs, mod 2pi)]=1.21e-05  state[k (prev rotated B)]=9.51e-06  state[ssm]=7.16e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.059 ms/step)
RESULT mamba2             impl=scalar         steps=1000 threads=4  worst step rel.err=1.05e-06 (t=330)  mean=4.99e-07  mixer-y=1.14e-06  state[conv]=3.09e-07  state[ssm]=2.87e-07  tol=1e-05/1e-04  PASS  (0.245 ms/step)
RESULT mamba2             impl=avx2           steps=1000 threads=4  worst step rel.err=4.58e-07 (t=404)  mean=2.35e-07  mixer-y=6.10e-07  state[conv]=1.16e-07  state[ssm]=1.70e-07  tol=1e-05/1e-04  PASS  (0.044 ms/step)
RESULT ggml-graph mamba3-siso R=1 threads=4 steps=1000: max rel.err vs official float64 trace 4.54e-07, vs direct C++ step 3.83e-07  PASS   time/step: ggml graph 0.068 ms, direct 0.043 ms
RESULT ggml-graph mamba3-mimo R=4 threads=4 steps=1000: max rel.err vs official float64 trace 4.62e-07, vs direct C++ step 4.55e-07  PASS   time/step: ggml graph 0.093 ms, direct 0.058 ms
```
