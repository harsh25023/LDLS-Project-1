# Bonus results: one decode step at equal state size (64 heads x 64 x 128 = 2 MiB fp32 per layer)

Machine: `laptop-i7-14700HX-wsl2`. Medians of 15 repetitions, cases timed round-robin. FLOP/byte from analytical counts (bench_step.cpp: flops_core / bytes_core, + projection weights in 'layer' mode). DRAM-bound = counted bytes / STREAM triad at that thread count (does not apply to the cache-resident rows, whose state comes from L2/L3); FMA-bound = counted FLOPs / register-only FMA peak.

## State update, 1 layer (state cache-resident)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 36.4 (36.0-37.4) | 0.62 | 72.2 | 116.1 | 166.0 | 15.2 | x0.82 (0.80-0.83) |
| Mamba-3 SISO | 1 | 44.5 (43.5-45.9) | 0.84 | 83.4 | 99.1 | 173.1 | 21.5 | 1 |
| Mamba-3 MIMO R=2 | 1 | 64.9 (64.0-65.3) | 1.51 | 106.2 | 70.1 | 178.9 | 39.9 | x1.46 (1.42-1.49) |
| Mamba-3 MIMO R=4 | 1 | 117.2 (116.0-118.5) | 2.74 | 113.3 | 41.4 | 190.5 | 76.7 | x2.63 (2.58-2.69) |
| Mamba-2 | 2 | 19.0 (18.8-19.2) | 0.62 | 138.7 | 223.1 | 148.8 | 7.7 | x0.81 (0.80-0.82) |
| Mamba-3 SISO | 2 | 23.4 (23.2-23.7) | 0.84 | 158.8 | 188.7 | 155.1 | 10.8 | 1 |
| Mamba-3 MIMO R=2 | 2 | 48.7 (48.3-52.8) | 1.51 | 141.7 | 93.5 | 160.3 | 20.1 | x2.08 (2.07-2.25) |
| Mamba-3 MIMO R=4 | 2 | 65.2 (64.2-74.4) | 2.74 | 203.5 | 74.4 | 170.7 | 38.7 | x2.78 (2.76-3.19) |
| Mamba-2 | 4 | 11.5 (11.1-15.2) | 0.62 | 228.0 | 366.7 | 112.3 | 4.1 | x0.79 (0.52-1.03) |
| Mamba-3 SISO | 4 | 14.9 (13.6-21.7) | 0.84 | 248.8 | 295.4 | 117.1 | 5.8 | 1 |
| Mamba-3 MIMO R=2 | 4 | 27.9 (27.3-36.0) | 1.51 | 247.6 | 163.5 | 121.0 | 10.7 | x1.95 (1.26-2.31) |
| Mamba-3 MIMO R=4 | 4 | 38.0 (37.1-59.9) | 2.74 | 349.1 | 127.6 | 128.8 | 20.6 | x2.54 (1.83-4.04) |
| Mamba-2 | 8 | 9.3 (7.7-12.1) | 0.62 | 282.0 | 453.5 | 110.0 | 2.2 | x0.88 (0.61-1.33) |
| Mamba-3 SISO | 8 | 9.6 (8.5-15.3) | 0.84 | 386.0 | 458.4 | 114.7 | 3.1 | 1 |
| Mamba-3 MIMO R=2 | 8 | 17.6 (16.1-20.4) | 1.51 | 392.4 | 259.1 | 118.5 | 5.7 | x1.89 (1.12-2.26) |
| Mamba-3 MIMO R=4 | 8 | 27.3 (22.1-37.9) | 2.74 | 485.3 | 177.3 | 126.2 | 11.0 | x2.77 (1.65-4.13) |

## State update, cycling layers (states in DRAM, as in decode)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 137.1 (135.3-138.9) | 0.62 | 19.2 | 30.8 | 166.0 | 15.2 | x0.98 (0.97-0.99) |
| Mamba-3 SISO | 1 | 140.2 (138.4-141.2) | 0.84 | 26.5 | 31.4 | 173.1 | 21.5 | 1 |
| Mamba-3 MIMO R=2 | 1 | 144.1 (143.2-156.4) | 1.51 | 47.9 | 31.6 | 178.9 | 39.9 | x1.03 (1.02-1.11) |
| Mamba-3 MIMO R=4 | 1 | 164.5 (162.4-169.5) | 2.74 | 80.7 | 29.5 | 190.5 | 76.7 | x1.18 (1.15-1.20) |
| Mamba-2 | 2 | 119.1 (114.6-127.6) | 0.62 | 22.1 | 35.5 | 148.8 | 7.7 | x1.00 (0.92-1.08) |
| Mamba-3 SISO | 2 | 118.2 (115.0-138.5) | 0.84 | 31.4 | 37.3 | 155.1 | 10.8 | 1 |
| Mamba-3 MIMO R=2 | 2 | 118.4 (116.9-136.4) | 1.51 | 58.2 | 38.5 | 160.3 | 20.1 | x1.00 (0.95-1.09) |
| Mamba-3 MIMO R=4 | 2 | 126.5 (120.7-137.8) | 2.74 | 104.9 | 38.3 | 170.7 | 38.7 | x1.07 (0.89-1.11) |
| Mamba-2 | 4 | 104.4 (100.3-110.1) | 0.62 | 25.2 | 40.5 | 112.3 | 4.1 | x0.98 (0.93-1.05) |
| Mamba-3 SISO | 4 | 105.3 (101.8-117.4) | 0.84 | 35.3 | 41.9 | 117.1 | 5.8 | 1 |
| Mamba-3 MIMO R=2 | 4 | 106.8 (103.2-122.2) | 1.51 | 64.6 | 42.7 | 121.0 | 10.7 | x1.01 (0.96-1.09) |
| Mamba-3 MIMO R=4 | 4 | 113.0 (107.4-130.3) | 2.74 | 117.4 | 42.9 | 128.8 | 20.6 | x1.08 (0.95-1.16) |
| Mamba-2 | 8 | 100.7 (98.9-103.5) | 0.62 | 26.1 | 42.0 | 110.0 | 2.2 | x0.97 (0.92-0.99) |
| Mamba-3 SISO | 8 | 103.6 (101.9-108.7) | 0.84 | 35.8 | 42.5 | 114.7 | 3.1 | 1 |
| Mamba-3 MIMO R=2 | 8 | 105.9 (102.1-112.0) | 1.51 | 65.1 | 43.0 | 118.5 | 5.7 | x1.02 (1.00-1.06) |
| Mamba-3 MIMO R=4 | 8 | 109.4 (106.8-113.9) | 2.74 | 121.4 | 44.3 | 126.2 | 11.0 | x1.05 (1.00-1.11) |

## Whole layer step (+ bf16 in/out projections)

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 2792.3 (2713.2-3736.0) | 0.97 | 19.4 | 20.0 | 2194.2 | 313.8 | x1.06 (0.94-1.17) |
| Mamba-3 SISO | 1 | 2633.1 (2539.0-3399.9) | 0.99 | 21.3 | 21.5 | 2227.0 | 323.8 | 1 |
| Mamba-3 MIMO R=2 | 1 | 2741.7 (2632.9-3227.2) | 1.04 | 22.0 | 21.1 | 2273.9 | 348.3 | x1.02 (0.86-1.12) |
| Mamba-3 MIMO R=4 | 1 | 2978.1 (2753.6-3278.6) | 1.14 | 23.1 | 20.2 | 2367.9 | 397.3 | x1.09 (0.91-1.21) |
| Mamba-2 | 2 | 1631.1 (1601.4-1744.1) | 0.97 | 33.3 | 34.3 | 1966.6 | 158.3 | x1.04 (0.94-1.11) |
| Mamba-3 SISO | 2 | 1575.8 (1544.8-1722.2) | 0.99 | 35.5 | 36.0 | 1996.0 | 163.4 | 1 |
| Mamba-3 MIMO R=2 | 2 | 1607.6 (1579.9-1683.5) | 1.04 | 37.5 | 36.0 | 2038.1 | 175.7 | x1.02 (0.94-1.06) |
| Mamba-3 MIMO R=4 | 2 | 1688.0 (1662.9-1808.2) | 1.14 | 40.7 | 35.7 | 2122.3 | 200.4 | x1.07 (0.97-1.15) |
| Mamba-2 | 4 | 1355.3 (1269.3-1397.5) | 0.97 | 40.0 | 41.2 | 1484.3 | 84.3 | x1.02 (0.94-1.07) |
| Mamba-3 SISO | 4 | 1334.9 (1249.4-1396.8) | 0.99 | 42.0 | 42.5 | 1506.5 | 87.0 | 1 |
| Mamba-3 MIMO R=2 | 4 | 1363.8 (1281.3-1394.8) | 1.04 | 44.2 | 42.5 | 1538.2 | 93.6 | x1.02 (0.98-1.10) |
| Mamba-3 MIMO R=4 | 4 | 1423.6 (1337.2-1471.9) | 1.14 | 48.3 | 42.4 | 1601.8 | 106.7 | x1.06 (0.99-1.15) |
| Mamba-2 | 8 | 1203.2 (1149.8-1311.0) | 0.97 | 45.1 | 46.4 | 1454.0 | 44.9 | x1.00 (0.96-1.11) |
| Mamba-3 SISO | 8 | 1193.2 (1136.1-1360.0) | 0.99 | 46.9 | 47.5 | 1475.7 | 46.3 | 1 |
| Mamba-3 MIMO R=2 | 8 | 1230.0 (1184.8-1308.6) | 1.04 | 49.0 | 47.1 | 1506.8 | 49.8 | x1.03 (0.95-1.11) |
| Mamba-3 MIMO R=4 | 8 | 1296.6 (1234.3-1372.9) | 1.14 | 53.0 | 46.5 | 1569.1 | 56.8 | x1.08 (1.01-1.17) |

## mamba3-mimo-1.5b shape: 24 layers x 2 MiB = 48 MiB of state

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 99.7 (92.1-104.8) | 0.62 | 26.4 | 42.4 | 166.0 | 15.2 | x0.95 (0.87-1.04) |
| Mamba-3 SISO | 1 | 106.1 (93.3-116.1) | 0.84 | 35.0 | 41.6 | 173.1 | 21.5 | 1 |
| Mamba-3 MIMO R=2 | 1 | 114.4 (109.5-125.5) | 1.51 | 60.3 | 39.8 | 178.9 | 39.9 | x1.11 (0.99-1.17) |
| Mamba-3 MIMO R=4 | 1 | 147.5 (144.6-151.7) | 2.74 | 90.0 | 32.9 | 190.5 | 76.7 | x1.38 (1.25-1.59) |
| Mamba-2 | 2 | 76.1 (69.5-93.8) | 0.62 | 34.5 | 55.5 | 148.8 | 7.7 | x0.98 (0.83-1.08) |
| Mamba-3 SISO | 2 | 78.1 (73.0-87.2) | 0.84 | 47.5 | 56.4 | 155.1 | 10.8 | 1 |
| Mamba-3 MIMO R=2 | 2 | 81.6 (77.2-86.4) | 1.51 | 84.5 | 55.8 | 160.3 | 20.1 | x1.06 (0.93-1.17) |
| Mamba-3 MIMO R=4 | 2 | 90.0 (85.7-99.9) | 2.74 | 147.5 | 53.9 | 170.7 | 38.7 | x1.17 (1.02-1.26) |
| Mamba-2 | 4 | 61.8 (59.9-67.3) | 0.62 | 42.6 | 68.4 | 112.3 | 4.1 | x0.97 (0.81-1.10) |
| Mamba-3 SISO | 4 | 65.3 (61.3-74.1) | 0.84 | 56.9 | 67.5 | 117.1 | 5.8 | 1 |
| Mamba-3 MIMO R=2 | 4 | 68.2 (63.2-80.5) | 1.51 | 101.1 | 66.8 | 121.0 | 10.7 | x1.04 (0.96-1.10) |
| Mamba-3 MIMO R=4 | 4 | 72.6 (68.5-88.9) | 2.74 | 182.7 | 66.8 | 128.8 | 20.6 | x1.12 (0.98-1.27) |
| Mamba-2 | 8 | 49.2 (45.8-54.5) | 0.62 | 53.5 | 86.0 | 110.0 | 2.2 | x0.91 (0.83-0.97) |
| Mamba-3 SISO | 8 | 53.8 (50.4-61.6) | 0.84 | 69.0 | 81.9 | 114.7 | 3.1 | 1 |
| Mamba-3 MIMO R=2 | 8 | 58.2 (53.0-62.0) | 1.51 | 118.5 | 78.2 | 118.5 | 5.7 | x1.05 (0.89-1.14) |
| Mamba-3 MIMO R=4 | 8 | 67.2 (62.1-72.2) | 2.74 | 197.4 | 72.1 | 126.2 | 11.0 | x1.23 (1.09-1.42) |

## mamba3-mimo-444m shape: 24 layers x 1 MiB = 24 MiB of state

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 27.3 (26.8-29.5) | 0.62 | 48.1 | 77.4 | 83.0 | 7.6 | x0.91 (0.88-0.94) |
| Mamba-3 SISO | 1 | 30.0 (29.4-31.7) | 0.84 | 61.9 | 73.5 | 86.5 | 10.7 | 1 |
| Mamba-3 MIMO R=2 | 1 | 38.0 (36.5-39.4) | 1.51 | 90.8 | 60.0 | 89.4 | 19.9 | x1.26 (1.19-1.30) |
| Mamba-3 MIMO R=4 | 1 | 62.8 (61.1-65.3) | 2.74 | 105.6 | 38.6 | 95.2 | 38.4 | x2.09 (1.99-2.17) |
| Mamba-2 | 2 | 14.8 (14.7-15.8) | 0.62 | 88.6 | 142.5 | 74.4 | 3.8 | x0.92 (0.89-0.96) |
| Mamba-3 SISO | 2 | 16.2 (16.0-16.8) | 0.84 | 114.6 | 136.2 | 77.6 | 5.4 | 1 |
| Mamba-3 MIMO R=2 | 2 | 26.3 (26.0-26.7) | 1.51 | 131.0 | 86.5 | 80.2 | 10.1 | x1.63 (1.54-1.66) |
| Mamba-3 MIMO R=4 | 2 | 35.5 (35.4-36.3) | 2.74 | 186.9 | 68.3 | 85.4 | 19.4 | x2.19 (2.11-2.25) |
| Mamba-2 | 4 | 8.9 (8.3-12.6) | 0.62 | 147.7 | 237.6 | 56.2 | 2.0 | x0.86 (0.63-1.09) |
| Mamba-3 SISO | 4 | 10.5 (9.5-14.1) | 0.84 | 176.0 | 209.0 | 58.5 | 2.9 | 1 |
| Mamba-3 MIMO R=2 | 4 | 15.9 (14.7-20.2) | 1.51 | 217.0 | 143.3 | 60.5 | 5.4 | x1.57 (1.12-1.92) |
| Mamba-3 MIMO R=4 | 4 | 25.0 (20.0-30.5) | 2.74 | 265.8 | 97.1 | 64.4 | 10.3 | x2.23 (1.80-3.21) |
| Mamba-2 | 8 | 7.5 (5.8-8.5) | 0.62 | 176.0 | 283.0 | 55.0 | 1.1 | x1.02 (0.69-1.31) |
| Mamba-3 SISO | 8 | 6.7 (6.1-9.4) | 0.84 | 275.0 | 326.5 | 57.3 | 1.5 | 1 |
| Mamba-3 MIMO R=2 | 8 | 9.8 (9.3-12.1) | 1.51 | 352.9 | 233.0 | 59.3 | 2.9 | x1.41 (1.03-1.85) |
| Mamba-3 MIMO R=4 | 8 | 13.6 (12.4-21.3) | 2.74 | 486.6 | 177.8 | 63.1 | 5.5 | x2.03 (1.51-3.15) |

## Whole token, 444M model shape: 24 x (mixer + gated MLP 1792) + tied head, bf16

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 1 | 46707.0 (41699.8-49959.4) | 0.98 | 18.7 | 19.1 | 35102.2 | 5056.9 | x1.01 (0.90-1.13) |
| Mamba-3 SISO | 1 | 46515.2 (43143.4-49091.1) | 0.99 | 19.2 | 19.4 | 35371.5 | 5159.2 | 1 |
| Mamba-3 MIMO R=4 | 1 | 48148.2 (45675.3-56225.2) | 1.11 | 21.7 | 19.6 | 37062.5 | 6040.8 | x1.05 (0.94-1.30) |
| Mamba-2 | 2 | 26569.9 (26285.4-28541.6) | 0.98 | 32.9 | 33.6 | 31461.0 | 2551.1 | x1.01 (0.92-1.05) |
| Mamba-3 SISO | 2 | 26343.3 (26145.7-29044.1) | 0.99 | 33.9 | 34.2 | 31702.4 | 2602.7 | 1 |
| Mamba-3 MIMO R=4 | 2 | 28027.5 (27622.1-30862.9) | 1.11 | 37.3 | 33.7 | 33217.9 | 3047.4 | x1.06 (0.96-1.13) |
| Mamba-2 | 4 | 23780.8 (23257.4-24334.4) | 0.98 | 36.8 | 37.6 | 23745.5 | 1358.5 | x1.01 (0.98-1.03) |
| Mamba-3 SISO | 4 | 23453.2 (22916.5-24126.2) | 0.99 | 38.0 | 38.4 | 23927.7 | 1386.0 | 1 |
| Mamba-3 MIMO R=4 | 4 | 24626.7 (24184.3-25608.7) | 1.11 | 42.4 | 38.3 | 25071.5 | 1622.8 | x1.05 (1.02-1.08) |
| Mamba-2 | 8 | 22227.9 (21931.6-22788.7) | 0.98 | 39.3 | 40.2 | 23260.5 | 723.5 | x1.00 (0.95-1.01) |
| Mamba-3 SISO | 8 | 22093.6 (21931.6-23891.0) | 0.99 | 40.4 | 40.8 | 23438.9 | 738.2 | 1 |
| Mamba-3 MIMO R=4 | 8 | 23389.9 (22756.9-24852.7) | 1.11 | 44.7 | 40.3 | 24559.4 | 864.3 | x1.06 (1.02-1.07) |

## Whole token, 1.5B model shape: 24 x (mixer + gated MLP 3824) + tied head, bf16

| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-3 SISO | 1 | 146793.0 (141035.0-161946.0) | 0.99 | 20.4 | 20.5 | 118368.3 | 17330.1 | 1 |
| Mamba-3 MIMO R=4 | 1 | 152953.0 (146916.0-168099.0) | 1.07 | 21.6 | 20.3 | 121750.1 | 19093.2 | x1.04 (1.01-1.14) |
| Mamba-3 SISO | 2 | 87282.1 (86694.1-97454.2) | 0.99 | 34.3 | 34.5 | 106089.8 | 8742.5 | 1 |
| Mamba-3 MIMO R=4 | 2 | 90228.8 (89532.4-100800.0) | 1.07 | 36.6 | 34.4 | 109120.8 | 9631.9 | x1.03 (0.92-1.16) |
| Mamba-3 SISO | 4 | 78744.6 (76524.6-82720.2) | 0.99 | 38.1 | 38.3 | 80072.3 | 4655.5 | 1 |
| Mamba-3 MIMO R=4 | 4 | 80908.2 (77626.1-84574.5) | 1.07 | 40.8 | 38.3 | 82359.9 | 5129.2 | x1.03 (0.96-1.10) |
| Mamba-3 SISO | 8 | 75315.4 (72515.5-80921.4) | 0.99 | 39.8 | 40.0 | 78436.7 | 2479.6 | 1 |
| Mamba-3 MIMO R=4 | 8 | 78487.8 (76039.0-87829.2) | 1.07 | 42.1 | 39.5 | 80677.6 | 2731.9 | x1.06 (0.99-1.09) |

## Ablations (state update, DRAM-resident): time with the variant / time of the default kernel

| variant | threads | ratio (median, range) |
|---|---:|---:|
| m2:pf0 | 1 | 1.07 (1.05-1.14) |
| m2:pf0 | 2 | 1.03 (0.97-1.14) |
| m2:pf0 | 4 | 1.02 (0.97-1.15) |
| m2:pf0 | 8 | 1.02 (1.00-1.10) |
| siso:pf0 | 1 | 1.15 (1.08-1.20) |
| siso:pf0 | 2 | 1.04 (0.99-1.13) |
| siso:pf0 | 4 | 1.04 (0.97-1.08) |
| siso:pf0 | 8 | 1.01 (0.97-1.15) |
| mimo4:pf0 | 1 | 1.29 (1.14-1.51) |
| mimo4:pf0 | 2 | 1.10 (1.03-1.21) |
| mimo4:pf0 | 4 | 1.07 (0.98-1.15) |
| mimo4:pf0 | 8 | 1.02 (0.99-1.08) |
| mimo4:unpacked | 1 | 1.18 (1.16-1.20) |
| mimo4:unpacked | 2 | 1.02 (0.96-1.12) |
| mimo4:unpacked | 4 | 1.05 (0.94-1.16) |
| mimo4:unpacked | 8 | 1.09 (0.99-1.23) |

## STREAM (this machine, Project 1 source and size)

| threads | Copy GB/s | Triad GB/s |
|---:|---:|---:|
| 1 | 34.5 | 25.5 |
| 2 | 35.6 | 28.4 |
| 4 | 37.4 | 37.6 |
| 8 | 38.2 | 38.4 |

## FMA peak (registers only), GFLOP/s, measured before and after each benchmark

| file | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---:|---:|---:|---:|
| bench_cache_fma_peak_after | 169 | 342 | 643 | 1189 |
| bench_cache_fma_peak_before | 170 | 333 | 558 | 1209 |
| bench_dram_fma_peak_after | 173 | 343 | 639 | 1110 |
| bench_dram_fma_peak_before | 172 | 340 | 628 | 1088 |
| bench_layer_fma_peak_after | 169 | 340 | 639 | 1205 |
| bench_layer_fma_peak_before | 170 | 342 | 605 | 1020 |
| bench_model1p5b_fma_peak_after | 169 | 336 | 638 | 1174 |
| bench_model1p5b_fma_peak_before | 168 | 341 | 483 | 1014 |
| bench_model444m_fma_peak_after | 169 | 341 | 580 | 1171 |
| bench_model444m_fma_peak_before | 173 | 343 | 644 | 1127 |

## Our Mamba-2 step vs llama.cpp's Mamba-2 operator (ggml SSM_SCAN), one decode token, 64 x 64 x 128

| state | threads | ggml SSM_SCAN µs/layer | ours µs/layer | ggml / ours (median, range) |
|---|---:|---:|---:|---:|
| cache-resident (1 layer) | 1 | 67.3 | 36.7 | x1.82 (1.75-1.94) |
| cache-resident (1 layer) | 2 | 26.7 | 17.8 | x1.49 (1.38-1.73) |
| cache-resident (1 layer) | 4 | 14.2 | 12.6 | x1.18 (0.81-1.67) |
| cache-resident (1 layer) | 8 | 9.0 | 8.8 | x1.18 (0.79-1.50) |
| DRAM (66 layers) | 1 | 208.2 | 135.8 | x1.53 (1.43-1.59) |
| DRAM (66 layers) | 2 | 172.3 | 110.8 | x1.56 (1.50-1.58) |
| DRAM (66 layers) | 4 | 149.8 | 104.4 | x1.47 (1.27-1.55) |
| DRAM (66 layers) | 8 | 137.8 | 101.8 | x1.35 (1.31-1.40) |

SSM_SCAN writes the new state to its output tensor (llama.cpp then copies it back to the cache with a separate op, not timed); our kernel updates the state in place.

## Correctness

```
crosscheck SISO: our Mamba3.step port (rotary_ref + fused_ref_v2) vs official mamba3_siso_step_ref, 64 steps, float64: max rel. diff output 3.8e-16, final state 2.5e-15 -> PASS
RESULT official Mamba3.step SISO [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (0.6 ms/step in PyTorch)
RESULT official Mamba3.step SISO [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 2.7e-07 (t=905), final ssm state 7.0e-06  (yardstick for float32 kernels)  (0.5 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (0.6 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 2.6e-07 (t=590), final ssm state 9.9e-06  (yardstick for float32 kernels)  (0.6 ms/step in PyTorch)
RESULT official Mamba2.step [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (0.3 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (2.3 ms/step in PyTorch)
RESULT official Mamba3.step MIMO R=4 [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 1.5e-05 (t=913), final ssm state 3.2e-04  (yardstick for float32 kernels)  (1.9 ms/step in PyTorch)
RESULT official Mamba3.step SISO [CPU, f64 states] steps=1000: worst step rel.diff vs float64 trace 0.0e+00 (t=0), final ssm state 0.0e+00  tol 1e-10  PASS  (0.7 ms/step in PyTorch)
RESULT official Mamba3.step SISO [CPU, as shipped] steps=1000: worst step rel.diff vs float64 trace 6.4e-06 (t=707), final ssm state 5.4e-04  (yardstick for float32 kernels)  (0.6 ms/step in PyTorch)
RESULT mamba2 mamba2                impl=scalar         steps=1000 threads=8  worst step rel.err=1.05e-06 (t=330)  mean=4.99e-07  mixer-y=1.14e-06  state[conv]=3.09e-07  state[ssm]=2.87e-07  tol=1e-05/1e-04  PASS  (0.130 ms/step)
RESULT mamba2 mamba2                impl=avx2           steps=1000 threads=8  worst step rel.err=4.58e-07 (t=404)  mean=2.35e-07  mixer-y=6.10e-07  state[conv]=1.16e-07  state[ssm]=1.70e-07  tol=1e-05/1e-04  PASS  (0.025 ms/step)
RESULT mamba3_mimo4 mamba3-mimo R=4 impl=scalar         steps=1000 threads=8  worst step rel.err=1.01e-06 (t=532)  mean=5.47e-07  mixer-y=1.36e-06  state[angle (abs, mod 2pi)]=1.17e-05  state[k (prev rotated B)]=9.00e-06  state[ssm]=7.94e-06  state[v (prev x)]=2.34e-07  tol=1e-05/1e-04  PASS  (0.188 ms/step)
RESULT mamba3_mimo4 mamba3-mimo R=4 impl=avx2           steps=1000 threads=8  worst step rel.err=4.80e-07 (t=307)  mean=2.59e-07  mixer-y=6.93e-07  state[angle (abs, mod 2pi)]=1.21e-05  state[k (prev rotated B)]=9.51e-06  state[ssm]=6.43e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.042 ms/step)
RESULT mamba3_mimo4 mamba3-mimo R=4 impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=4.80e-07 (t=307)  mean=2.59e-07  mixer-y=6.93e-07  state[angle (abs, mod 2pi)]=1.21e-05  state[k (prev rotated B)]=9.51e-06  state[ssm]=6.43e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.045 ms/step)
RESULT mamba3_siso mamba3-siso      impl=scalar         steps=1000 threads=8  worst step rel.err=1.18e-06 (t=213)  mean=5.30e-07  mixer-y=1.19e-06  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=6.78e-06  state[ssm]=7.31e-06  state[v (prev x)]=2.34e-07  tol=1e-05/1e-04  PASS  (0.098 ms/step)
RESULT mamba3_siso mamba3-siso      impl=avx2           steps=1000 threads=8  worst step rel.err=4.32e-07 (t=548)  mean=2.50e-07  mixer-y=1.02e-06  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=5.46e-06  state[ssm]=4.17e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.017 ms/step)
RESULT mamba3_siso mamba3-siso      impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=4.32e-07 (t=548)  mean=2.50e-07  mixer-y=1.02e-06  state[angle (abs, mod 2pi)]=1.60e-05  state[k (prev rotated B)]=5.46e-06  state[ssm]=4.17e-06  state[v (prev x)]=1.55e-07  tol=1e-05/1e-04  PASS  (0.018 ms/step)
RESULT real_mimo444m mamba3-mimo R=4 impl=scalar         steps=1000 threads=8  worst step rel.err=1.40e-06 (t=775)  mean=3.18e-07  mixer-y=9.76e-07  state[angle (abs, mod 2pi)]=2.90e-05  state[k (prev rotated B)]=1.35e-05  state[ssm]=5.54e-06  state[v (prev x)]=2.70e-07  tol=1e-05/1e-04  PASS  (0.539 ms/step)
RESULT real_mimo444m mamba3-mimo R=4 impl=avx2           steps=1000 threads=8  worst step rel.err=8.87e-07 (t=369)  mean=1.16e-07  mixer-y=4.37e-07  state[angle (abs, mod 2pi)]=2.25e-05  state[k (prev rotated B)]=8.83e-06  state[ssm]=6.95e-06  state[v (prev x)]=1.31e-07  tol=1e-05/1e-04  PASS  (0.132 ms/step)
RESULT real_mimo444m mamba3-mimo R=4 impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=8.87e-07 (t=369)  mean=1.16e-07  mixer-y=4.37e-07  state[angle (abs, mod 2pi)]=2.25e-05  state[k (prev rotated B)]=8.83e-06  state[ssm]=6.95e-06  state[v (prev x)]=1.31e-07  tol=1e-05/1e-04  PASS  (0.115 ms/step)
RESULT real_siso187m mamba3-siso    impl=scalar         steps=1000 threads=8  worst step rel.err=1.15e-06 (t=460)  mean=3.73e-07  mixer-y=2.79e-06  state[angle (abs, mod 2pi)]=3.59e-05  state[k (prev rotated B)]=7.56e-06  state[ssm]=6.88e-06  state[v (prev x)]=2.45e-07  tol=1e-05/1e-04  PASS  (0.215 ms/step)
RESULT real_siso187m mamba3-siso    impl=avx2           steps=1000 threads=8  worst step rel.err=7.76e-07 (t=984)  mean=1.83e-07  mixer-y=9.42e-07  state[angle (abs, mod 2pi)]=1.76e-05  state[k (prev rotated B)]=5.93e-06  state[ssm]=5.99e-06  state[v (prev x)]=8.71e-08  tol=1e-05/1e-04  PASS  (0.036 ms/step)
RESULT real_siso187m mamba3-siso    impl=avx2-unpacked  steps=1000 threads=8  worst step rel.err=7.76e-07 (t=984)  mean=1.83e-07  mixer-y=9.42e-07  state[angle (abs, mod 2pi)]=1.76e-05  state[k (prev rotated B)]=5.93e-06  state[ssm]=5.99e-06  state[v (prev x)]=8.71e-08  tol=1e-05/1e-04  PASS  (0.036 ms/step)
NEGATIVE test_step trace=mamba3_siso one NaN in out_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step trace=mamba3_siso one NaN in in_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step_avx2 trace=mamba3_siso one NaN in out_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step_avx2 trace=mamba3_siso one NaN in in_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step trace=mamba3_mimo4 one NaN in out_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step trace=mamba3_mimo4 one NaN in in_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step_avx2 trace=mamba3_mimo4 one NaN in out_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step_avx2 trace=mamba3_mimo4 one NaN in in_proj: exit 1, 3 FAIL, 0 PASS -> OK
NEGATIVE test_step trace=mamba2 one NaN in out_proj: exit 1, 2 FAIL, 0 PASS -> OK
NEGATIVE test_step trace=mamba2 one NaN in in_proj: exit 1, 2 FAIL, 0 PASS -> OK
NEGATIVE test_step_avx2 trace=mamba2 one NaN in out_proj: exit 1, 2 FAIL, 0 PASS -> OK
NEGATIVE test_step_avx2 trace=mamba2 one NaN in in_proj: exit 1, 2 FAIL, 0 PASS -> OK
RESULT ggml-graph [mamba3_mimo4] mamba3-mimo R=4 threads=8 steps=1000: max rel.err vs official float64 trace 4.57e-07, vs direct C++ step 4.01e-07  PASS   time/step: ggml graph 0.060 ms, direct 0.043 ms
RESULT ggml-graph [mamba3_siso] mamba3-siso R=1 threads=8 steps=1000: max rel.err vs official float64 trace 4.87e-07, vs direct C++ step 4.19e-07  PASS   time/step: ggml graph 0.038 ms, direct 0.027 ms
RESULT ggml-graph [real_mimo444m] mamba3-mimo R=4 threads=8 steps=1000: max rel.err vs official float64 trace 5.23e-07, vs direct C++ step 5.85e-07  PASS   time/step: ggml graph 0.434 ms, direct 0.437 ms
RESULT ggml-graph [real_siso187m] mamba3-siso R=1 threads=8 steps=1000: max rel.err vs official float64 trace 7.76e-07, vs direct C++ step 4.25e-07  PASS   time/step: ggml graph 0.070 ms, direct 0.054 ms
RESULT our Mamba-2 step vs ggml SSM_SCAN (one decode token, 64 x 64 x 128): max rel.err 3.61e-07  PASS
```
