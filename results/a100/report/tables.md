## Speed by load

| Setup | Workload | In flight | Mean in flight | Output tokens/s | Speedup | Paired latency speedup (95 % CI) | TTFT p50 | TTFT p95 | Latency p50 | Latency p95 | Time per output token p50 | Failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16-none | mtbench | 1 | 1.0 | 76 | 1.00 | – | 30 ms | 36 ms | 4.50 s | 6.75 s | 13 ms | 0 |
| bf16-none | mtbench | 8 | 7.5 | 554 | 1.00 | – | 42 ms | 57 ms | 4.40 s | 6.89 s | 13 ms | 0 |
| bf16-none | mtbench | 32 | 28.4 | 1,891 | 1.00 | – | 50 ms | 190 ms | 5.20 s | 7.77 s | 15 ms | 0 |
| bf16-none | mtbench | 128 | 106.5 | 4,722 | 1.00 | – | 95 ms | 728 ms | 7.78 s | 12.07 s | 22 ms | 0 |
| bf16-none-repeat | mtbench | 8 | 7.5 | 554 | 1.00 | 1.0001 (1.0001 to 1.0002) | 42 ms | 57 ms | 4.40 s | 6.89 s | 13 ms | 0 |
| bf16-ngram-k3 | mtbench | 1 | 1.0 | 91 | 1.19 | 1.16 (1.14 to 1.20) | 31 ms | 36 ms | 3.42 s | 6.05 s | 11 ms | 0 |
| bf16-ngram-k3 | mtbench | 8 | 7.4 | 602 | 1.09 | 1.08 (1.05 to 1.11) | 45 ms | 56 ms | 3.83 s | 6.64 s | 12 ms | 0 |
| bf16-ngram-k3 | mtbench | 32 | 28.5 | 1,782 | 0.94 | 0.93 (0.91 to 0.94) | 60 ms | 194 ms | 5.00 s | 8.80 s | 16 ms | 0 |
| bf16-ngram-k3 | mtbench | 128 | 111.7 | 2,593 | 0.55 | 0.52 (0.51 to 0.53) | 178 ms | 738 ms | 13.55 s | 24.78 s | 45 ms | 0 |
| bf16-draft_model-k3 | mtbench | 1 | 1.0 | 47 | 0.62 | 0.63 (0.59 to 0.67) | 130 ms | 134 ms | 6.55 s | 12.54 s | 20 ms | 0 |
| bf16-draft_model-k3 | mtbench | 8 | 7.4 | 325 | 0.59 | 0.60 (0.57 to 0.62) | 190 ms | 210 ms | 7.16 s | 13.30 s | 22 ms | 0 |
| bf16-draft_model-k3 | mtbench | 32 | 27.7 | 1,174 | 0.62 | 0.65 (0.62 to 0.67) | 204 ms | 318 ms | 7.21 s | 13.63 s | 22 ms | 0 |
| bf16-draft_model-k3 | mtbench | 128 | 98.4 | 3,245 | 0.69 | 0.76 (0.75 to 0.78) | 282 ms | 946 ms | 9.42 s | 17.72 s | 28 ms | 0 |
| bf16-eagle3-k1 | mtbench | 1 | 1.0 | 123 | 1.62 | 1.62 (1.59 to 1.63) | 33 ms | 37 ms | 2.58 s | 4.37 s | 8 ms | 0 |
| bf16-eagle3-k1 | mtbench | 128 | 109.5 | 5,011 | 1.06 | 1.03 (1.02 to 1.04) | 130 ms | 749 ms | 7.31 s | 12.17 s | 22 ms | 0 |
| bf16-eagle3-k3 | mtbench | 1 | 1.0 | 154 | 2.03 | 2.04 (1.97 to 2.09) | 35 ms | 39 ms | 2.09 s | 3.68 s | 6 ms | 0 |
| bf16-eagle3-k3 | mtbench | 8 | 7.4 | 1,027 | 1.86 | 1.86 (1.81 to 1.92) | 50 ms | 61 ms | 2.33 s | 3.99 s | 7 ms | 0 |
| bf16-eagle3-k3 | mtbench | 32 | 28.5 | 3,007 | 1.59 | 1.60 (1.57 to 1.62) | 69 ms | 194 ms | 3.16 s | 5.24 s | 9 ms | 0 |
| bf16-eagle3-k3 | mtbench | 128 | 111.5 | 4,424 | 0.94 | 0.90 (0.88 to 0.91) | 204 ms | 739 ms | 7.81 s | 14.74 s | 25 ms | 0 |
| bf16-eagle3-k5 | mtbench | 1 | 1.0 | 151 | 1.99 | 2.01 (1.93 to 2.07) | 36 ms | 42 ms | 2.18 s | 3.85 s | 6 ms | 0 |
| bf16-eagle3-k5 | mtbench | 128 | 112.2 | 3,529 | 0.75 | 0.71 (0.69 to 0.72) | 264 ms | 772 ms | 9.96 s | 19.02 s | 32 ms | 0 |
| fp8-none | mtbench | 1 | 1.0 | 118 | 1.00 | – | 24 ms | 41 ms | 2.89 s | 4.35 s | 8 ms | 0 |
| fp8-none | mtbench | 8 | 7.4 | 821 | 1.00 | – | 35 ms | 65 ms | 3.10 s | 4.63 s | 9 ms | 0 |
| fp8-none | mtbench | 32 | 28.8 | 2,607 | 1.00 | – | 45 ms | 238 ms | 3.86 s | 5.84 s | 11 ms | 0 |
| fp8-none | mtbench | 128 | 111.5 | 4,599 | 1.00 | – | 115 ms | 977 ms | 8.26 s | 13.17 s | 24 ms | 0 |
| fp8-ngram-k3 | mtbench | 1 | 1.0 | 139 | 1.18 | 1.15 (1.12 to 1.19) | 25 ms | 41 ms | 2.27 s | 3.99 s | 7 ms | 0 |
| fp8-ngram-k3 | mtbench | 8 | 7.5 | 882 | 1.07 | 1.04 (1.01 to 1.06) | 37 ms | 68 ms | 2.97 s | 4.62 s | 9 ms | 0 |
| fp8-ngram-k3 | mtbench | 32 | 29.1 | 1,708 | 0.65 | 0.64 (0.62 to 0.65) | 72 ms | 244 ms | 5.80 s | 9.46 s | 17 ms | 0 |
| fp8-ngram-k3 | mtbench | 128 | 114.3 | 2,095 | 0.46 | 0.44 (0.43 to 0.45) | 223 ms | 1,007 ms | 17.11 s | 31.65 s | 58 ms | 0 |
| fp8-draft_model-k3 | mtbench | 1 | 1.0 | 46 | 0.39 | 0.40 (0.38 to 0.42) | 130 ms | 136 ms | 6.87 s | 13.11 s | 21 ms | 0 |
| fp8-draft_model-k3 | mtbench | 8 | 7.4 | 321 | 0.39 | 0.40 (0.37 to 0.42) | 193 ms | 211 ms | 7.35 s | 13.45 s | 22 ms | 0 |
| fp8-draft_model-k3 | mtbench | 32 | 27.5 | 1,169 | 0.45 | 0.49 (0.46 to 0.50) | 199 ms | 408 ms | 7.74 s | 13.92 s | 22 ms | 0 |
| fp8-draft_model-k3 | mtbench | 128 | 101.8 | 2,927 | 0.64 | 0.71 (0.70 to 0.74) | 302 ms | 1,247 ms | 11.35 s | 20.76 s | 32 ms | 0 |
| fp8-eagle3-k3 | mtbench | 1 | 1.0 | 221 | 1.88 | 1.86 (1.83 to 1.92) | 29 ms | 43 ms | 1.44 s | 2.66 s | 4 ms | 0 |
| fp8-eagle3-k3 | mtbench | 8 | 7.5 | 1,414 | 1.72 | 1.69 (1.65 to 1.74) | 44 ms | 67 ms | 1.76 s | 2.97 s | 5 ms | 0 |
| fp8-eagle3-k3 | mtbench | 32 | 29.0 | 2,862 | 1.10 | 1.09 (1.07 to 1.12) | 83 ms | 250 ms | 3.46 s | 5.64 s | 10 ms | 0 |
| fp8-eagle3-k3 | mtbench | 128 | 113.3 | 3,626 | 0.79 | 0.79 (0.78 to 0.80) | 241 ms | 1,029 ms | 10.07 s | 18.44 s | 31 ms | 0 |
| bf16-none | spider | 1 | 1.0 | 70 | 1.00 | – | 42 ms | 82 ms | 0.35 s | 0.86 s | 13 ms | 0 |
| bf16-none | spider | 8 | 8.0 | 406 | 1.00 | – | 65 ms | 147 ms | 0.49 s | 1.20 s | 17 ms | 0 |
| bf16-none | spider | 32 | 31.5 | 772 | 1.00 | – | 123 ms | 402 ms | 1.01 s | 2.77 s | 33 ms | 0 |
| bf16-none | spider | 128 | 122.7 | 911 | 1.00 | – | 380 ms | 1,654 ms | 3.33 s | 8.76 s | 113 ms | 0 |
| bf16-none-repeat | spider | 1 | 1.0 | 70 | 1.00 | 1.001 (1.001 to 1.002) | 42 ms | 82 ms | 0.35 s | 0.86 s | 13 ms | 0 |
| bf16-none-repeat | spider | 128 | 122.8 | 914 | 1.00 | 1.002 (1.002 to 1.003) | 380 ms | 1,645 ms | 3.31 s | 8.73 s | 113 ms | 0 |
| bf16-ngram-k3 | spider | 1 | 1.0 | 76 | 1.09 | 1.05 (1.04 to 1.06) | 42 ms | 83 ms | 0.32 s | 0.77 s | 12 ms | 0 |
| bf16-ngram-k3 | spider | 8 | 8.0 | 408 | 1.01 | 0.99 (0.98 to 0.99) | 67 ms | 158 ms | 0.49 s | 1.16 s | 17 ms | 0 |
| bf16-ngram-k3 | spider | 32 | 31.7 | 705 | 0.91 | 0.89 (0.88 to 0.89) | 144 ms | 415 ms | 1.12 s | 3.00 s | 37 ms | 0 |
| bf16-ngram-k3 | spider | 128 | 123.7 | 790 | 0.87 | 0.84 (0.83 to 0.84) | 465 ms | 1,665 ms | 4.08 s | 9.71 s | 135 ms | 0 |
| bf16-draft_model-k3 | spider | 1 | 1.0 | 46 | 0.66 | 0.65 (0.64 to 0.65) | 129 ms | 146 ms | 0.53 s | 1.21 s | 18 ms | 0 |
| bf16-draft_model-k3 | spider | 8 | 8.0 | 282 | 0.69 | 0.65 (0.65 to 0.67) | 214 ms | 282 ms | 0.73 s | 1.55 s | 21 ms | 0 |
| bf16-draft_model-k3 | spider | 32 | 31.4 | 698 | 0.90 | 0.87 (0.86 to 0.88) | 309 ms | 751 ms | 1.14 s | 2.72 s | 30 ms | 0 |
| bf16-draft_model-k3 | spider | 128 | 120.6 | 852 | 0.93 | 0.92 (0.91 to 0.94) | 1,045 ms | 2,794 ms | 3.88 s | 8.39 s | 92 ms | 0 |
| bf16-eagle3-k1 | spider | 1 | 1.0 | 100 | 1.43 | 1.41 (1.40 to 1.42) | 43 ms | 83 ms | 0.25 s | 0.60 s | 9 ms | 0 |
| bf16-eagle3-k1 | spider | 32 | 31.6 | 818 | 1.06 | 1.05 (1.05 to 1.06) | 166 ms | 439 ms | 0.96 s | 2.50 s | 29 ms | 0 |
| bf16-eagle3-k1 | spider | 128 | 124.2 | 926 | 1.02 | 0.9959 (0.9915 to 0.9997) | 558 ms | 1,703 ms | 3.43 s | 8.59 s | 107 ms | 0 |
| bf16-eagle3-k3 | spider | 1 | 1.0 | 115 | 1.65 | 1.61 (1.59 to 1.63) | 44 ms | 85 ms | 0.22 s | 0.49 s | 7 ms | 0 |
| bf16-eagle3-k3 | spider | 8 | 8.0 | 532 | 1.31 | 1.29 (1.28 to 1.31) | 82 ms | 197 ms | 0.38 s | 0.87 s | 12 ms | 0 |
| bf16-eagle3-k3 | spider | 32 | 31.6 | 811 | 1.05 | 1.03 (1.01 to 1.04) | 203 ms | 576 ms | 1.00 s | 2.39 s | 30 ms | 0 |
| bf16-eagle3-k3 | spider | 128 | 124.9 | 911 | 1.00 | 0.95 (0.94 to 0.97) | 657 ms | 2,235 ms | 3.55 s | 8.05 s | 109 ms | 0 |
| bf16-eagle3-k5 | spider | 1 | 1.0 | 111 | 1.59 | 1.54 (1.52 to 1.55) | 45 ms | 86 ms | 0.23 s | 0.50 s | 8 ms | 0 |
| bf16-eagle3-k5 | spider | 32 | 31.7 | 771 | 1.00 | 0.96 (0.95 to 0.98) | 226 ms | 578 ms | 1.05 s | 2.50 s | 31 ms | 0 |
| bf16-eagle3-k5 | spider | 128 | 125.0 | 864 | 0.95 | 0.89 (0.88 to 0.90) | 700 ms | 2,135 ms | 3.76 s | 8.33 s | 115 ms | 0 |
| bf16-none-batchinv | spider | 8 | 7.9 | 208 | 1.00 | – | 114 ms | 198 ms | 0.94 s | 2.32 s | 34 ms | 0 |
| bf16-none-batchinv | spider | 128 | 117.6 | 735 | 1.00 | – | 444 ms | 1,960 ms | 4.03 s | 10.23 s | 135 ms | 0 |
| bf16-eagle3-k3-batchinv | spider | 8 | 7.9 | 326 | 1.56 | 1.53 (1.50 to 1.55) | 129 ms | 236 ms | 0.62 s | 1.39 s | 20 ms | 0 |
| bf16-eagle3-k3-batchinv | spider | 128 | 123.1 | 755 | 1.03 | 0.96 (0.95 to 0.98) | 767 ms | 2,645 ms | 4.21 s | 9.59 s | 130 ms | 0 |
| fp8-none | spider | 1 | 1.0 | 100 | 1.00 | – | 45 ms | 99 ms | 0.25 s | 0.59 s | 8 ms | 0 |
| fp8-none | spider | 8 | 8.0 | 424 | 1.00 | – | 72 ms | 175 ms | 0.46 s | 1.17 s | 15 ms | 0 |
| fp8-none | spider | 32 | 31.7 | 630 | 1.00 | – | 160 ms | 649 ms | 1.24 s | 3.48 s | 39 ms | 0 |
| fp8-none | spider | 128 | 125.2 | 686 | 1.00 | – | 529 ms | 2,363 ms | 4.65 s | 11.92 s | 149 ms | 0 |
| fp8-none-repeat | spider | 128 | 125.2 | 693 | 1.01 | 1.01 (1.01 to 1.01) | 524 ms | 2,331 ms | 4.57 s | 11.80 s | 148 ms | 0 |
| fp8-ngram-k3 | spider | 1 | 1.0 | 108 | 1.08 | 1.04 (1.03 to 1.05) | 45 ms | 100 ms | 0.24 s | 0.54 s | 8 ms | 0 |
| fp8-ngram-k3 | spider | 8 | 8.0 | 418 | 0.98 | 0.97 (0.96 to 0.98) | 76 ms | 203 ms | 0.48 s | 1.18 s | 16 ms | 0 |
| fp8-ngram-k3 | spider | 32 | 31.8 | 549 | 0.87 | 0.85 (0.84 to 0.85) | 193 ms | 581 ms | 1.43 s | 3.85 s | 48 ms | 0 |
| fp8-ngram-k3 | spider | 128 | 125.2 | 584 | 0.85 | 0.83 (0.82 to 0.84) | 656 ms | 2,367 ms | 5.60 s | 13.44 s | 182 ms | 0 |
| fp8-draft_model-k3 | spider | 1 | 1.0 | 46 | 0.45 | 0.45 (0.45 to 0.45) | 128 ms | 153 ms | 0.55 s | 1.25 s | 18 ms | 0 |
| fp8-draft_model-k3 | spider | 8 | 8.0 | 269 | 0.63 | 0.60 (0.59 to 0.60) | 219 ms | 359 ms | 0.76 s | 1.70 s | 22 ms | 0 |
| fp8-draft_model-k3 | spider | 32 | 31.4 | 567 | 0.90 | 0.89 (0.88 to 0.90) | 384 ms | 1,050 ms | 1.38 s | 3.54 s | 36 ms | 0 |
| fp8-draft_model-k3 | spider | 128 | 122.9 | 643 | 0.94 | 0.93 (0.92 to 0.94) | 1,339 ms | 3,971 ms | 5.23 s | 11.53 s | 122 ms | 0 |
| fp8-eagle3-k3 | spider | 1 | 1.0 | 148 | 1.48 | 1.43 (1.42 to 1.45) | 47 ms | 102 ms | 0.18 s | 0.38 s | 5 ms | 0 |
| fp8-eagle3-k3 | spider | 8 | 8.0 | 487 | 1.15 | 1.14 (1.12 to 1.16) | 101 ms | 263 ms | 0.40 s | 0.95 s | 12 ms | 0 |
| fp8-eagle3-k3 | spider | 32 | 31.8 | 620 | 0.98 | 0.97 (0.95 to 0.98) | 279 ms | 803 ms | 1.29 s | 3.18 s | 38 ms | 0 |
| fp8-eagle3-k3 | spider | 128 | 126.0 | 667 | 0.97 | 0.94 (0.93 to 0.95) | 897 ms | 3,048 ms | 4.93 s | 11.30 s | 148 ms | 0 |

## Where speculation stops paying

Each row is one cell (model, precision, drafter, draft length, workload), based on output-token throughput speedup (not paired per-request latency). Measured loads across the matrix are 1, 8, 32 and 128, though not every cell was measured at all of them (each row lists the loads measured for that cell). A crossover between a cell's measured loads is interpolated on a log scale for that cell only; cells with only two measured loads and no interior points are marked as two-endpoint log interpolations. The table does not report one crossover for the whole matrix. At the highest measured load, paired per-request latency is already below 1.0 (95 % CI entirely below 1.0) while output-token throughput stays above 1.0 for: bf16-eagle3-k1 on spider at load 128: 0.9959 (0.9915 to 0.9997); bf16-eagle3-k3-batchinv on spider at load 128: 0.96 (0.95 to 0.98).

| Setup | Workload | Speedup at each load | Crossover for this cell |
|---|---|---|---|
| bf16-draft_model-k3 | mtbench | 1: 0.62, 8: 0.59, 32: 0.62, 128: 0.69 | Qwen3-8B BF16, Qwen3-0.6B draft, 3 draft tokens, MT-Bench: never ahead |
| bf16-draft_model-k3 | spider | 1: 0.66, 8: 0.69, 32: 0.90, 128: 0.93 | Qwen3-8B BF16, Qwen3-0.6B draft, 3 draft tokens, Spider: never ahead |
| bf16-eagle3-k1 | mtbench | 1: 1.62, 128: 1.06 | Qwen3-8B BF16, EAGLE-3, 1 draft token, MT-Bench: still ahead at 128 |
| bf16-eagle3-k1 | spider | 1: 1.43, 32: 1.06, 128: 1.02 | Qwen3-8B BF16, EAGLE-3, 1 draft token, Spider: still ahead at 128 |
| bf16-eagle3-k3 | mtbench | 1: 2.03, 8: 1.86, 32: 1.59, 128: 0.94 | Qwen3-8B BF16, EAGLE-3, 3 draft tokens, MT-Bench: about 112 in flight |
| bf16-eagle3-k3 | spider | 1: 1.65, 8: 1.31, 32: 1.05, 128: 1.00 | Qwen3-8B BF16, EAGLE-3, 3 draft tokens, Spider: about 127 in flight |
| bf16-eagle3-k3-batchinv | spider | 8: 1.56, 128: 1.03 | Qwen3-8B BF16, EAGLE-3, 3 draft tokens, batch-invariant, Spider: still ahead at 128 |
| bf16-eagle3-k5 | mtbench | 1: 1.99, 128: 0.75 | Qwen3-8B BF16, EAGLE-3, 5 draft tokens, MT-Bench: about 48 in flight (two-endpoint log interpolation between 1 and 128) |
| bf16-eagle3-k5 | spider | 1: 1.59, 32: 1.00, 128: 0.95 | Qwen3-8B BF16, EAGLE-3, 5 draft tokens, Spider: about 32 in flight |
| bf16-ngram-k3 | mtbench | 1: 1.19, 8: 1.09, 32: 0.94, 128: 0.55 | Qwen3-8B BF16, n-gram, 3 draft tokens, MT-Bench: about 18 in flight |
| bf16-ngram-k3 | spider | 1: 1.09, 8: 1.01, 32: 0.91, 128: 0.87 | Qwen3-8B BF16, n-gram, 3 draft tokens, Spider: about 9 in flight |
| fp8-draft_model-k3 | mtbench | 1: 0.39, 8: 0.39, 32: 0.45, 128: 0.64 | Qwen3-8B FP8, Qwen3-0.6B draft, 3 draft tokens, MT-Bench: never ahead |
| fp8-draft_model-k3 | spider | 1: 0.45, 8: 0.63, 32: 0.90, 128: 0.94 | Qwen3-8B FP8, Qwen3-0.6B draft, 3 draft tokens, Spider: never ahead |
| fp8-eagle3-k3 | mtbench | 1: 1.88, 8: 1.72, 32: 1.10, 128: 0.79 | Qwen3-8B FP8, EAGLE-3, 3 draft tokens, MT-Bench: about 50 in flight |
| fp8-eagle3-k3 | spider | 1: 1.48, 8: 1.15, 32: 0.98, 128: 0.97 | Qwen3-8B FP8, EAGLE-3, 3 draft tokens, Spider: about 28 in flight |
| fp8-ngram-k3 | mtbench | 1: 1.18, 8: 1.07, 32: 0.65, 128: 0.46 | Qwen3-8B FP8, n-gram, 3 draft tokens, MT-Bench: about 10 in flight |
| fp8-ngram-k3 | spider | 1: 1.08, 8: 0.98, 32: 0.87, 128: 0.85 | Qwen3-8B FP8, n-gram, 3 draft tokens, Spider: about 6 in flight |

## Acceptance

From vLLM's counters over each run. Acceptance length counts the token the target adds itself. Tokens per step is measured by the client from streamed pieces and is only shown at load 1.

| Setup | Workload | In flight | Acceptance rate | Mean acceptance length | Per position | Tokens per step (client) |
|---|---|---|---|---|---|---|
| bf16-ngram-k3 | mtbench | 1 | 0.054 | 1.16 | 0.09, 0.05, 0.03 | 1.16 |
| bf16-ngram-k3 | mtbench | 8 | 0.052 | 1.16 | 0.08, 0.05, 0.03 |  |
| bf16-ngram-k3 | mtbench | 32 | 0.053 | 1.16 | 0.08, 0.05, 0.03 |  |
| bf16-ngram-k3 | mtbench | 128 | 0.052 | 1.16 | 0.08, 0.05, 0.03 |  |
| bf16-draft_model-k3 | mtbench | 1 | 0.567 | 2.70 | 0.72, 0.55, 0.43 | 2.70 |
| bf16-draft_model-k3 | mtbench | 8 | 0.564 | 2.69 | 0.72, 0.55, 0.42 |  |
| bf16-draft_model-k3 | mtbench | 32 | 0.563 | 2.69 | 0.72, 0.55, 0.42 |  |
| bf16-draft_model-k3 | mtbench | 128 | 0.559 | 2.68 | 0.72, 0.54, 0.42 |  |
| bf16-eagle3-k1 | mtbench | 1 | 0.671 | 1.67 | 0.67 | 1.67 |
| bf16-eagle3-k1 | mtbench | 128 | 0.673 | 1.67 | 0.67 |  |
| bf16-eagle3-k3 | mtbench | 1 | 0.434 | 2.30 | 0.65, 0.42, 0.23 | 2.29 |
| bf16-eagle3-k3 | mtbench | 8 | 0.436 | 2.31 | 0.65, 0.42, 0.23 |  |
| bf16-eagle3-k3 | mtbench | 32 | 0.433 | 2.30 | 0.65, 0.42, 0.23 |  |
| bf16-eagle3-k3 | mtbench | 128 | 0.433 | 2.30 | 0.65, 0.42, 0.23 |  |
| bf16-eagle3-k5 | mtbench | 1 | 0.292 | 2.46 | 0.65, 0.41, 0.22, 0.12, 0.07 | 2.45 |
| bf16-eagle3-k5 | mtbench | 128 | 0.293 | 2.46 | 0.65, 0.41, 0.22, 0.12, 0.07 |  |
| fp8-ngram-k3 | mtbench | 1 | 0.053 | 1.16 | 0.08, 0.05, 0.03 | 1.16 |
| fp8-ngram-k3 | mtbench | 8 | 0.054 | 1.16 | 0.09, 0.05, 0.03 |  |
| fp8-ngram-k3 | mtbench | 32 | 0.052 | 1.16 | 0.08, 0.05, 0.03 |  |
| fp8-ngram-k3 | mtbench | 128 | 0.055 | 1.16 | 0.09, 0.05, 0.03 |  |
| fp8-draft_model-k3 | mtbench | 1 | 0.562 | 2.69 | 0.72, 0.54, 0.42 | 2.68 |
| fp8-draft_model-k3 | mtbench | 8 | 0.566 | 2.70 | 0.73, 0.55, 0.42 |  |
| fp8-draft_model-k3 | mtbench | 32 | 0.567 | 2.70 | 0.73, 0.55, 0.42 |  |
| fp8-draft_model-k3 | mtbench | 128 | 0.565 | 2.70 | 0.73, 0.55, 0.42 |  |
| fp8-eagle3-k3 | mtbench | 1 | 0.435 | 2.30 | 0.66, 0.41, 0.23 | 2.30 |
| fp8-eagle3-k3 | mtbench | 8 | 0.438 | 2.31 | 0.66, 0.42, 0.24 |  |
| fp8-eagle3-k3 | mtbench | 32 | 0.438 | 2.31 | 0.66, 0.42, 0.23 |  |
| fp8-eagle3-k3 | mtbench | 128 | 0.437 | 2.31 | 0.66, 0.42, 0.24 |  |
| bf16-ngram-k3 | spider | 1 | 0.028 | 1.08 | 0.05, 0.02, 0.01 | 1.08 |
| bf16-ngram-k3 | spider | 8 | 0.028 | 1.08 | 0.05, 0.02, 0.01 |  |
| bf16-ngram-k3 | spider | 32 | 0.027 | 1.08 | 0.05, 0.02, 0.01 |  |
| bf16-ngram-k3 | spider | 128 | 0.027 | 1.08 | 0.05, 0.02, 0.01 |  |
| bf16-draft_model-k3 | spider | 1 | 0.738 | 3.22 | 0.85, 0.73, 0.63 | 3.12 |
| bf16-draft_model-k3 | spider | 8 | 0.741 | 3.22 | 0.86, 0.73, 0.63 |  |
| bf16-draft_model-k3 | spider | 32 | 0.737 | 3.21 | 0.85, 0.73, 0.63 |  |
| bf16-draft_model-k3 | spider | 128 | 0.739 | 3.22 | 0.85, 0.73, 0.63 |  |
| bf16-eagle3-k1 | spider | 1 | 0.599 | 1.60 | 0.60 | 1.56 |
| bf16-eagle3-k1 | spider | 32 | 0.600 | 1.60 | 0.60 |  |
| bf16-eagle3-k1 | spider | 128 | 0.601 | 1.60 | 0.60 |  |
| bf16-eagle3-k3 | spider | 1 | 0.395 | 2.19 | 0.59, 0.41, 0.19 | 2.05 |
| bf16-eagle3-k3 | spider | 8 | 0.396 | 2.19 | 0.59, 0.41, 0.19 |  |
| bf16-eagle3-k3 | spider | 32 | 0.397 | 2.19 | 0.59, 0.41, 0.19 |  |
| bf16-eagle3-k3 | spider | 128 | 0.396 | 2.19 | 0.59, 0.41, 0.19 |  |
| bf16-eagle3-k5 | spider | 1 | 0.262 | 2.31 | 0.59, 0.41, 0.18, 0.09, 0.04 | 2.14 |
| bf16-eagle3-k5 | spider | 32 | 0.264 | 2.32 | 0.59, 0.41, 0.19, 0.09, 0.04 |  |
| bf16-eagle3-k5 | spider | 128 | 0.262 | 2.31 | 0.59, 0.41, 0.19, 0.09, 0.04 |  |
| bf16-eagle3-k3-batchinv | spider | 8 | 0.396 | 2.19 | 0.59, 0.41, 0.19 |  |
| bf16-eagle3-k3-batchinv | spider | 128 | 0.396 | 2.19 | 0.59, 0.41, 0.19 |  |
| fp8-ngram-k3 | spider | 1 | 0.027 | 1.08 | 0.05, 0.02, 0.01 | 1.08 |
| fp8-ngram-k3 | spider | 8 | 0.027 | 1.08 | 0.05, 0.02, 0.01 |  |
| fp8-ngram-k3 | spider | 32 | 0.027 | 1.08 | 0.05, 0.02, 0.01 |  |
| fp8-ngram-k3 | spider | 128 | 0.027 | 1.08 | 0.05, 0.02, 0.01 |  |
| fp8-draft_model-k3 | spider | 1 | 0.738 | 3.21 | 0.85, 0.73, 0.63 | 3.12 |
| fp8-draft_model-k3 | spider | 8 | 0.739 | 3.22 | 0.85, 0.73, 0.63 |  |
| fp8-draft_model-k3 | spider | 32 | 0.735 | 3.21 | 0.85, 0.73, 0.63 |  |
| fp8-draft_model-k3 | spider | 128 | 0.737 | 3.21 | 0.85, 0.73, 0.63 |  |
| fp8-eagle3-k3 | spider | 1 | 0.397 | 2.19 | 0.59, 0.41, 0.19 | 2.05 |
| fp8-eagle3-k3 | spider | 8 | 0.397 | 2.19 | 0.59, 0.41, 0.19 |  |
| fp8-eagle3-k3 | spider | 32 | 0.396 | 2.19 | 0.59, 0.41, 0.19 |  |
| fp8-eagle3-k3 | spider | 128 | 0.396 | 2.19 | 0.59, 0.41, 0.19 |  |

## Same output?

Token ids compared request by request. A split is the first token where two outputs differ.

| Kind | Run A | Run B | Compared | Identical | First split at token (median) | Execution: lost, gained, p |
|---|---|---|---|---|---|---|
| speculation vs baseline | bf16-none__mtbench__c1 | bf16-draft_model-k3__mtbench__c1 | 80 | 22 | 52 | – |
| speculation vs baseline | bf16-none__mtbench__c128 | bf16-draft_model-k3__mtbench__c128 | 400 | 104 | 65 | – |
| speculation vs baseline | bf16-none__mtbench__c32 | bf16-draft_model-k3__mtbench__c32 | 160 | 50 | 76 | – |
| speculation vs baseline | bf16-none__mtbench__c8 | bf16-draft_model-k3__mtbench__c8 | 80 | 18 | 60 | – |
| speculation vs baseline | bf16-none__spider__c1 | bf16-draft_model-k3__spider__c1 | 1034 | 1012 | 18 | 0, 0, 1.000 |
| speculation vs baseline | bf16-none__spider__c128 | bf16-draft_model-k3__spider__c128 | 1034 | 1005 | 17 | 1, 1, 1.000 |
| speculation vs baseline | bf16-none__spider__c32 | bf16-draft_model-k3__spider__c32 | 1034 | 998 | 8 | 3, 4, 1.000 |
| speculation vs baseline | bf16-none__spider__c8 | bf16-draft_model-k3__spider__c8 | 1034 | 990 | 8 | 2, 3, 1.000 |
| speculation vs baseline | bf16-none__mtbench__c1 | bf16-eagle3-k1__mtbench__c1 | 80 | 22 | 52 | – |
| speculation vs baseline | bf16-none__mtbench__c128 | bf16-eagle3-k1__mtbench__c128 | 400 | 120 | 63 | – |
| speculation vs baseline | bf16-none__spider__c1 | bf16-eagle3-k1__spider__c1 | 1034 | 1012 | 18 | 0, 0, 1.000 |
| speculation vs baseline | bf16-none__spider__c128 | bf16-eagle3-k1__spider__c128 | 1034 | 1005 | 15 | 1, 1, 1.000 |
| speculation vs baseline | bf16-none__spider__c32 | bf16-eagle3-k1__spider__c32 | 1034 | 993 | 8 | 4, 5, 1.000 |
| speculation vs baseline | bf16-none-batchinv__spider__c128 | bf16-eagle3-k3-batchinv__spider__c128 | 1034 | 1034 | – | 0, 0, 1.000 |
| speculation vs baseline | bf16-none-batchinv__spider__c8 | bf16-eagle3-k3-batchinv__spider__c8 | 1034 | 1034 | – | 0, 0, 1.000 |
| speculation vs baseline | bf16-none__mtbench__c1 | bf16-eagle3-k3__mtbench__c1 | 80 | 22 | 52 | – |
| speculation vs baseline | bf16-none__mtbench__c128 | bf16-eagle3-k3__mtbench__c128 | 400 | 122 | 71 | – |
| speculation vs baseline | bf16-none__mtbench__c32 | bf16-eagle3-k3__mtbench__c32 | 160 | 48 | 52 | – |
| speculation vs baseline | bf16-none__mtbench__c8 | bf16-eagle3-k3__mtbench__c8 | 80 | 21 | 54 | – |
| speculation vs baseline | bf16-none__spider__c1 | bf16-eagle3-k3__spider__c1 | 1034 | 1012 | 18 | 0, 0, 1.000 |
| speculation vs baseline | bf16-none__spider__c128 | bf16-eagle3-k3__spider__c128 | 1034 | 1000 | 15 | 1, 1, 1.000 |
| speculation vs baseline | bf16-none__spider__c32 | bf16-eagle3-k3__spider__c32 | 1034 | 997 | 9 | 3, 4, 1.000 |
| speculation vs baseline | bf16-none__spider__c8 | bf16-eagle3-k3__spider__c8 | 1034 | 996 | 8 | 4, 4, 1.000 |
| speculation vs baseline | bf16-none__mtbench__c1 | bf16-eagle3-k5__mtbench__c1 | 80 | 22 | 52 | – |
| speculation vs baseline | bf16-none__mtbench__c128 | bf16-eagle3-k5__mtbench__c128 | 400 | 117 | 67 | – |
| speculation vs baseline | bf16-none__spider__c1 | bf16-eagle3-k5__spider__c1 | 1034 | 1012 | 18 | 0, 0, 1.000 |
| speculation vs baseline | bf16-none__spider__c128 | bf16-eagle3-k5__spider__c128 | 1034 | 1002 | 14 | 4, 1, 0.375 |
| speculation vs baseline | bf16-none__spider__c32 | bf16-eagle3-k5__spider__c32 | 1034 | 1005 | 9 | 2, 2, 1.000 |
| speculation vs baseline | bf16-none__mtbench__c1 | bf16-ngram-k3__mtbench__c1 | 80 | 22 | 52 | – |
| speculation vs baseline | bf16-none__mtbench__c128 | bf16-ngram-k3__mtbench__c128 | 400 | 115 | 65 | – |
| speculation vs baseline | bf16-none__mtbench__c32 | bf16-ngram-k3__mtbench__c32 | 160 | 46 | 69 | – |
| speculation vs baseline | bf16-none__mtbench__c8 | bf16-ngram-k3__mtbench__c8 | 80 | 23 | 53 | – |
| speculation vs baseline | bf16-none__spider__c1 | bf16-ngram-k3__spider__c1 | 1034 | 1012 | 18 | 0, 0, 1.000 |
| speculation vs baseline | bf16-none__spider__c128 | bf16-ngram-k3__spider__c128 | 1034 | 1008 | 10 | 2, 1, 1.000 |
| speculation vs baseline | bf16-none__spider__c32 | bf16-ngram-k3__spider__c32 | 1034 | 994 | 6 | 3, 3, 1.000 |
| speculation vs baseline | bf16-none__spider__c8 | bf16-ngram-k3__spider__c8 | 1034 | 998 | 8 | 2, 4, 0.688 |
| baseline repeated | bf16-none__mtbench__c8 | bf16-none-repeat__mtbench__c8 | 80 | 80 | – | – |
| baseline repeated | bf16-none__spider__c1 | bf16-none-repeat__spider__c1 | 1034 | 1034 | – | 0, 0, 1.000 |
| baseline repeated | bf16-none__spider__c128 | bf16-none-repeat__spider__c128 | 1034 | 1028 | 27 | 0, 0, 1.000 |
| baseline at load 1 vs higher load | bf16-none__mtbench__c1 | bf16-none__mtbench__c128 | 80 | 20 | 46 | – |
| baseline at load 1 vs higher load | bf16-none__mtbench__c1 | bf16-none__mtbench__c32 | 80 | 20 | 57 | – |
| baseline at load 1 vs higher load | bf16-none__mtbench__c1 | bf16-none__mtbench__c8 | 80 | 20 | 58 | – |
| baseline at load 1 vs higher load | bf16-none__spider__c1 | bf16-none__spider__c128 | 1034 | 998 | 8 | 5, 2, 0.453 |
| baseline at load 1 vs higher load | bf16-none__spider__c1 | bf16-none__spider__c32 | 1034 | 1002 | 9 | 4, 2, 0.688 |
| baseline at load 1 vs higher load | bf16-none__spider__c1 | bf16-none__spider__c8 | 1034 | 999 | 9 | 6, 1, 0.125 |
| speculation vs baseline | fp8-none__mtbench__c1 | fp8-draft_model-k3__mtbench__c1 | 80 | 26 | 141 | – |
| speculation vs baseline | fp8-none__mtbench__c128 | fp8-draft_model-k3__mtbench__c128 | 400 | 118 | 80 | – |
| speculation vs baseline | fp8-none__mtbench__c32 | fp8-draft_model-k3__mtbench__c32 | 160 | 47 | 90 | – |
| speculation vs baseline | fp8-none__mtbench__c8 | fp8-draft_model-k3__mtbench__c8 | 80 | 25 | 86 | – |
| speculation vs baseline | fp8-none__spider__c1 | fp8-draft_model-k3__spider__c1 | 1034 | 1004 | 6 | 1, 0, 1.000 |
| speculation vs baseline | fp8-none__spider__c128 | fp8-draft_model-k3__spider__c128 | 1034 | 997 | 9 | 3, 0, 0.250 |
| speculation vs baseline | fp8-none__spider__c32 | fp8-draft_model-k3__spider__c32 | 1034 | 989 | 6 | 4, 3, 1.000 |
| speculation vs baseline | fp8-none__spider__c8 | fp8-draft_model-k3__spider__c8 | 1034 | 992 | 8 | 3, 4, 1.000 |
| speculation vs baseline | fp8-none__mtbench__c1 | fp8-eagle3-k3__mtbench__c1 | 80 | 26 | 141 | – |
| speculation vs baseline | fp8-none__mtbench__c128 | fp8-eagle3-k3__mtbench__c128 | 400 | 111 | 77 | – |
| speculation vs baseline | fp8-none__mtbench__c32 | fp8-eagle3-k3__mtbench__c32 | 160 | 50 | 78 | – |
| speculation vs baseline | fp8-none__mtbench__c8 | fp8-eagle3-k3__mtbench__c8 | 80 | 24 | 89 | – |
| speculation vs baseline | fp8-none__spider__c1 | fp8-eagle3-k3__spider__c1 | 1034 | 1004 | 6 | 1, 0, 1.000 |
| speculation vs baseline | fp8-none__spider__c128 | fp8-eagle3-k3__spider__c128 | 1034 | 996 | 10 | 5, 1, 0.219 |
| speculation vs baseline | fp8-none__spider__c32 | fp8-eagle3-k3__spider__c32 | 1034 | 989 | 5 | 3, 2, 1.000 |
| speculation vs baseline | fp8-none__spider__c8 | fp8-eagle3-k3__spider__c8 | 1034 | 991 | 6 | 2, 7, 0.180 |
| speculation vs baseline | fp8-none__mtbench__c1 | fp8-ngram-k3__mtbench__c1 | 80 | 26 | 141 | – |
| speculation vs baseline | fp8-none__mtbench__c128 | fp8-ngram-k3__mtbench__c128 | 400 | 120 | 66 | – |
| speculation vs baseline | fp8-none__mtbench__c32 | fp8-ngram-k3__mtbench__c32 | 160 | 46 | 75 | – |
| speculation vs baseline | fp8-none__mtbench__c8 | fp8-ngram-k3__mtbench__c8 | 80 | 27 | 80 | – |
| speculation vs baseline | fp8-none__spider__c1 | fp8-ngram-k3__spider__c1 | 1034 | 1004 | 6 | 1, 0, 1.000 |
| speculation vs baseline | fp8-none__spider__c128 | fp8-ngram-k3__spider__c128 | 1034 | 996 | 6 | 4, 4, 1.000 |
| speculation vs baseline | fp8-none__spider__c32 | fp8-ngram-k3__spider__c32 | 1034 | 991 | 6 | 3, 4, 1.000 |
| speculation vs baseline | fp8-none__spider__c8 | fp8-ngram-k3__spider__c8 | 1034 | 996 | 8 | 2, 5, 0.453 |
| baseline repeated | fp8-none__spider__c128 | fp8-none-repeat__spider__c128 | 1034 | 1034 | – | 0, 0, 1.000 |
| FP8 vs BF16 baseline | bf16-none__mtbench__c1 | fp8-none__mtbench__c1 | 80 | 13 | 38 | – |
| baseline at load 1 vs higher load | fp8-none__mtbench__c1 | fp8-none__mtbench__c128 | 80 | 21 | 90 | – |
| FP8 vs BF16 baseline | bf16-none__mtbench__c128 | fp8-none__mtbench__c128 | 400 | 57 | 36 | – |
| baseline at load 1 vs higher load | fp8-none__mtbench__c1 | fp8-none__mtbench__c32 | 80 | 26 | 92 | – |
| FP8 vs BF16 baseline | bf16-none__mtbench__c32 | fp8-none__mtbench__c32 | 160 | 19 | 33 | – |
| baseline at load 1 vs higher load | fp8-none__mtbench__c1 | fp8-none__mtbench__c8 | 80 | 27 | 120 | – |
| FP8 vs BF16 baseline | bf16-none__mtbench__c8 | fp8-none__mtbench__c8 | 80 | 9 | 33 | – |
| FP8 vs BF16 baseline | bf16-none__spider__c1 | fp8-none__spider__c1 | 1034 | 856 | 6 | 11, 9, 0.824 |
| baseline at load 1 vs higher load | fp8-none__spider__c1 | fp8-none__spider__c128 | 1034 | 992 | 5 | 2, 5, 0.453 |
| FP8 vs BF16 baseline | bf16-none__spider__c128 | fp8-none__spider__c128 | 1034 | 868 | 6 | 7, 11, 0.481 |
| baseline at load 1 vs higher load | fp8-none__spider__c1 | fp8-none__spider__c32 | 1034 | 985 | 5 | 2, 4, 0.688 |
| FP8 vs BF16 baseline | bf16-none__spider__c32 | fp8-none__spider__c32 | 1034 | 871 | 7 | 9, 11, 0.824 |
| baseline at load 1 vs higher load | fp8-none__spider__c1 | fp8-none__spider__c8 | 1034 | 988 | 5 | 3, 5, 0.727 |
| FP8 vs BF16 baseline | bf16-none__spider__c8 | fp8-none__spider__c8 | 1034 | 864 | 6 | 10, 15, 0.424 |

## Execution accuracy on Spider

| Setup | In flight | Correct | Share (95 % Wilson interval) |
|---|---|---|---|
| bf16-none | 1 | 707/1034 | 68.4 % (65.5 to 71.1) |
| bf16-none | 8 | 702/1034 | 67.9 % (65.0 to 70.7) |
| bf16-none | 32 | 705/1034 | 68.2 % (65.3 to 70.9) |
| bf16-none | 128 | 704/1034 | 68.1 % (65.2 to 70.9) |
| bf16-none-repeat | 1 | 707/1034 | 68.4 % (65.5 to 71.1) |
| bf16-none-repeat | 128 | 704/1034 | 68.1 % (65.2 to 70.9) |
| bf16-ngram-k3 | 1 | 707/1034 | 68.4 % (65.5 to 71.1) |
| bf16-ngram-k3 | 8 | 704/1034 | 68.1 % (65.2 to 70.9) |
| bf16-ngram-k3 | 32 | 705/1034 | 68.2 % (65.3 to 70.9) |
| bf16-ngram-k3 | 128 | 703/1034 | 68.0 % (65.1 to 70.8) |
| bf16-draft_model-k3 | 1 | 707/1034 | 68.4 % (65.5 to 71.1) |
| bf16-draft_model-k3 | 8 | 703/1034 | 68.0 % (65.1 to 70.8) |
| bf16-draft_model-k3 | 32 | 706/1034 | 68.3 % (65.4 to 71.0) |
| bf16-draft_model-k3 | 128 | 704/1034 | 68.1 % (65.2 to 70.9) |
| bf16-eagle3-k1 | 1 | 707/1034 | 68.4 % (65.5 to 71.1) |
| bf16-eagle3-k1 | 32 | 706/1034 | 68.3 % (65.4 to 71.0) |
| bf16-eagle3-k1 | 128 | 704/1034 | 68.1 % (65.2 to 70.9) |
| bf16-eagle3-k3 | 1 | 707/1034 | 68.4 % (65.5 to 71.1) |
| bf16-eagle3-k3 | 8 | 702/1034 | 67.9 % (65.0 to 70.7) |
| bf16-eagle3-k3 | 32 | 706/1034 | 68.3 % (65.4 to 71.0) |
| bf16-eagle3-k3 | 128 | 704/1034 | 68.1 % (65.2 to 70.9) |
| bf16-eagle3-k5 | 1 | 707/1034 | 68.4 % (65.5 to 71.1) |
| bf16-eagle3-k5 | 32 | 705/1034 | 68.2 % (65.3 to 70.9) |
| bf16-eagle3-k5 | 128 | 701/1034 | 67.8 % (64.9 to 70.6) |
| bf16-none-batchinv | 8 | 708/1034 | 68.5 % (65.6 to 71.2) |
| bf16-none-batchinv | 128 | 708/1034 | 68.5 % (65.6 to 71.2) |
| bf16-eagle3-k3-batchinv | 8 | 708/1034 | 68.5 % (65.6 to 71.2) |
| bf16-eagle3-k3-batchinv | 128 | 708/1034 | 68.5 % (65.6 to 71.2) |
| fp8-none | 1 | 705/1034 | 68.2 % (65.3 to 70.9) |
| fp8-none | 8 | 707/1034 | 68.4 % (65.5 to 71.1) |
| fp8-none | 32 | 707/1034 | 68.4 % (65.5 to 71.1) |
| fp8-none | 128 | 708/1034 | 68.5 % (65.6 to 71.2) |
| fp8-none-repeat | 128 | 708/1034 | 68.5 % (65.6 to 71.2) |
| fp8-ngram-k3 | 1 | 704/1034 | 68.1 % (65.2 to 70.9) |
| fp8-ngram-k3 | 8 | 710/1034 | 68.7 % (65.8 to 71.4) |
| fp8-ngram-k3 | 32 | 708/1034 | 68.5 % (65.6 to 71.2) |
| fp8-ngram-k3 | 128 | 708/1034 | 68.5 % (65.6 to 71.2) |
| fp8-draft_model-k3 | 1 | 704/1034 | 68.1 % (65.2 to 70.9) |
| fp8-draft_model-k3 | 8 | 708/1034 | 68.5 % (65.6 to 71.2) |
| fp8-draft_model-k3 | 32 | 706/1034 | 68.3 % (65.4 to 71.0) |
| fp8-draft_model-k3 | 128 | 705/1034 | 68.2 % (65.3 to 70.9) |
| fp8-eagle3-k3 | 1 | 704/1034 | 68.1 % (65.2 to 70.9) |
| fp8-eagle3-k3 | 8 | 712/1034 | 68.9 % (66.0 to 71.6) |
| fp8-eagle3-k3 | 32 | 706/1034 | 68.3 % (65.4 to 71.0) |
| fp8-eagle3-k3 | 128 | 704/1034 | 68.1 % (65.2 to 70.9) |

## Where outputs split, how close was the baseline's choice?

1192 splits asked again; 1192 with both tokens in the top 20. Logprob gap below 0.01: 499, below 0.1: 499, below 1: 1187. Median gap: 0.1250.

## Cost per million output tokens at 0.816 USD per GPU hour

Assumes the GPU serves at the measured rate for the whole hour.

| Setup | Workload | In flight | Cost |
|---|---|---|---|
| bf16-none | mtbench | 1 | 2.988 USD |
| bf16-none | mtbench | 8 | 0.409 USD |
| bf16-none | mtbench | 32 | 0.120 USD |
| bf16-none | mtbench | 128 | 0.048 USD |
| bf16-none-repeat | mtbench | 8 | 0.409 USD |
| bf16-ngram-k3 | mtbench | 1 | 2.504 USD |
| bf16-ngram-k3 | mtbench | 8 | 0.376 USD |
| bf16-ngram-k3 | mtbench | 32 | 0.127 USD |
| bf16-ngram-k3 | mtbench | 128 | 0.087 USD |
| bf16-draft_model-k3 | mtbench | 1 | 4.813 USD |
| bf16-draft_model-k3 | mtbench | 8 | 0.697 USD |
| bf16-draft_model-k3 | mtbench | 32 | 0.193 USD |
| bf16-draft_model-k3 | mtbench | 128 | 0.070 USD |
| bf16-eagle3-k1 | mtbench | 1 | 1.845 USD |
| bf16-eagle3-k1 | mtbench | 128 | 0.045 USD |
| bf16-eagle3-k3 | mtbench | 1 | 1.473 USD |
| bf16-eagle3-k3 | mtbench | 8 | 0.221 USD |
| bf16-eagle3-k3 | mtbench | 32 | 0.075 USD |
| bf16-eagle3-k3 | mtbench | 128 | 0.051 USD |
| bf16-eagle3-k5 | mtbench | 1 | 1.498 USD |
| bf16-eagle3-k5 | mtbench | 128 | 0.064 USD |
| fp8-none | mtbench | 1 | 1.927 USD |
| fp8-none | mtbench | 8 | 0.276 USD |
| fp8-none | mtbench | 32 | 0.087 USD |
| fp8-none | mtbench | 128 | 0.049 USD |
| fp8-ngram-k3 | mtbench | 1 | 1.635 USD |
| fp8-ngram-k3 | mtbench | 8 | 0.257 USD |
| fp8-ngram-k3 | mtbench | 32 | 0.133 USD |
| fp8-ngram-k3 | mtbench | 128 | 0.108 USD |
| fp8-draft_model-k3 | mtbench | 1 | 4.940 USD |
| fp8-draft_model-k3 | mtbench | 8 | 0.706 USD |
| fp8-draft_model-k3 | mtbench | 32 | 0.194 USD |
| fp8-draft_model-k3 | mtbench | 128 | 0.077 USD |
| fp8-eagle3-k3 | mtbench | 1 | 1.026 USD |
| fp8-eagle3-k3 | mtbench | 8 | 0.160 USD |
| fp8-eagle3-k3 | mtbench | 32 | 0.079 USD |
| fp8-eagle3-k3 | mtbench | 128 | 0.063 USD |
| bf16-none | spider | 1 | 3.244 USD |
| bf16-none | spider | 8 | 0.559 USD |
| bf16-none | spider | 32 | 0.294 USD |
| bf16-none | spider | 128 | 0.249 USD |
| bf16-none-repeat | spider | 1 | 3.239 USD |
| bf16-none-repeat | spider | 128 | 0.248 USD |
| bf16-ngram-k3 | spider | 1 | 2.964 USD |
| bf16-ngram-k3 | spider | 8 | 0.556 USD |
| bf16-ngram-k3 | spider | 32 | 0.322 USD |
| bf16-ngram-k3 | spider | 128 | 0.287 USD |
| bf16-draft_model-k3 | spider | 1 | 4.922 USD |
| bf16-draft_model-k3 | spider | 8 | 0.804 USD |
| bf16-draft_model-k3 | spider | 32 | 0.325 USD |
| bf16-draft_model-k3 | spider | 128 | 0.266 USD |
| bf16-eagle3-k1 | spider | 1 | 2.276 USD |
| bf16-eagle3-k1 | spider | 32 | 0.277 USD |
| bf16-eagle3-k1 | spider | 128 | 0.245 USD |
| bf16-eagle3-k3 | spider | 1 | 1.968 USD |
| bf16-eagle3-k3 | spider | 8 | 0.426 USD |
| bf16-eagle3-k3 | spider | 32 | 0.280 USD |
| bf16-eagle3-k3 | spider | 128 | 0.249 USD |
| bf16-eagle3-k5 | spider | 1 | 2.039 USD |
| bf16-eagle3-k5 | spider | 32 | 0.294 USD |
| bf16-eagle3-k5 | spider | 128 | 0.262 USD |
| bf16-none-batchinv | spider | 8 | 1.088 USD |
| bf16-none-batchinv | spider | 128 | 0.309 USD |
| bf16-eagle3-k3-batchinv | spider | 8 | 0.695 USD |
| bf16-eagle3-k3-batchinv | spider | 128 | 0.300 USD |
| fp8-none | spider | 1 | 2.264 USD |
| fp8-none | spider | 8 | 0.534 USD |
| fp8-none | spider | 32 | 0.360 USD |
| fp8-none | spider | 128 | 0.330 USD |
| fp8-none-repeat | spider | 128 | 0.327 USD |
| fp8-ngram-k3 | spider | 1 | 2.105 USD |
| fp8-ngram-k3 | spider | 8 | 0.543 USD |
| fp8-ngram-k3 | spider | 32 | 0.413 USD |
| fp8-ngram-k3 | spider | 128 | 0.388 USD |
| fp8-draft_model-k3 | spider | 1 | 4.980 USD |
| fp8-draft_model-k3 | spider | 8 | 0.843 USD |
| fp8-draft_model-k3 | spider | 32 | 0.400 USD |
| fp8-draft_model-k3 | spider | 128 | 0.353 USD |
| fp8-eagle3-k3 | spider | 1 | 1.529 USD |
| fp8-eagle3-k3 | spider | 8 | 0.465 USD |
| fp8-eagle3-k3 | spider | 32 | 0.365 USD |
| fp8-eagle3-k3 | spider | 128 | 0.340 USD |

## Servers

| Setup | Status | Ready after | KV cache tokens | Peak GPU memory |
|---|---|---|---|---|
| bf16-draft_model-k3 | ok | 150 s | 70,176 | 37,132 MiB |
| bf16-eagle3-k1 | ok | 68 s | 115,744 | 37,526 MiB |
| bf16-eagle3-k3-batchinv | ok | 124 s | 111,392 | 37,020 MiB |
| bf16-eagle3-k3 | ok | 144 s | 110,832 | 36,956 MiB |
| bf16-eagle3-k5 | ok | 132 s | 110,688 | 37,364 MiB |
| bf16-ngram-k3 | ok | 120 s | 133,120 | 37,086 MiB |
| bf16-none-batchinv | ok | 142 s | 133,584 | 36,918 MiB |
| bf16-none-repeat | ok | 64 s | 137,664 | 37,520 MiB |
| bf16-none | ok | 116 s | 133,760 | 37,006 MiB |
| fp8-draft_model-k3 | ok | 158 s | 96,128 | 37,148 MiB |
| fp8-eagle3-k3 | ok | 142 s | 155,648 | 37,032 MiB |
| fp8-ngram-k3 | ok | 128 s | 179,360 | 37,018 MiB |
| fp8-none-repeat | ok | 62 s | 183,584 | 37,564 MiB |
| fp8-none | ok | 104 s | 179,696 | 37,016 MiB |

Benchmark time from first to last step: 194 minutes, 2.64 USD at the price above.
