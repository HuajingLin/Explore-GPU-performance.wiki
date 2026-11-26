# V4.5 WMMA GEMM on Colab T4: 8.6% → 77% of cuBLAS
```
N | V4e-auto dispatches to | % of cuBLAS | ≥ 70%?
---- | ------------ | ----- | ---------------------------
512  | V4e-128x64   | 77.6% | n/a (below target range)
1024 | V4e-w64-sprd | 77.2% | ✓
2048 | V4e-w64-sprd | 72.0% (equivalent configs: 72.0–72.7%) | ✓, about 2 points of margin
4096 | V4e-w64-sprd | 80.3% | ✓
```
Correctness: every kernel bit-identical to cuBLAS at 1024, 2048 and 4096.    
At 512: 7.4e-5 vs the CPU reference and 3.1e-5 vs cuBLAS (tolerance atol 1e-2 / rtol 1e-3).   
   
V4e-w64-sprd: 244 registers, no spills, 18,944 B smem, 2 blocks/SM.   
   
These ratios are equal-clock figures. Under the T4's sustained 70 W cap,    
each kernel alone, V4e is about 96% of cuBLAS at 2048 (see the power-cap note).   
ncu cycles, w64-1stg → w64-sprd: 1024: 113,463 → 113,555 (+0.1%, noise); 2048: 756,547 → 745,016 (−1.5%); 4096: 5,421,255 → 5,328,828 (−1.7%).   
   
Rotation removed the position bias: sprd and auto (same kernel at N ≥ 1024)    
now agree within 0.7 points; with a fixed order the same kernel had scored 69.0% and 75.3%.   
   
## Possible next steps
* Go below WMMA: use raw ldmatrix + mma.sync.m16n8k8 PTX with swizzled smem (no padding).   
 m16n8k8 is the native shape on sm_75. cp.async is not available on Turing (it needs sm_80).
