# V4.5 WMMA GEMM on Colab T4: 8.6% → 77% of cuBLAS

N | V4e-auto dispatches to | % of cuBLAS | ≥ 70%?
---- | ------------ | ----- | ---------------------------
512  | V4e-128x64   | 77.6% | n/a (below target range)
1024 | V4e-w64-sprd | 77.2% | ✓
2048 | V4e-w64-sprd | 72.0% (equivalent configs: 72.0–72.7%) | ✓, about 2 points of margin
4096 | V4e-w64-sprd | 80.3% | ✓
```

## Possible next steps
* Go below WMMA: use raw ldmatrix + mma.sync.m16n8k8 PTX with swizzled smem (no padding). m16n8k8 is the native shape on sm_75. cp.async is not available on Turing (it needs sm_80).
