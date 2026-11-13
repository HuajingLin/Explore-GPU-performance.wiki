# V4.5 WMMA GEMM on Colab T4: 8.6% → 77% of cuBLAS

Hardware: Google Colab free tier, Tesla T4 (Turing, sm_75, 40 SMs, 64 KB smem/SM, 64K regs/SM, 70 W cap) Problem: C (FP32) = A (FP16) × B (FP16), row-major, M = N = K, FP32 accumulate, WMMA 16×16×16 Target: ≥ 70% of cuBLAS (cublasGemmEx, tensor-op) for N ≥ 1024 Source: src/v4_wmma_tensorcore.cu (kernels V4a–V4d plus V4e, a size-based dispatcher and a robust benchmark)
```diff
  N  | Config chosen| % of cuBLAS         | ≥ 70%?
 --- | ------------ | ------------------- | --
 512 | V4e-128x64   | 77.7%               | n/a (below target range)
1024 | V4e-w64-1stg | 76.0–77.1% (4 runs) | ✓
2048 | V4e-w64-1stg | 68.3–69.6% (2 runs) | ✗ narrow miss
4096 | V4e-w64-1stg | 81.8–82.5% (2 runs) | ✓
```

## Watch-outs for future edits
* w64-1stg uses 254 of 255 registers. Any edit to the kernel can push it into spills. Re-check local(spill) in the [attr] line after every change.
* The dispatcher hardcodes kNumSMs = 40 (T4). Query cudaDevAttrMultiProcessorCount before running it on another GPU.
* V4e requires M % 128 == 0, N % 128 == 0 (or % 64 for 128x64) and K % 32 == 0, with no bounds checks.
## Possible next steps
* Close the 2048 gap: a simplified Stream-K. Split K for the ~16 tail tiles so the last wave fills the GPU, combining the pieces with atomicAdd or a small reduction. The expected gain is only about the missing 1–2 points.
* Fragment-level prefetch: load the fragments for kk+16 while the MMAs for kk run.
* Go below WMMA: use raw ldmatrix + mma.sync.m16n8k8 PTX with swizzled smem (no padding). m16n8k8 is the native shape on sm_75. cp.async is not available on Turing (it needs sm_80).
* Fix V4d for teaching: add #pragma unroll with compile-time trip counts so the prefetch arrays stay in registers.
