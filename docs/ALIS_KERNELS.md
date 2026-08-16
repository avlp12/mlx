# Alis kernel branch

This fork carries Metal-kernel work for Apple-silicon inference that upstream
has not picked up. Everything here was measured on M3 Ultra (512GB) against
Qwen3.8-27B unless stated otherwise; the working ledger with full numbers lives
at https://github.com/avlp12/qwen38_alis_mlx (docs/LEDGER.md).

Branch layout: `main` mirrors upstream; `alis` (default) = v0.32.0 + our
kernels. Rebase onto newer tags happens per-release, re-measuring each kernel's
win — kernel economics shift across MLX versions (measured: the 8-bit verify
knee moved 4 -> 6 from 0.31.2 to 0.32).

## Shipped

### 1. SDPA head_dim-256 fused path (this branch)
`steel_attention.metal` bd256 instantiation (bq32/bk16/wm4/wn1) plus a
`use_fallback` whitelist change, gated to `kL <= 3*qL` where the fused kernel
wins. head_dim 256 previously always took the unfused fallback.
Measured: K2048 -33% attention time, square-8192 -44%; e2e prefill +3.2% on an
8192-token single chunk; more accurate than the fallback vs fp32 (4.9e-4 vs
9.7e-4 maxabs); token-identical outputs; no regression outside the gate.

## Candidates (in expected-value order)

### 2. Causal tile skip in fused attention
The fused kernel computes full tiles and discards the masked half: measured
7.3-7.6 TFLOPS on the causal diagonal vs 16.2 on the rectangular KV-history
part of the same shape. Worth ~+4% e2e at 8K prefill, growing with context
(attention is ~7% of prefill at 8K, ~20%+ at 32K).

### 3. Small-M quantized matmul (upstream issue #4265)
`quantized_matmul` scales almost linearly in M for M in 2..8 while the bf16
GEMM is flat from M=2 — the weight read is not amortized until M ~ 16. A
Python-side split-K simdgroup-matrix kernel (in the mlx-lm fork,
`mlx_lm/fast_qmm.py`) proves the region is recoverable: flat in M, 1.16-1.92x
over stock at M in [6,8] measured as a dependent chain. Porting that into the
steel qmm dispatch would cover every consumer, not just our loops.

### 4. gather_qmm small-group efficiency (upstream issue #4246)
MoE expert gathers with small groups leave large fractions of bandwidth unused
(hit on Kimi-K3 and Motif-3 campaigns; affects every MoE model, not one).

## Measurement discipline (why these numbers are trustworthy)

- Kernels for decode paths are judged on **dependent chains**, never queued
  independent calls: batching hides latency (measured x1.26-1.28 inflation, and
  one kernel that won 1.52x in a microbench lost 26% in the model).
- Long-context A/B alternates arms and controls cooling: sustained load droops
  -8~9% after ~15 minutes on M3 Ultra.
- Speculative-decoding benches cut at EOS and compare acceptance only on a
  common token stream.
