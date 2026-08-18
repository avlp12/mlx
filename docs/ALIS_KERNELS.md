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

## Retired: SDPA head_dim-256 fused path (adopted 0.32.0, retired 0.32.1)

Extending the fused full-attention path to `head_dim == 256`, gated on
`kL <= 3*qL`, was adopted against mlx 0.32.0 where it measured **+3.2% on a
single-chunk 8192-token prefill and +0.6% at 2048**. Merging v0.32.1 and
re-running the same A/B against stock inverted the verdict — the isolated SDPA
lane, three alternated rotations with cooldowns, bf16, 24 query heads over 4 KV
heads:

| shape (qL x kL) | stock v0.32.1 | with the patch | verdict |
|---|---:|---:|---|
| 8192 x 8192 | 86.7 ms | 85.3 ms | +1.6% (the only win left) |
| 4096 x 4096 | 21.6 ms | 22.9 ms | −6% |
| 2048 x 2048 | 5.65 ms | 6.36 ms | **−12.5%** |

Production prefill on this stack runs **2048-token chunks** — 8192 was measured
and refused earlier as no better than the 2048 plateau — so the one shape where
the patch still wins is the one configuration we do not use. Upstream widened
the full-attention head-dim list to 64/72/80/96/128 in this release and evidently
tuned the path this patch was competing with; the patch is now a regression at
our operating shape, so its dispatch change and kernel instantiation are
reverted. `alis` currently tracks v0.32.1 with no functional delta.

The wiring was verified before drawing the conclusion: patched and stock builds
return *different* values for the same input, so the patch was engaged and being
measured, not silently bypassed.

What this leaves for the branch: the small-`M` quantized GEMM work of
[mlx#4265](https://github.com/ml-explore/mlx/issues/4265), where a maintainer
independently reproduced the dependent-chain finding and backed landing a
kernel. That is the next thing to live here.
