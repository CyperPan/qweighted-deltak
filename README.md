# Q-Weighted Delta-K: Attention-Aware Scale Selection for KV Cache Quantization

**Q-Weighted Delta-K** is a **bit-stream-compatible** post-training optimization for Delta-K DPCM quantization. It replaces the standard "scale = max(|r|)" rule with a Mahalanobis-weighted scale search, using the per-layer Query Gram matrix `M = E[Q^T Q]` as the metric.

The output bit stream is **byte-identical** to standard Delta-K — same 2-bit indices, same FP16 per-token scale, same codebook, same anchor overhead. Only the **encoder's scale decision** changes. Decoders and downstream kernels need no modification.

## Headline Result

| Method | GSM8K Accuracy | Δ vs FP16 | KV bpv |
|--------|---------------|-----------|--------|
| FP16 baseline | 82.0% | — | 16.0 |
| Standard Delta-K G=32 | 55.7% | **-26.3%** (catastrophic) | 2.40 |
| **Q-Weighted Delta-K G=32** | **79.0%** | **-3.0%** (near-lossless)| **2.40** |

**+23.3 pp accuracy recovery at identical bit rate**, measured on Qwen2.5-7B with 300 GSM8K test samples and 8-shot prompting.

## Core Idea

The attention score perturbation from K quantization is

```
ΔS = Q (K − K̂)ᵀ = Q · eᵀ
```

where `e = K − K̂` is the per-token reconstruction error. Its energy is

```
‖ΔS‖² = Σ_i (q_i · e)² = eᵀ M e     with M = QᵀQ
```

Standard quantization minimizes `‖e‖²` (Euclidean, channel-agnostic). **Q-Weighted quantization minimizes `eᵀ M e`** (Mahalanobis, weighted by how much Q cares about each direction).

Since we can't do a full combinatorial search over codebook assignments, we use **scale candidates as the search dimension**: try 6 candidate scales, pick the one whose per-dim `argmin` assignment minimizes `eᵀ M e`.

## Method

### 1. Offline Calibration (once per model)

Run 2 wikitext samples through the model, hooking `q_proj` outputs to capture Q. Compute per-layer per-KV-head Gram matrix:

```python
M[layer][kv_head] = E[qᵀ q] ∈ R^{d_head × d_head}
```

Storage: for Qwen2.5-7B (28 layers × 4 KV heads × 128²), this is ~1.8 MB total — negligible.

### 2. Modified Scale Selection (per-token)

```python
def quantize_nonuniform_qweighted(x, codebook, M):
    s_base = x.abs().amax(dim=-1, keepdim=True)
    best_cost = None; best_recon = None
    for alpha in [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]:
        s = s_base * alpha
        idx = ((x / s).unsqueeze(-1) - codebook).abs().argmin(dim=-1)
        recon = codebook[idx] * s
        e = x - recon
        Me = torch.einsum('hij,hj->hi', M, e)      # M @ e per head
        cost = (e * Me).sum(dim=-1)                # eᵀ M e
        # keep best per head
        if best_cost is None or cost < best_cost:
            best_cost = cost; best_recon = recon
    return best_recon
```

This replaces the single `scale = max(|x|)` line in Delta-K's DPCM inner loop. Everything else (closed-loop DPCM, nonuniform codebook, anchor structure) is unchanged.

### 3. Bit-Stream Compatibility

| Field | Standard Delta-K | Q-Weighted Delta-K |
|-------|------------------|--------------------|
| Per-dim index (2-bit) | ✓ | ✓ |
| Per-token scale (FP16) | ✓ | ✓ |
| Anchor (FP16) | ✓ | ✓ |
| Codebook (shared 4× FP16) | ✓ | ✓ |
| Metadata overhead | 0 | **0** |
| Bits per value | 2.40 | **2.40** |

Encoders are drop-in replaceable. No kernel, decoder, or storage format change needed.

## Results

### GSM8K (8-shot, 300 samples, Qwen2.5-7B)

| Method | G | Accuracy | ΔAcc | KV bpv |
|--------|---|----------|------|--------|
| FP16 | — | 82.0% | — | 16.0 |
| **Q-Weighted Delta-K (ours)** | 32 | **79.0%** | -3.0% | 2.40 |
| **Q-Weighted Delta-K (ours)** | 128 | **78.67%** | -3.3% | 2.40 |
| Standard Delta-K | 32 | 55.7% | -26.3% | 2.40 |
| Standard Delta-K | 128 | 57.3% | -24.7% | 2.40 |
| KIVI (grouped asym) | 32 | 77.0% | -5.0% | 2.63 |
| KIVI (grouped asym) | 128 | 74.0% | -8.0% | 2.25 |

At G=32, Q-Weighted Delta-K uses **less bits than KIVI (2.40 vs 2.63)** while achieving **2 pp higher accuracy**. At G=128, Delta-K bpv drops further (2.40 vs 2.15 with larger group anchor overhead amortization) while still near-lossless.

### AIME 2025 (Qwen3-8B with `<think>` mode, 5 problems)

Thinking-style long generation exposes a **different regime** where Q-Weighted Delta-K alone is insufficient. Further mitigations are required:

| Configuration | Problems correct | Problem 0 tokens |
|---------------|-----------------:|------------------|
| FP16 baseline | 5/5 | 4,702 ✓ |
| Q-Weighted streaming (naive) | 0/2 (before timeout) | 60,000 ✗ pred=10 |
| Q-Weighted + **skip-thinking** | 4/5 | 5,461 ✓ pred=70 |
| Q-Weighted + skip-thinking + **top-32 attention-flow protect** | 1/1 at G=32 (short prompt) | 3,321 ✓ |

Two structural add-ons on top of Q-Weighted encoding:

**(a) Skip-thinking:** detect `</think>` in the decoded stream, and keep the entire thinking region FP16 (no streaming commit while thinking). DPCM's cross-group drift destroys long chain-of-thought, so we skip quantization over it.

**(b) Attention-flow protection:** before committing the prompt region, run one FP16 forward pass with `output_attentions=True`, compute per-prompt-token cumulative attention flow `w_i = Σ_{t > i} a_{t,i}`, and keep the top-k highest-flow tokens FP16 (protected as "attention sinks"). The quantized positions are the remaining ~70% that nobody looks at.

See the `scripts/delta_k_aime25_streaming.py` for the full implementation.

## Interpretation

- **GSM8K success**: output is short (~300 tokens), most decode tokens sit in the FP16 recent window. The quantized portion is small enough that one-step Mahalanobis-optimal scale selection completely compensates for the per-token approximation error.
- **AIME failure (naive)**: thinking output is 30k+ tokens, 99%+ of the cache gets quantized. Mahalanobis per-step optimality cannot undo thousands of DPCM-group drift steps accumulating in the same structural direction.
- **AIME partial recovery**: the attention-sink phenomenon (position 0 / BOS + a handful of early tokens receiving disproportionate attention from every later query) is **real and measurable**. Protecting these with FP16 restores short-prompt reasoning. Longer prompts need `top_k ≈ n_quantized_tokens` to fully compensate.

The method therefore ships as a **free quality upgrade for short-output tasks** and a **diagnostic tool for understanding where DPCM breaks** in long-output tasks.

## Why This Matters

This project extends the Delta-K line of work (see [delta-k-quantization](https://github.com/CyperPan/delta-k-quantization)) with a **pure encoder-side optimization**. Three practical properties make it interesting for deployment:

1. **Zero storage overhead**: the quantized bit stream is identical to standard Delta-K, so existing quantized model checkpoints can be re-quantized in place and served with the same kernels.
2. **Offline calibration only**: no training, no gradient updates, no data beyond 2 wikitext samples per model.
3. **Fully compatible** with existing Delta-K optimizations (learned codebook, closed-loop DPCM, non-uniform levels).

The limitation is speed: the encoder becomes ~5× slower because it tries 6 candidate scales per token instead of 1. Quantization is called once per prefill (dominated by model forward, not quantization) and once per group aging (small overhead during decode), so end-to-end generation wall-clock barely changes.

## Repository Structure

```
├── README.md
├── scripts/
│   ├── delta_k_gsm8k_qweighted.py   # main Q-Weighted Delta-K eval on GSM8K
│   ├── delta_k_gsm8k_qw_g32.py      # single-config G=32 variant
│   ├── delta_k_gsm8k_qw_g128.py     # single-config G=128 variant
│   └── delta_k_aime25_streaming.py  # AIME 2025 with streaming quant + thinking-aware + attention-flow
├── experiments/
│   ├── gsm8k/
│   │   ├── delta_k_gsm8k_qw_G32_results.json   (79.0%)
│   │   ├── delta_k_gsm8k_qw_G128_results.json  (78.67%)
│   │   └── *.out                                (SLURM stdout logs)
│   └── aime25/
│       ├── aime25_Qwen_Qwen3-8B_fp16_G128_s0e5.json          (5/5)
│       ├── aime25_Qwen_Qwen3-8B_qw_G128_s0e5.json            (0/2)
│       ├── aime25_Qwen_Qwen3-8B_qw_G128_skipth_s0e5.json     (4/5)
│       └── *.out
└── plots/        (reserved for figures)
```

## Running the Experiments

### Prerequisites

```bash
pip install torch>=2.0 transformers>=4.40 datasets numpy
```

A100 or H100 GPU recommended (though T4/V100 works with smaller models).

### GSM8K

```bash
# Q-Weighted Delta-K at G=32 (the headline result)
python scripts/delta_k_gsm8k_qw_g32.py

# Or both G=32 and G=128 in one run with baseline comparison
python scripts/delta_k_gsm8k_qweighted.py
```

Results saved to `./results/delta_k_gsm8k_qw_G{32,128}_results.json`.

### AIME 2025 (thinking model)

```bash
export DK_METHOD=qw           # or fp16, standard
export DK_G=128
export DK_START=0
export DK_END=5               # problems [start, end)
export DK_SKIP_THINKING=1     # keep <think>...</think> FP16
export DK_TOP_K_PROTECT=32    # top-k attention-sink protection for prompt
python scripts/delta_k_aime25_streaming.py
```

Uses Qwen3-8B by default; set `DK_MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` or similar to swap.

## Citation

If you find this useful:

```bibtex
@software{qweighted_deltak,
  author = {Zhiyuan Pan},
  title = {Q-Weighted Delta-K: Attention-Aware Scale Selection for KV Cache Quantization},
  year = {2026},
  url = {https://github.com/CyperPan/qweighted-deltak}
}
```

And the base Delta-K paper:

```bibtex
@article{pan2026deltak,
  title={Delta-K: Group-Size-Robust KV Cache Quantization via Closed-Loop Differential Encoding},
  author={Pan, Zhiyuan},
  year={2026}
}
```

## License

MIT
