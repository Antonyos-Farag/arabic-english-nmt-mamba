# 07 · Full Comparison of the Four Models

[← M3](05-M3-BIMAMBA3.md) · [GUI](07-GUI.md) · [Running](08-RUNNING.md)

> **Ground rule:** this repository documents the four codes **without shipping trained weights**,
> so there are no ready-made BLEU numbers here. The tables below extract architectural and
> hyperparameter facts **directly from the code**; numeric results appear only when you run the
> scripts on your own data and compare `*_eval_results.json`.

![Architecture comparison](../assets/architecture-comparison.svg)

---

## 1 · Architecture Table (What's Inside Each Block?)

| | **T0 · Transformer** | **M1 · BiMamba1** | **M2 · BiMamba2** | **M3 · BiMamba3** |
|---|---|---|---|---|
| **Script** | `Machine_translation_gpu_full_run.py` | `M1_BiMamba1_NMT_with_eval_GPU_run.py` | `M2_BiMamba2_NMT_with_eval.py` | `M3_BiMamba3_NMT_with_eval.py` |
| **Lines** | 432 | 751 | 814 | 1,267 |
| **Block source** | `torch.nn.MultiheadAttention` | `mambapy` (S6) | **from scratch** (SSD) | external `mamba3.py` |
| **Encoder** | Self-Attn + FFN | Fwd S6 + Bwd S6 + merge | Fwd SSD + Bwd SSD + merge | Fwd + Bwd Mamba3 + FFN |
| **Decoder** | Causal Self-Attn + Cross-Attn + FFN | Causal S6 + Cross-Attn | Causal SSD + Cross-Attn | Mamba3 + Cross-Attn + FFN |
| **Positional Encoding** | ✅ sin/cos | ❌ (recurrence carries order) | ❌ (recurrence carries order) | ✅ sin/cos |
| **FFN per block** | ✅ ReLU 4d | ❌ | ❌ | ✅ GELU 4d |
| **Weight Tying** | ❌ (separate `nn.Linear`) | ✅ (`emb.weight.T`) | ✅ (`emb.weight.T`) | ❌ (separate `nn.Linear`) |
| **Inference state** | no cache | `conv_state` + `ssm_state`, `step()` | `conv_state` + `ssm_state`, `step()` | no cache |
| **Self-attention cost** | $O(L^2)$ | $O(L)$ SSM + $O(L^2)$ cross-attn | $O(L)$ SSD + $O(L^2)$ cross-attn | $O(L)$ Mamba3 + $O(L^2)$ cross-attn |

![Complexity pattern](../assets/complexity.svg)

---

## 2 · Hyperparameter Table (Straight from `CFG`)

| | T0 | M1 | M2 | M3 |
|---|---|---|---|---|
| `vocab_size` | 4,000 | 4,000 | 4,000 | 4,000 |
| `max_len` | 64 | 64 | 64 | 64 |
| `split_seed` | 42 | 42 | 42 | 42 |
| `d_model` | **256** | **512** | **512** | **128** |
| Enc / Dec layers | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| `d_ff` | 1,024 | — | — | `4 × d_model = 512` |
| `d_state` | — | **16** | **64** | **16** |
| `d_conv` | — | 4 | 4 | (inside Mamba3) |
| `expand` | — | 2 | 2 | 2 |
| `headdim` / `chunk` | — | — | **64 / 16** | **32 / —** |
| `n_heads` (cross-attn) | 8 | 8 | 8 | **4** (hardcoded) |
| `batch_size` | 64 | 64 | 64 | **16** |
| `epochs` | 25 | 25 | 25 | 1 (smoke) + 25 |
| `lr` | 5e-4 | 5e-4 | 5e-4 | 5e-4 |
| `warmup` | **none** | **400** | **400** | **20** |
| `weight_decay` | 0.01 | 0.01 (selective) | 0.01 (selective) | 0.01 |
| `dropout` | **0.1** | **0.3** | **0.3** | **0.3** |
| `label_smoothing` | 0.1 | 0.1 | 0.1 | 0.1 |
| `beam` / `α` | 4 / 0.6 | 4 / 0.6 | 4 / 0.6 | 4 / 0.6 |
| Seeds actually run | `[1, 2]` | `[1, 2]` | `[1, 2]` | **`[1]` only** |
| GPU required? | no (CPU/GPU) | **yes, CUDA** | **yes, CUDA** | **yes, CUDA** |

![Learning-rate schedules](../assets/lr-schedules.svg)

---

## 3 · Data Handling and Training Table

| | T0 | M1 | M2 | M3 |
|---|---|---|---|---|
| Sentence source | `shared_outputs/*_ids.jsonl` | `shared_outputs/*.tsv` + `sp` | `shared_outputs/*.tsv` + `sp` | `shared_outputs/*.tsv` + `sp` |
| `BOS` in `src`? | ❌ | ❌ | ❌ | ✅ |
| Sentences longer than `max_len` | **truncated** | **dropped** in training (`drop_long=True`) | **dropped** in training | **truncated** |
| Teacher forcing | `BOS + tgt[:-1]` | `[BOS] + tgt`, `tgt + [EOS]` | same as M1 | `tgt[:, :-1]` / `tgt[:, 1:]` |
| Loss | CE + smoothing, ignore PAD | CE + smoothing, ignore PAD | CE + smoothing, ignore PAD | CE `reduction="sum"` / tokens |
| Optimizer groups | single group | decay / no-decay (`A_log`, `D`, bias) | + `dt_bias` | single group |
| Grad clipping | 1.0 | 1.0 | 1.0 | 1.0 |
| Best checkpoint | lowest dev loss | lowest dev loss | lowest dev loss | lowest val loss |
| Checkpoint format | raw `state_dict` | `dict(cfg, vocab, state, ...)` | `dict(cfg, vocab, state, ...)` | `dict(epoch, model_state_dict, ...)` |

---

## 4 · Decoding and Evaluation Table

| | T0 | M1 | M2 | M3 |
|---|---|---|---|---|
| Beam implementation | simple, unbatched, full model per beam | **batched + `step()` + state reordering** | **batched + `step()` + state reordering** | simple, unbatched |
| Length normalization | `length ** 0.6` | `length ** 0.6` | `length ** 0.6` | `length ** 0.6` |
| Sanity checks | none | padding + step | padding + step (SSD == recurrence) | forward + backward + causality |
| BLEU | ✅ | ✅ | ✅ | ✅ |
| 95% CI / chrF / TER / Length R² | ❌ | ✅ | ✅ | ✅ |
| Perplexity / Token accuracy | ❌ | ✅ | ✅ | ✅ |
| matplotlib plots | ❌ | ✅ 2×2 + bars | ✅ 2×2 + bars | ✅ 2×2 only |

![Evaluation toolkit](../assets/eval-metrics.svg)

---

## 5 · "Which One Should We Use?" — Analytical Summary Without Fabricated Numbers

If our goal is simply an **Arabic → English Translator** trained on `ara_.txt`-sized data:

| Criterion | Strongest candidate | Reason from the code |
|---|---|---|
| **Easiest to run, fewest dependencies** | **T0** | CPU/GPU, no `mambapy` or external download, creates `shared_outputs/` |
| **Fastest inference (live typing)** | **M1 / M2** | `step()` with cached state + batched beam = O(1) per token |
| **Most modern SSM training formulation** | **M2** | SSD uses tensor-core-friendly einsums with `d_state=64` |
| **Closest to Transformer structure** | **M3** | PE + GELU FFN + Cross-Attn |
| **Cleanest controlled comparison with M1** | **M2** | everything identical except the block |
| **Most complete evaluation protocol** | **M1 / M2** | 2 seeds + Extended Evaluation + comparison plots |

> **Practical takeaway for the GUI:** all four scripts share the same `shared.model`, so the GUI
> can switch between them as soon as a checkpoint exists for each — which is exactly what
> [`gui/inference.py`](../gui/inference.py) provides.

---

## 6 · Fair-Comparison Checklist

Before concluding "model X is better than Y", verify every item:

- [ ] **Ran T0 first in normal mode** (no `SMOKE=1`) so `shared_outputs/` has vocab 4,000.
- [ ] **Same test set** for every model (`split_seed=42`).
- [ ] **Same `beam=4`, `max_len=64`, `α=0.6`** (present in all scripts).
- [ ] **At least 2 seeds per model** + mean/std — ⚠️ M3 currently trains only one seed.
- [ ] **Recorded parameter counts** (`count_params` / `parameter_count`) — models are not the same size.
- [ ] **Accounted for long-sentence handling** (M1/M2 drop, T0/M3 truncate).
- [ ] **Accounted for BLEU reference differences** (M1/M2 use raw TSV text, M3 uses tokenizer-round-tripped text).
- [ ] **Recorded latency and peak memory** (M1/M2 print `ms/sentence` and `peak_mem_mb`; others don't).
- [ ] **Never interpreted Length R² as "translation accuracy"** — it only measures length agreement.
- [ ] **Documented the `mamba3.py` version** if you run M3 (prefer a local snapshot).

---

**[← M3](05-M3-BIMAMBA3.md)** · **[Next: GUI Guide](07-GUI.md)**
