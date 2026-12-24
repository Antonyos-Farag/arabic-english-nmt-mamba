# 05 · M2 — Bidirectional Mamba2 (SSD) in Detail

[← M1](03-M1-BIMAMBA1.md) · [Next: M3](05-M3-BIMAMBA3.md) · [Comparison](06-COMPARISON.md)

## 🪪 File Card

| | |
|---|---|
| **Script** | [`codes/M2_BiMamba2_NMT_with_eval.py`](../codes/M2_BiMamba2_NMT_with_eval.py) |
| **Origin** | Converted from `M2_BiMamba2_NMT_with_eval.ipynb` (29 cells) |
| **Lines** | 814 |
| **Title** | ROB 301 – Arabic → English NMT: Model M2 |
| **Architecture** | **Mamba2 version of M1**: everything identical except the Mamba1 → **Mamba2 (SSD)** block |
| **Block** | Written **from scratch in pure PyTorch** (chunked State-Space Duality) |
| **Outputs** | `m2_outputs/m2_seed*.pt` · `m2_eval_results.json` · `m2_plots.png` · `m2_metric_bars.png` |

![M2 architecture](../assets/m2-bimamba2.svg)

> **Key sentence from the script's own header (lines `8-11`):**
> "It is the Mamba2 version of M1: everything except the Mamba block is identical to M1
> (same data, split, tokenizer, optimizer, beam search), so the BLEU difference is
> attributable to Mamba1 → Mamba2."
> M2 is deliberately designed as a **controlled experiment** on replacing the block.

---

## 🗺️ Code Map (Cell by Cell)

| Cell | Lines | Responsibility |
|---|---|---|
| Cell 1 | `4-21` | Title + list of "what changed from M1 to M2" (important for the report) |
| Cell 3 | `28-93` | CUDA setup + `CFG` + `SMOKE` / `CFG_OVERRIDE` / `SUBSET` |
| Cell 5 | `95-175` | Loading `shared_outputs/` (verbatim copy of M1) |
| Cell 7 | `177-207` | `encode_pair` / `PairDS` / `pad_to` / `collate` (same as M1) |
| Cell 9 | `209-320` | **Heart of M2**: `segsum`, `ssd_chunked`, `RMSNormGated`, `Mamba2Block` (`forward` + `step`) |
| Cell 11 | `322-367` | `make_rev_idx`, `reverse_padded`, `BiMambaEncoderLayer`, `HybridDecoderLayer` |
| Cell 13 | `369-420` | `Mamba2NMT` + `count_params` |
| Cell 15 | `422-448` | Sanity checks: padding + **step vs chunked SSD** |
| Cell 17 | `450-510` | Batched beam search + `translate_texts` + `evaluate_bleu` |
| Cell 19 | `512-579` | `make_optimizer` (incl. `dt_bias`) + `lr_at` + `dev_loss` + `train_model` |
| Cell 21 | `581-613` | Results table + BLEU by length + error analysis |
| Cell 23 | `615-636` | `load_m2()` + `translate()` |
| Cell 25-29 | `638-814` | Shared Evaluation Core + teacher-forced metrics + matplotlib plots |

---

## 1 · `CFG`: What Changed from M1? (Lines `58-80`)

```python
CFG = dict(
    # ---- shared across all models ----
    split_seed=42, split=(0.8, 0.1, 0.1), vocab_size=4000, max_len=64,
    batch_size=64, epochs=25, lr=5e-4, warmup=400,
    weight_decay=0.01, label_smoothing=0.1, dropout=0.3,
    beam=4, len_alpha=0.6, seeds=[1, 2],
    # ---- Mamba2-specific ----
    d_model=512, n_enc=3, n_dec=3,
    d_state=64, d_conv=4, expand=2, n_heads=8,
    headdim=64,   # ← new: n_ssm_heads = expand*d_model/headdim = 1024/64 = 16
    chunk=16,     # ← new: chunk length of the SSD algorithm
)
```

| Parameter | M1 | M2 | Effect |
|---|---|---|---|
| `d_model` / `n_enc` / `n_dec` | 512 / 3 / 3 | 512 / 3 / 3 | identical |
| `d_state` (memory size) | **16** | **64** | SSD supports a larger state efficiently |
| `headdim` | — | **64** | splits `d_inner=1024` into **16 SSM heads** |
| `chunk` | — | **16** | chunk length during training |
| `n_heads` | 8 (cross-attn) | 8 (cross-attn) | identical |

> **Important distinction:** `n_heads = 8` in M2's `CFG` refers to **Cross-Attention heads**,
> while the number of **SSM heads** is `d_inner / headdim = 16` (computed inside `Mamba2Block`).
> Confusing them is a common reading mistake.

---

## 2 · Mathematical Idea: from S6 to State-Space Duality

![S6 vs SSD](../assets/ssm-vs-ssd.svg)

In Mamba1 the state is a full `[d_inner × d_state]` matrix with a diagonal `A`.
**Mamba2 simplifies this** so the computation becomes **matrix multiplications (Tensor Cores)**:

$$h_t = \exp(\Delta_t A_h)\, h_{t-1} + (\Delta_t x_t)\otimes B_t,\qquad
y_t = h_t \cdot C_t + D_h x_t$$

The six changes enumerated in the script header (lines `15-18`):

| # | Mamba1 (S6) | Mamba2 (SSD) |
|---|---|---|
| 1 | `A` matrix `[d_inner × d_state]` | `A_h` **one scalar per head** (always negative: `-exp(A_log)`) |
| 2 | all channels share one recurrence | channels split into **Heads** (`headdim = 64`); each head shares $\Delta_t$ and $A_h$ |
| 3 | — | `B_t, C_t` **shared across all heads** (`ngroups = 1`) |
| 4 | `x_proj` then `dt_proj` sequentially | **one parallel input projection** `[z \| x \| B \| C \| Δ]` |
| 5 | SiLU gate | **Gated RMSNorm** before `out_proj` |
| 6 | Parallel associative scan | **Chunked SSD** (4 `einsum`s + chunk state passing), enabling `d_state=64` |

---

## 3 · `segsum` and `ssd_chunked` (Lines `227-256`) — The Core Algorithm

### `segsum`: numerically stable segment sums

```python
def segsum(x):
    """out[..., i, j] = sum_{k=j+1..i} x[..., k] for i >= j, -inf otherwise."""
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)                     # (..., T, T)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~keep, 0)
    xs = torch.cumsum(x, dim=-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~keep, float("-inf"))
```

It computes $\sum_{k=j+1}^{i} A_k$ for every position pair $(i, j)$ using cumulative sum
(instead of a double loop) and puts `-inf` above the diagonal to enforce **causality**.
After `exp()`, `-inf` becomes `0`, so the matrix behaves like a "causal attention-like decay matrix".

### `ssd_chunked`: four steps

```python
def ssd_chunked(X, A, B, C, chunk):
    # X: (b, l, h, p) = x*dt ; A: (b, l, h) = A_h*dt (<= 0) ; B, C: (b, l, h, n)
    b, l, h, p = X.shape; n = B.size(-1); c = l // chunk
    X = X.reshape(b, c, chunk, h, p); B = B.reshape(b, c, chunk, h, n)
    C = C.reshape(b, c, chunk, h, n)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)      # (b, h, c, l)
    A_cum = torch.cumsum(A, dim=-1)

    # 1) inside each chunk: "attention-like" dual form (doubly-masked Lmat)
    Lmat = torch.exp(segsum(A))                            # (b, h, c, l, l)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lmat, X)

    # 2) state produced by each chunk
    decay_states = torch.exp(A_cum[..., -1:] - A_cum)      # (b, h, c, l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # 3) pass the state from chunk to chunk (small recurrence over c chunks)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]

    # 4) contribution of earlier chunks' state to every position
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(A_cum))
    return (Y_diag + Y_off).reshape(b, l, h, p)
```

**Plain-English translation:**
- `Y_diag`: influence of tokens **inside the same chunk** (one batched matmul, attention-like).
- `states`: the "memory summary" left by each chunk.
- Step 3: carries that summary across chunks (instead of token by token).
- `Y_off`: contribution of all previous chunks to every position.
- Output = `Y_diag + Y_off` → **mathematically identical to the recurrence**, but using fast GEMMs.

> **Constraint:** `l` must be a multiple of `chunk`, so `forward` pads **at the end only**
> (`pad = (-L) % self.chunk`) to preserve causality, then slices `[:, :L]`.

---

## 4 · `RMSNormGated` and `Mamba2Block` (Lines `258-320`)

```python
class RMSNormGated(nn.Module):
    def forward(self, y, z):
        y = y * F.silu(z)                                      # gate first
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
```

### `forward` (training)

```python
z, xBC, dt = self._split(self.in_proj(x))                      # [z | xBC | dt]
xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :L].transpose(1, 2))
xs, Bm, Cm = xBC.split([self.d_inner, self.d_state, self.d_state], dim=-1)
dt = F.softplus(dt + self.dt_bias)                            # (B,L,H) always positive
A  = -torch.exp(self.A_log.float())                           # (H,) always negative
xh = xs.reshape(Bsz, L, self.nheads, self.headdim)
X, Adt = xh * dt.unsqueeze(-1), A * dt
Bh = Bm.unsqueeze(2).expand(Bsz, L, self.nheads, self.d_state)  # B, C shared
Ch = Cm.unsqueeze(2).expand(Bsz, L, self.nheads, self.d_state)
pad = (-L) % self.chunk
...
y = ssd_chunked(X, Adt, Bh, Ch, self.chunk)[:, :L]
y = (y + xh * self.D.view(1, 1, -1, 1)).reshape(Bsz, L, self.d_inner)
return self.out_proj(self.norm(y, z))
```

Smart initialization of `dt_bias`:
```python
dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # softplus^-1(dt)
```
This initializes `dt` in `[1e-3, 0.1]` after `softplus` instead of arbitrary random values.

### `init_state` and `step` (inference)

```python
def init_state(self, B, device):
    return (torch.zeros(B, self.conv_dim, self.d_conv, device=device),
            torch.zeros(B, self.nheads, self.headdim, self.d_state, device=device))

def step(self, x, state):                       # x: (B, d_model) — ONE token
    conv_state, h = state
    z, xBC, dt = self._split(self.in_proj(x))
    conv_state = torch.cat([conv_state[:, :, 1:], xBC.unsqueeze(-1)], dim=-1)  # sliding window
    xBC = F.silu((conv_state * self.conv1d.weight.squeeze(1)).sum(-1) + self.conv1d.bias)
    ...
    h = h * torch.exp(dt * A).unsqueeze(-1).unsqueeze(-1) \
        + (dt.unsqueeze(-1) * xh).unsqueeze(-1) * Bm.unsqueeze(1).unsqueeze(1)
    y = (h * Cm.unsqueeze(1).unsqueeze(1)).sum(-1) + xh * self.D.view(1, -1, 1)
    return self.out_proj(self.norm(y, z)), (conv_state, h)
```

Inference state has two parts: the **conv window** (`d_conv=4`) and the **SSM state**
`[nheads, headdim, d_state]` = `[16, 64, 64]`.
`step()` uses the **plain recurrence** (not `ssd_chunked`) because there is only one token — O(1) per token.

---

## 5 · Encoder / Decoder / `Mamba2NMT` (Lines `322-411`)

**Nearly identical to M1**, with `MambaBlock` replaced by `Mamba2Block`:

- `make_rev_idx` / `reverse_padded`: same padding-safe reversal (see [diagram](../assets/padding-reversal.svg)).
- `BiMambaEncoderLayer`: `LayerNorm` → `fwd` + `bwd` (safe reversal) → `concat` → `Linear(2d→d)` → residual + dropout.
- `HybridDecoderLayer`: `Causal Mamba2` + `Cross-Attention (8 heads)`, with `step()` following M1's pattern.
- `Mamba2NMT`: shared embedding + **Weight Tying** (`dec_norm(x) @ emb.weight.t()`), **no PositionalEncoding**.

---

## 6 · Sanity Checks (Lines `429-448`) — Why This Matters Especially in M2

```python
c = dict(CFG); c.update(d_model=64, ..., d_state=16, headdim=32, chunk=4)
...
d1 = (e_alone[0] - e_batch[0, :5]).abs().max().item()        # < 1e-4
d2 = (full - torch.stack(outs, 1)).abs().max().item()        # < 1e-3
assert d1 < 1e-4 and d2 < 1e-3
```

It picks `chunk=4` so the test exercises **more than one chunk** and the **pad-to-chunk-multiple
path**, then compares `m.decode()` (chunked SSD) with `m.step()` (plain recurrence).
This is a **practical proof that the from-scratch SSD implementation is correct** — the most
important test in the script.

---

## 7 · Beam Search and Training (Lines `450-579`)

- `beam_search`: **verbatim M1 code** (batched, `repeat_interleave(beam)`, state reordering via
  `flat`) — see the [detailed M1 section](03-M1-BIMAMBA1.md#9--batched-beam-search-with-state-reordering).
- `make_optimizer`: same as M1 **plus excluding `dt_bias`** from weight decay:
```python
(no_decay if p.ndim < 2 or n.endswith("A_log") or n.endswith(".D")
           or n.endswith("dt_bias") else decay)
```
- `lr_at`, `dev_loss`, `train_model`: identical to M1 (warmup 400 + cosine, best-dev checkpoint).
- Small addition: M2 checks `if len(train_ds) == 0: raise ...` before training.

---

## 8 · Evaluation and Plots (Lines `581-814`)

Identical to M1: Shared Evaluation Core (BLEU + 95% CI + chrF + TER + Length R² + Perplexity +
Token accuracy + Exact match), 2×2 plots, per-seed metric bars, and
`m2_eval_results.json` / `m2_plots.png` / `m2_metric_bars.png`.
See [Evaluation toolkit](../assets/eval-metrics.svg) and
[Overview §6](01-OVERVIEW.md#6--evaluation-how-do-we-know-a-model-is-good).

---

## ⚠️ Critical Notes & Gotchas

1. **Closest controlled experiment in the set:** M2 vs M1 changes only the block (same data,
   shared CFG, optimizer, beam). The extra differences (`d_state: 16 → 64`, new SSD parameters)
   are intrinsic to Mamba2's design.
2. **Cell 23 comment mentions `spm.model`/`spm.vocab` in `m2_outputs/`:** inaccurate (same as M1);
   the tokenizer is `shared_outputs/shared.model`.
3. **Same `SUBSET` / `N_TEST_EVAL` quirk as M1** (lines `87-88` then `160-161`).
4. **`chunk=16` with `max_len=64`:** every sentence passes through exactly 4 chunks during training
   (or fewer with padding) — a sensible value; try `CFG_OVERRIDE='{"chunk": 32}'` and confirm the
   step test still passes.
5. **Complexity:** SSD shifts much of the work to matmuls, better exploiting Tensor Cores than
   Mamba1's scan, especially with `d_state=64`. At `L = 64` the practical gain is modest, and the
   decoder's cross-attention is still $O(L^2)$.
6. **CUDA required:** like M1, raises an exception without a GPU.

---

**[← M1](03-M1-BIMAMBA1.md)** · **[Next: M3 · BiMamba3](05-M3-BIMAMBA3.md)**
