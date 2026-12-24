# 04 · M1 — Bidirectional Mamba1 (S6) + Hybrid Decoder in Detail

[← T0](02-T0-TRANSFORMER.md) · [Next: M2](04-M2-BIMAMBA2.md) · [Comparison](06-COMPARISON.md)

## 🪪 File Card

| | |
|---|---|
| **Script** | [`codes/M1_BiMamba1_NMT_with_eval_GPU_run.py`](../codes/M1_BiMamba1_NMT_with_eval_GPU_run.py) |
| **Origin** | Converted from `M1_BiMamba1_NMT_with_eval_GPU_run.ipynb` (29 cells) |
| **Lines** | 751 |
| **Title** | ROB 301 – Arabic → English NMT: Model M1 |
| **Architecture** | Encoder: **BiMamba1** (Forward S6 + Backward S6) · Decoder: **Causal Mamba1 + Cross-Attention** |
| **Block** | `mambapy.mamba.MambaBlock` (pure PyTorch, no CUDA compilation) |
| **Outputs** | `m1_outputs/m1_seed*.pt` · `m1_eval_results.json` · `m1_plots.png` · `m1_metric_bars.png` |

![M1 architecture](../assets/m1-bimamba1.svg)

---

## 🗺️ Code Map (Cell by Cell)

| Cell | Lines | Responsibility |
|---|---|---|
| Cell 1 | `4-16` | Title + "Design choices" to state in the report |
| Cell 3 | `22-86` | `mambapy` import, CUDA requirement, `CFG`, `SMOKE` / `CFG_OVERRIDE` / `SUBSET`, `set_seed` |
| Cell 5 | `92-168` | Verify `shared_outputs/` exists; load splits and tokenizer |
| Cell 7 | `175-200` | `encode_pair`, `PairDS`, `pad_to`, `collate`, long-sentence filtering |
| Cell 9 | `203-242` | `MambaBlock` wrapper on `mambapy` + `init_state()` + `step()` |
| Cell 11 | `245-289` | `make_rev_idx` / `reverse_padded` + `BiMambaEncoderLayer` + `HybridDecoderLayer` |
| Cell 13 | `292-342` | Full `MambaNMT` + `count_params` |
| Cell 15 | `345-369` | **Sanity checks**: padding test and `step()` test |
| Cell 17 | `372-431` | Batched `beam_search` + `translate_texts` + `evaluate_bleu` |
| Cell 19 | `434-516` | `make_optimizer`, `lr_at`, `dev_loss`, `train_model` + train seeds 1 and 2 |
| Cell 21 | `519-550` | Results table + BLEU by sentence length + error analysis |
| Cell 23 | `553-573` | `load_m1()` + `translate()` + examples |
| Cell 25 | `576-634` | **Shared Evaluation Core** (BLEU / CI / chrF / TER / Length R² / PPL / token acc) |
| Cell 26 | `636-674` | `teacher_forced_metrics` + mean/std table + `m1_eval_results.json` |
| Cell 28-29 | `677-751` | matplotlib plots (2×2 + metric bars) and PNG saving |

---

## 1 · Setup and `CFG` (Lines `22-86`)

### CUDA is mandatory

```python
if not torch.cuda.is_available():
    raise RuntimeError("This notebook kernel cannot access CUDA. ...")
DEVICE = torch.device("cuda:0")
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
```

Unlike T0, **M1 refuses to run on CPU** and raises an explicit error.
`set_float32_matmul_precision("high")` enables TF32 on Tensor Cores.

### Configuration

| Key | Value | Note |
|---|---|---|
| `split_seed` / `vocab_size` / `max_len` | `42` / `4000` / `64` | **identical to T0** |
| `batch_size` / `epochs` / `seeds` | `64` / `25` / `[1, 2]` | identical |
| `lr` / `weight_decay` / `label_smoothing` | `5e-4` / `0.01` / `0.1` | identical |
| `warmup` | `400` | **new** (T0 has none) |
| `dropout` | `0.3` | higher than T0 (0.1) |
| `beam` / `len_alpha` | `4` / `0.6` | identical |
| `d_model` | `512` | **2× T0** |
| `n_enc` / `n_dec` | `3` / `3` | identical |
| `d_state` / `d_conv` / `expand` | `16` / `4` / `2` | Mamba1 S6 parameters |
| `n_heads` | `8` | **cross-attention heads only** (not SSM heads) |

Helpful environment variables:
```bash
SMOKE=1            # d_model=64, epochs=3, seeds=[1], ...
CFG_OVERRIDE='{"dropout":0.2}'   # quick experiments without editing the file
SUBSET=2500        # shrink the dataset
N_TEST_EVAL=100    # evaluate on 100 test sentences
```
> ⚠️ **Code quirk:** lines `80-81` read `SUBSET` and `N_TEST_EVAL` with Smoke defaults,
> then lines `153-154` redefine them from the environment with default `0` (`None`), so the
> first values are overwritten. Passing them via environment variables still works because the
> second read also checks `os.environ`.

---

## 2 · Loading Shared Assets (Lines `99-168`)

```python
DATA_DIR = Path("shared_outputs")
required = [DATA_DIR / f"{s}.tsv" for s in ("train", "validation", "test")] + \
           [DATA_DIR / f"{s}_ids.jsonl" for s in ("train", "validation", "test")] + \
           [DATA_DIR / "shared.model"]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise FileNotFoundError("Run Machine_translation.ipynb first. Missing: " + ...)
```

The model does **no preprocessing and trains no tokenizer**: it loads `shared.model` and takes
`PAD, UNK, BOS, EOS, V` from it. This is central to a fair comparison.

---

## 3 · Dataset and Teacher Forcing (Lines `176-207`)

```python
def encode_pair(ar, en, L=CFG["max_len"]):
    src = sp.encode(ar)[:L - 1] + [EOS]
    tgt = sp.encode(en)[:L - 1]
    return src, [BOS] + tgt, tgt + [EOS]

class PairDS(Dataset):
    def __init__(self, pairs, drop_long=False):
        for ar, en in pairs:
            s, ti, to = encode_pair(ar, en)
            if drop_long and (len(sp.encode(ar)) >= CFG["max_len"]
                              or len(sp.encode(en)) >= CFG["max_len"]):
                continue
            self.items.append((s, ti, to))
```

- `train_ds = PairDS(train_pairs, drop_long=True)` → **drops** any pair whose Arabic or English
  encoding is `>= 64` tokens (avoids training on truncated clauses).
- `dev_ds` is not filtered.
- `pad_to()` pads to the longest sentence in the batch (`B × L`).
- `collate()` returns `(src, dec_in, dec_target)` as `LongTensor`s.

---

## 4 · The Heart of Mamba1: Selective SSM (S6) (Lines `203-242`)

### Mathematical idea

Instead of every token attending to all previous tokens ($O(L^2)$), an SSM maintains a
**hidden state $h_t$** updated one step at a time:

$$h_t = \exp(\Delta_t A) \odot h_{t-1} + (\Delta_t B_t)\, x_t$$
$$y_t = C_t\, h_t + D\, x_t$$

State shape: `[d_inner × d_state]`, where `d_inner = expand × d_model = 1024` and `d_state = 16`.

**Why "Selective" (S6)?**
$\Delta_t, B_t, C_t$ are **generated from the input $x_t$ itself**, not fixed constants: the model
decides per token whether to update its memory quickly or slowly (remember / forget selectively).
That is the key innovation that made Mamba competitive with Transformers.

The block also includes a **causal depth-wise convolution** (`d_conv = 4`) for local patterns,
a **SiLU gate**, and in/out projections.

### Wrapper in code

```python
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        self.config = MambaConfig(d_model=d_model, n_layers=1,
                                  d_state=d_state, d_conv=d_conv, expand_factor=expand)
        self.block = MambaSSMBlock(self.config)      # from mambapy

    def forward(self, x):                            # training: full sequence (B, L, d)
        return self.block(x)

    def init_state(self, batch_size, device):        # empty initial state
        inputs = torch.zeros(batch_size, self.config.d_inner,
                             self.config.d_conv - 1, device=device,
                             dtype=self.block.in_proj.weight.dtype)
        return None, inputs                          # (ssm_state=None, conv_state)

    def step(self, x, state):                        # inference: one token
        return self.block.step(x, state)
```

> **Design note:** the script does not implement S6 from scratch; it wraps `mambapy` (pure PyTorch)
> so it runs on any GPU without `selective_scan_cuda` or C++ compilation.
> (M2 implements SSD from scratch; M3 imports an external `mamba3.py` — see [Comparison](06-COMPARISON.md).)

![S6 vs SSD](../assets/ssm-vs-ssd.svg)

---

## 5 · Bidirectional Encoder + Padding-Safe Reversal (Lines `245-271`)

The problem: to run "Backward Mamba" you must reverse the sentence, **but reversing the whole
batch puts PAD at the front**, corrupting the scan.

The solution in code is elegant:

```python
def make_rev_idx(lengths, L):
    t = torch.arange(L, device=lengths.device).unsqueeze(0)   # (1, L)
    n = lengths.unsqueeze(1)                                  # (B, 1)
    return torch.where(t < n, n - 1 - t, t)                   # (B, L)

def reverse_padded(x, rev_idx):
    return torch.gather(x, 1, rev_idx.unsqueeze(-1).expand_as(x))
```

Example for a sentence with real length `n = 4` inside a batch of padded length `L = 8`:

![Padding-safe reversal](../assets/padding-reversal.svg)

- Real tokens (`t < n`): `idx[t] = n - 1 - t` ← reversed.
- PAD (`t >= n`): `idx[t] = t` ← stays at the end.
- **Involution:** reversal is its own inverse, so applying `reverse_padded` again after the
  backward scan realigns both directions.

```python
class BiMambaEncoderLayer(nn.Module):
    def forward(self, x, rev_idx):
        h = self.norm(x)                                              # Pre-LN
        f = self.fwd(h)
        b = reverse_padded(self.bwd(reverse_padded(h, rev_idx)), rev_idx)
        return x + self.drop(self.merge(torch.cat([f, b], dim=-1)))  # 2d → d + residual
```

> **Why bidirectional?** Understanding an Arabic word needs both left and right context
> (e.g. agreement, definiteness, emphasis). Plain Mamba is unidirectional, so the encoder runs
> two copies (`fwd` and `bwd`) and merges them with `Linear(2d → d)`.

---

## 6 · Hybrid Decoder (Lines `273-289`)

Mamba **has no built-in cross-attention**, so the code places one beside a causal Mamba block:

```python
class HybridDecoderLayer(nn.Module):
    def forward(self, x, mem, mem_pad):
        x = x + self.drop(self.mamba(self.norm1(x)))        # causal: no tgt_mask needed!
        a, _ = self.cross(self.norm2(x), mem, mem,
                          key_padding_mask=mem_pad, need_weights=False)
        return x + self.drop(a)

    def step(self, x, state, mem, mem_pad):                 # one token for beam search
        m, state = self.mamba.step(self.norm1(x), state)
        x = x + m
        a, _ = self.cross(self.norm2(x).unsqueeze(1), mem, mem,
                          key_padding_mask=mem_pad, need_weights=False)
        return x + a.squeeze(1), state
```

- **Note:** Mamba is causal by construction (each token only sees earlier tokens), so there is
  no `tgt_mask` unlike T0.
- `need_weights=False` avoids materializing the full attention matrix.
- `step()` bridges parallel training and sequential inference with identical weights:
  **O(1) per token**.

---

## 7 · Full `MambaNMT` and Weight Tying (Lines `297-333`)

```python
class MambaNMT(nn.Module):
    def __init__(self, vocab, c):
        self.emb = nn.Embedding(vocab, self.d, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, 0, self.d ** -0.5)
        self.enc = nn.ModuleList([BiMambaEncoderLayer(c) for _ in range(c["n_enc"])])
        self.dec = nn.ModuleList([HybridDecoderLayer(c) for _ in range(c["n_dec"])])
        self.enc_norm, self.dec_norm = nn.LayerNorm(self.d), nn.LayerNorm(self.d)

    def encode(self, src):
        pad = src.eq(PAD)
        lengths = (~pad).sum(1)
        rev = make_rev_idx(lengths, src.size(1))
        x = self.drop(self.emb(src) * math.sqrt(self.d))
        for layer in self.enc: x = layer(x, rev)
        return self.enc_norm(x), pad

    def decode(self, tgt_in, mem, mem_pad):
        x = self.drop(self.emb(tgt_in) * math.sqrt(self.d))
        for layer in self.dec: x = layer(x, mem, mem_pad)
        return self.dec_norm(x) @ self.emb.weight.t()      # ← Tied output!

    def step(self, tok, states, mem, mem_pad):             # incremental decoding
        x = self.emb(tok) * math.sqrt(self.d)
        new = []
        for layer, st in zip(self.dec, states):
            x, st = layer.step(x, st, mem, mem_pad); new.append(st)
        return self.dec_norm(x) @ self.emb.weight.t(), new
```

**No PositionalEncoding here** — the recurrence itself carries token order (unlike T0 and M3).
**Weight tying**: logits are computed as `dec_norm(x) @ emb.weight.T` instead of a separate
`Linear`, saving `4000 × 512 ≈ 2.05M` parameters and assuming Arabic and English share an
embedding space (justified by the shared BPE vocabulary).

---

## 8 · Sanity Checks (Lines `350-369`)

One of the smartest parts of the code: it proves the tricky pieces are correct.

```python
# 1) Padding test: sentence alone == sentence inside a batch with a longer sentence?
e_alone, _ = m.encode(a)
e_batch, _ = m.encode(ab)
d1 = (e_alone[0] - e_batch[0, :5]).abs().max().item()
assert d1 < 1e-4

# 2) Step test: token-by-token decode == full-sequence decode?
full = m.decode(tgt, mem, pad)
for t in range(tgt.size(1)):
    lg, states = m.step(tgt[:, t], states, mem, pad)
assert (full - torch.stack(outs, 1)).abs().max().item() < 1e-3
```

If the padding test fails, PAD leaks into the backward pass.
If the step test fails, cached inference state differs from training — a silent disaster in any SSM.

---

## 9 · Batched Beam Search with State Reordering (Lines `380-409`)

![Batched beam search](../assets/beam-search.svg)

Goal: run `(B × beam)` hypotheses in parallel using `step()` instead of re-running the decoder
from scratch.

```python
mem, mem_pad = model.encode(src)
mem, mem_pad = mem.repeat_interleave(beam, 0), mem_pad.repeat_interleave(beam, 0)  # B → B·beam
states = model.init_states(B * beam, dev)
tok = torch.full((B * beam,), BOS, device=dev)
scores = torch.zeros(B, beam, device=dev); scores[:, 1:] = -1e9  # only beam 0 alive at t=0
...
for _ in range(max_len):
    logits, states = model.step(tok, states, mem, mem_pad)
    logp = F.log_softmax(logits.float(), -1)
    logp[finished] = -1e9; logp[finished, PAD] = 0.0    # finished beams emit only PAD
    cand = (scores.reshape(-1, 1) + logp).view(B, beam * Vv)
    scores, idx = cand.topk(beam, dim=-1)
    flat = (base + idx // Vv).reshape(-1)               # which old beam was extended?
    tok = (idx % Vv).reshape(-1)
    seqs = torch.cat([seqs[flat], tok.unsqueeze(1)], 1)
    finished, lens = finished[flat], lens[flat]
    states = [(c[flat], s[flat]) for c, s in states]    # ← reorder cached SSM/conv states!
    lens = lens + (~finished).float()
    finished = finished | tok.eq(EOS)
    if finished.all(): break
best = (scores / lens.clamp(min=1).view(B, beam) ** alpha).argmax(1)
```

**The most important line:** `states = [(c[flat], s[flat]) for c, s in states]`.
Each new beam may descend from a different old beam, so **the hidden state must follow its
beam**, otherwise hypotheses get mixed up. This is the real Mamba advantage at inference:
we never recompute the past, we just carry its state forward.

`translate_texts()` sorts sentences by length before batching to reduce padding waste, then
restores the original order (`out[j] = ...`).

---

## 10 · Training, Optimizer, and LR Schedule (Lines `438-516`)

### Decay / no-decay parameter groups

```python
def make_optimizer(model):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or n.endswith("A_log") or n.endswith(".D") else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": CFG["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=CFG["lr"], betas=(0.9, 0.98))
```

Biases, LayerNorm (`ndim < 2`), and sensitive SSM parameters (`A_log`, `D`) get **no weight decay**
— standard Mamba practice.

### Warmup + Cosine Decay

![LR schedules](../assets/lr-schedules.svg)

```python
def lr_at(step, total):
    if step < CFG["warmup"]:
        return CFG["lr"] * (step + 1) / CFG["warmup"]       # linear 0 → 5e-4 over 400 steps
    p = (step - CFG["warmup"]) / max(1, total - CFG["warmup"])
    return CFG["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))  # cosine → 5e-5
```

### Training loop

```python
for ep in range(1, CFG["epochs"] + 1):
    for src, ti, to in loader:
        for gp in opt.param_groups: gp["lr"] = lr_at(step, total)
        lg = model(src, ti)
        loss = F.cross_entropy(lg.view(-1, lg.size(-1)), to.view(-1),
                               ignore_index=PAD, label_smoothing=CFG["label_smoothing"])
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    dl = dev_loss(model)
    HISTORY.setdefault(seed, []).append((ep, run / cnt, dl))
    if dl < best:
        torch.save(dict(cfg=CFG, vocab=V, state=model.state_dict(), dev_loss=dl, epoch=ep), ckpt)
```

`dev_loss` averages **loss per non-PAD token** (`tot / n`), making epoch-to-epoch comparisons
more accurate than a batch mean. After training, a fresh model is built and the best checkpoint
is loaded (`best-dev`).

---

## 11 · Extended Evaluation and Plots (Lines `519-751`)

### Results table and error analysis (Cell 21)
- Mean and std of BLEU across seeds 1 and 2, mean `ms/sentence`, peak GPU memory, training time.
- **BLEU by reference length**: buckets `(1-4)`, `(5-8)`, `(9-12)`, `(13+)` words — shows where
  the model struggles.
- **8 worst sentences** (lowest sentence BLEU) and **4 best sentences** for manual inspection.

### Shared Evaluation Core (Cells 25-26)
Copied **verbatim** into M1, M2, and M3 (see [Overview](01-OVERVIEW.md#6--evaluation-how-do-we-know-a-model-is-good)):

![Evaluation toolkit](../assets/eval-metrics.svg)

```python
def bootstrap_bleu_ci(hyps, refs, n_boot=200, seed=0):
    rng = np.random.RandomState(seed); n = len(hyps); scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        scores.append(sacrebleu.corpus_bleu([hyps[i] for i in idx],
                                            [[refs[i] for i in idx]]).score)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
```

### Plots (Cell 28)
`make_plots()` produces a 2×2 dashboard:
1. train/dev curves per seed + dotted line at the best dev epoch (overfitting check).
2. bar chart of BLEU by reference-length bucket.
3. scatter of hypothesis length vs reference length + `y = x` line + `R²`.
4. histogram of per-sentence BLEU + mean line.

`plot_metric_bars()` draws BLEU / chrF / TER per seed with a mean line.

---

## 12 · Inference from a Saved Checkpoint (Lines `557-573`)

```python
def load_m1(ckpt_path=None, spm_path=str(DATA_DIR / "shared.model")):
    ck = torch.load(ckpt_path, map_location=DEVICE)
    m = MambaNMT(ck["vocab"], ck["cfg"]).to(DEVICE)
    m.load_state_dict(ck["state"])
    return m.eval()

def translate(text_ar, model):
    t0 = time.time()
    return translate_texts(model, [text_ar])[0], time.time() - t0
```

Checkpoint format: `{"cfg": CFG, "vocab": V, "state": state_dict, "dev_loss":..., "epoch":...}`.
The GUI in this repo reads exactly this format (see [07 · GUI](07-GUI.md)).

---

## ⚠️ Critical Notes & Gotchas

1. **CUDA required:** unlike T0, M1 raises `RuntimeError` without a GPU.
2. **Cell 9 comment says "written from scratch"** but the code calls `mambapy` — accurate wording is
   "thin wrapper around the pure-PyTorch `mambapy` S6 implementation".
3. **`read_pairs` is redefined twice inside the seed loop** (lines `494-501` and `503-510`):
   harmless shadowing, but untidy.
4. **Cell 22 comment mentions `spm.model` / `spm.vocab` inside `m1_outputs/`:** inaccurate; the
   tokenizer actually lives at `shared_outputs/shared.model`.
5. **`normalize_ar(text)` at line `377` is just `text.strip()`** (unlike T0's full normalizer) —
   fine because `shared_outputs/` was already normalized, but raw external input is not cleaned.
6. **Comparison with T0 is not 100% controlled:** M1 drops long sentences (`drop_long=True`)
   while T0 truncates them; `d_model` differs (512 vs 256), dropout differs (0.3 vs 0.1), and
   there is warmup. So a BLEU difference is **not purely architectural** — state this in the report.
7. **M1's real strength:** the `step()` test and state reordering in beam search are what make
   inference O(1) per token, not just a theoretical claim.

---

**[← T0](02-T0-TRANSFORMER.md)** · **[Next: M2 · BiMamba2](04-M2-BIMAMBA2.md)**
