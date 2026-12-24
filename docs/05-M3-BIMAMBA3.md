# 06 · M3 — BiMamba3 + PE + FFN in Detail

[← M2](04-M2-BIMAMBA2.md) · [Full Comparison](06-COMPARISON.md) · [GUI Guide](07-GUI.md)

## 🪪 File Card

| | |
|---|---|
| **Script** | [`codes/M3_BiMamba3_NMT_with_eval.py`](../codes/M3_BiMamba3_NMT_with_eval.py) |
| **Origin** | Converted from `M3_BiMamba3_NMT_with_eval.ipynb` (33 cells) |
| **Lines** | 1,267 (longest script in the set) |
| **Title** | BiMamba3 NMT with eval |
| **Architecture** | Encoder: Fwd + Bwd `Mamba3` + **PositionalEncoding** + **GELU FFN** · Decoder: `Mamba3` + Cross-Attn + **GELU FFN** + PE |
| **Block** | **External**: downloads `mamba3.py` from `BarryWangQwQ/Mamba-3` at runtime |
| **Outputs** | `mamba3_cpu/mamba3.py` + `m3_cpu_outputs/best_mamba3_nmt.pt` + `m3_eval_results.json` + `m3_plots.png` |

![M3 architecture](../assets/m3-bimamba3.svg)

> **One-line summary vs M1/M2:** M3 is the **most Transformer-like** of the three Mamba variants
> (it adds PositionalEncoding + FFN like T0), replacing self-attention with `Mamba3`,
> but it is **less mature in inference efficiency and fair-comparison protocol**
> (see Critical Notes at the end).

---

## 🗺️ Code Map (33 Cells)

| Cell | Lines | Responsibility |
|---|---|---|
| Cell 1-2 | `4-9` | `%pip install` commands (mamba from state-spaces, sentencepiece, sacrebleu, einops) |
| Cell 3 | `11-24` | **Downloads `mamba3.py`** from GitHub to `mamba3_cpu/` |
| Cell 4 | `26-52` | Forward test of `Mamba3(d_model=64, d_state=16, expand=2, headdim=32, ngroups=1, is_mimo=False)` |
| Cell 5 | `54-94` | Backward test: `MSELoss` + `loss.backward()` + gradient count |
| Cell 7 | `99-151` | `SEEDS=[1,2]`, CUDA requirement, `CFG`, `set_seed` |
| Cell 8 | `153-233` | Load `shared_outputs/` + `SUBSET` / `N_TEST_EVAL` + aliases for IDs |
| Cell 9-11 | `235-244` | Cells intentionally omitted (preprocessing done in T0) |
| Cell 12 | `246-349` | `TranslationDataset` + `collate_fn` + DataLoaders + first-batch shape print |
| Cell 13 | `351-507` | `PositionalEncoding` + `Mamba3EncoderBlock` + `Mamba3Encoder` |
| Cell 14 | `509-621` | `Mamba3DecoderBlock` + `Mamba3Decoder` |
| Cell 15 | `623-687` | `Mamba3NMT` + parameter count |
| Cell 16 | `689-716` | Forward pass test and `logits` shape assertion |
| Cell 17-18 | `718-774` | `criterion` + `optimizer` + `lr_at` (duplicated twice!) + `run_epoch` |
| Cell 19 | `776-836` | **Smoke training**: 1 epoch + save `best_mamba3_nmt.pt` |
| Cell 20 | `838-873` | **Causality test**: changing future tokens must not change past predictions |
| Cell 21 | `875-919` | **Full training**: 25 epochs + `history` + best-val checkpoint |
| Cell 22 | `921-942` | Load best checkpoint + compute `test_loss` |
| Cell 23 | `944-950` | Load `shared_outputs/shared.model` |
| Cell 24 | `952-1024` | `beam_search()` (unbatched, no cache) |
| Cell 25 | `1026-1037` | Translate a sample sentence |
| Cell 26 | `1039-1091` | Generate translations for the entire test set + `sacrebleu.corpus_bleu` |
| Cell 27-28 | `1093-1182` | Shared Evaluation Core + `teacher_forced_metrics` + `m3_eval_results.json` |
| Cell 29-31 | `1184-1257` | matplotlib plots (2×2) — `plot_metric_bars` is defined but **never called** |
| Cell 32-33 | `1259-1267` | Fair-comparison checklist + print `SEEDS = [1, 2]` |

---

## 1 · Installing and Obtaining the Mamba3 Block (Lines `4-94`)

### a) Dependencies

```python
# %pip install --no-build-isolation git+https://github.com/state-spaces/mamba.git
# %pip install sentencepiece sacrebleu
# %pip install einops
```

### b) Runtime download of external code

```python
url = "https://raw.githubusercontent.com/BarryWangQwQ/Mamba-3/main/mamba3.py"
os.makedirs("mamba3_cpu", exist_ok=True)
urllib.request.urlretrieve(url, "mamba3_cpu/mamba3.py")
sys.path.insert(0, os.path.abspath("mamba3_cpu"))
from mamba3 import Mamba3
```

> ⚠️ **Reproducibility concern:** the block is pulled from branch `main` **without pinning a
> commit**, so if `mamba3.py` changes on GitHub the results may change. Save a local copy next
> to the script or pin a commit.

### c) Pre-training tests (Cells 4-5)

```python
model = Mamba3(d_model=64, d_state=16, expand=2, headdim=32,
               ngroups=1, is_mimo=False).to(device)
x = torch.randn(2, 20, 64, device=device)
y = model(x)
assert y.shape == x.shape

# backward test
loss = nn.MSELoss()(output, target)
loss.backward()
grad_count = sum(p.grad is not None for p in model.parameters())
assert grad_count > 0
```

These verify that `Mamba3` runs on the device and propagates gradients before long training.
`is_mimo=False` selects **SISO** (Single-Input Single-Output) rather than multi-input MIMO mode.

---

## 2 · `CFG` (Lines `114-142`)

```python
SEEDS = [1, 2]; SEED = SEEDS[0]
CFG = {
    "seed": SEED, "vocab_size": 4000, "max_len": 64,
    "batch_size": 16,                             # ← much smaller than 64 in T0/M1/M2
    "epochs": 3 if SMOKE else 25,
    "warmup": 20,                                 # ← much smaller than 400
    "learning_rate": 5e-4, "weight_decay": 0.01,
    "dropout": 0.3, "label_smoothing": 0.1,
    "d_model": 128,                               # ← smaller than 512 in M1/M2
    "n_encoder_layers": 3, "n_decoder_layers": 3,
    "d_state": 16, "expand": 2, "headdim": 32,
    "ngroups": 1, "is_mimo": False,
    "beam_size": 4,
}
```

| Parameter | T0 | M1 / M2 | M3 | Why different? |
|---|---|---|---|---|
| `d_model` | 256 | 512 | **128** | `mamba3.py` is heavier in memory, so the model was shrunk |
| `batch_size` | 64 | 64 | **16** | same reason (VRAM) |
| `warmup` | — | 400 | **20** | smaller batch → more steps per epoch |
| `n_heads` (cross-attn) | 8 (CFG) | 8 (CFG) | **4 (hardcoded in `Mamba3NMT`)** | absent from `CFG` |
| `PositionalEncoding` | ✅ | ❌ | ✅ | M3 adds PE |
| `FFN` per block | ✅ (ReLU, 4d) | ❌ | ✅ (GELU, 4d) | M3 is closer to Transformer |

---

## 3 · Dataset and Collate (Lines `255-331`)

**Clear difference from M1/M2:** both `src` and `tgt` receive `BOS` at the front:

```python
def encode(self, text):
    ids = self.tokenizer.encode(text, out_type=int)
    ids = [BOS_ID] + ids[:self.max_len - 2] + [EOS_ID]
    return torch.tensor(ids, dtype=torch.long)

def collate_fn(batch):
    ...
    tgt_input  = tgt[:, :-1]       # BOS + tokens
    tgt_output = tgt[:, 1:]        # tokens + EOS
    return {"src": src, "tgt_input": tgt_input, "tgt_output": tgt_output,
            "src_padding_mask": src.eq(PAD_ID),
            "tgt_padding_mask": tgt_input.eq(PAD_ID)}
```

Uses `pad_sequence` (like T0) and returns a **dict** (unlike M1/M2's tuple).
`tgt_padding_mask` is returned but **not actually used** in training (the loss uses `ignore_index=PAD_ID`).

---

## 4 · PositionalEncoding (Lines `362-383`)

Same sin/cos idea as T0, with `dropout`, `max_len=512`, and slicing
`div_term[:d_model // 2]` for the cosine terms:

```python
pe = torch.zeros(1, max_len, d_model)
pe[0, :, 0::2] = torch.sin(position * div_term)
pe[0, :, 1::2] = torch.cos(position * div_term[:d_model // 2])
```

> **Design paradox:** M1 and M2 need no PE because their recurrence carries order.
> M3 adds PE even though `Mamba3` is also an SSM — making it a hybrid closer to the Transformer.
> Whether that helps or hurts is not isolated by an ablation inside this code.

---

## 5 · `Mamba3EncoderBlock` (Lines `386-472`)

Structure (Pre-LN like M1/M2 + FFN like T0):

```text
x → LayerNorm1 → [ Forward Mamba3(→)  +  Backward Mamba3(←) ]
                 → concat(2d) → Linear(2d→d) → dropout → +residual
                 → masked_fill(PAD → 0)
                 → LayerNorm2 → FFN(d → 4d → GELU → d) → dropout → +residual
```

### Safe PAD reversal (Lines `437-455`)

Here is a notable implementation difference from M1/M2: instead of vectorized `torch.gather`,
M3 uses a **Python loop over batch rows**:

```python
backward_input = x_norm.clone()
for i, length in enumerate(lengths.tolist()):
    valid_length = int(length)
    backward_input[i, :valid_length] = torch.flip(x_norm[i, :valid_length], dims=[0])
backward_output = self.backward_mamba(backward_input)
backward_output = backward_output.clone()
for i, length in enumerate(lengths.tolist()):
    backward_output[i, :valid_length] = torch.flip(backward_output[i, :valid_length], dims=[0])
```

- **Functionally correct** (same idea as `make_rev_idx`, different method).
- **Slower** because `.tolist()` triggers a CPU sync per batch and a Python loop iterates over rows.
- `x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)` zeros out PAD after merging directions
  so FFN and LayerNorm are not affected by padding.

`Mamba3Encoder` (lines `475-504`): `embedding * sqrt(d)` → `PositionalEncoding` →
`masked_fill(PAD=0)` → 3 `Mamba3EncoderBlock`s → `LayerNorm`.

---

## 6 · `Mamba3DecoderBlock` and `Mamba3Decoder` (Lines `511-618`)

```python
x = residual + dropout(self.mamba(self.norm1(x)))                    # Causal Mamba3
a, _ = self.cross_attention(query=self.norm2(x), key=encoder_output,
                            value=encoder_output,
                            key_padding_mask=src_padding_mask, need_weights=False)
x = residual + dropout(a)
x = x + dropout(self.feed_forward(self.norm3(x)))                    # GELU FFN 4×d
```

`Mamba3Decoder` adds `PositionalEncoding` and uses a **separate
`output_projection = nn.Linear(d_model, vocab_size)`** (no weight tying, unlike M1/M2).
In `Mamba3NMT` (line `647`), the cross-attention head count is hardcoded to `n_heads=4`.

---

## 7 · `run_epoch` and LR Schedule (Lines `725-811`)

```python
criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID,
                                label_smoothing=CFG["label_smoothing"], reduction="sum")
optimizer = optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                        weight_decay=CFG["weight_decay"])
LR_STEP = 0
LR_TOTAL_STEPS = CFG["epochs"] * max(1, len(train_loader))
```

![LR schedules](../assets/lr-schedules.svg)

- `lr_at(step)`: linear warmup for 20 steps, then cosine decay to 10% (`5e-5`).
- `run_epoch()`: accumulates `loss_sum` and `valid_tokens`, returning **loss per token**
  (accurate, like `dev_loss` in M1/M2).
- `clip_grad_norm_(..., max_norm=1.0)` before `optimizer.step()`.
- `LR_STEP` is a **global** counter that continues from smoke training into full training
  (it is not reset).

---

## 8 · Causality Test (Lines `840-873`)

```python
modified_tgt = tgt.clone()
modified_tgt[:, test_position:] = torch.randint(low=4, high=VOCAB_SIZE, ...)
difference = (original_logits[:, :test_position, :] -
              modified_logits[:, :test_position, :]).abs().max().item()
print("Causality test passed!" if difference < 1e-5 else "Causality test failed!")
```

Idea: if we change tokens from position 3 onward, **no prediction before position 3 should
change**. This proves the decoder is causal (never looks ahead) even without an explicit
`tgt_mask`.
> Note: the script only **prints** pass/fail; it does **not `assert`** (unlike M1/M2 which halt on failure).

---

## 9 · Training: Smoke then Full (Lines `877-942`)

### Smoke (Cell 19)
`EPOCHS = 1`, saves `best_mamba3_nmt.pt` and prints "Training smoke test completed".

### Full (Cell 21)
```python
EPOCHS = CFG["epochs"]          # 25
for epoch in range(EPOCHS):
    train_loss = run_epoch(model, train_loader, training=True)
    val_loss   = run_epoch(model, val_loader, training=False)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    print(f"\nEpoch {epoch + 2}/{EPOCHS + 1}")     # ← +2 because the smoke epoch came first
    if val_loss < best_val_loss:
        torch.save({"epoch": epoch + 2, "model_state_dict": ...,
                    "optimizer_state_dict": ..., "val_loss": ..., "config": CFG}, BEST_MODEL_PATH)
```

> **Attention:** the model is **not re-initialized** before full training, so it continues from
> the smoke-trained weights rather than from scratch, and `LR_STEP` keeps increasing.
> This is likely intentional ("continue training") but must be reported honestly.

Cell 22 then loads the best checkpoint and computes `test_loss` (teacher-forced loss on test).

---

## 10 · Beam Search and Test Evaluation (Lines `956-1091`)

```python
def beam_search(model, sentence, sp, beam_size=4, max_len=CFG["max_len"], alpha=0.6):
    src_ids = [BOS_ID] + sp.encode(sentence, out_type=int) + [EOS_ID]
    beams = [([BOS_ID], 0.0, False)]
    for _ in range(max_len - 1):
        for tokens, score, finished in beams:
            tgt = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
            logits = model(src, tgt, src_padding_mask)    # ← full model re-run per beam!
            log_probs = F.log_softmax(logits[0, -1], dim=-1)
            top_scores, top_ids = torch.topk(log_probs, beam_size)
        beams = sorted(candidates, key=normalized_score, reverse=True)[:beam_size]
        if all(beam[2] for beam in beams): break
    best_tokens = beams[0][0]
    return sp.decode([t for t in best_tokens if t not in (PAD_ID, BOS_ID, EOS_ID)])
```

**Comparison:**

| | M1 / M2 | M3 |
|---|---|---|
| Encoder | once | once per beam/step (inside `model(...)`) |
| Decoder | `step()` with cached state | recomputed from scratch |
| Parallelism | `(B × beam)` in one batch | one sentence, Python loops |

Cell 26 iterates over `test_loader`, decodes source token IDs with `sp.decode` and then
**re-encodes them inside `beam_search`**, and computes `sacrebleu.corpus_bleu(hypotheses, [references])`.
Its `references` are decoded from `tgt_output` (i.e. passed through the tokenizer), whereas
M1/M2 compare against raw English strings from `*.tsv` → **a small BLEU-protocol difference
between M3 and the others**.

---

## 11 · Extended Evaluation and Plots (Lines `1093-1257`)

Same Shared Evaluation Core as M1/M2 + `teacher_forced_metrics(model, test_loader)` +
`m3_eval_results.json`.
Plots: only `make_plots(hypotheses, references, ..., hist, "m3_cpu_outputs/m3_plots.png")` (2×2);
`plot_metric_bars` is defined but **never called** because M3 has no `all_eval` across seeds.

---

## ⚠️ Critical Notes & Gotchas (Very Important for the Report)

1. **Only one seed actually trained:** although `SEEDS = [1, 2]` at line `114` is printed in Cell 33
   as "Required fair-comparison seeds", the code **has no seed loop** and uses `SEED = SEEDS[0]`
   only. M3 therefore does not follow the 2-seed mean/std protocol used by M1/M2.
2. **Unpinned external download:** `mamba3.py` is fetched from `main` at runtime, so the version
   is not guaranteed.
3. **Very different scale:** `d_model=128`, `batch_size=16`, `warmup=20` vs `512 / 64 / 400` in
   M1/M2. Any difference vs M1/M2 is **not solely due to the block type** but also model capacity.
4. **PositionalEncoding + FFN:** makes M3 more Transformer-like, opposite to M1/M2's choice to
   drop PE and FFN.
5. **Python-loop reversal:** functionally correct but slower than M1/M2's vectorized `torch.gather`.
6. **No `step()` / cache:** beam search is substantially slower than M1/M2.
7. **Duplicate `criterion` / `optimizer` definitions in Cells 17 and 18:** resets optimizer state
   before `run_epoch` (harmless before training starts, but untidy).
8. **`n_heads=4` hardcoded** in `Mamba3NMT`, not in `CFG`; changing it requires editing the class.
9. **Causality test has no `assert`:** prints "passed/failed" without halting.
10. **Output folder is named `m3_cpu_outputs`** even though the script requires CUDA.
11. **`plot_metric_bars` unused** and no cross-seed comparison.
12. **`tqdm` dependency:** imported in Cell 26 without an auto-install fallback → must be
    pre-installed.

---

**[← M2](04-M2-BIMAMBA2.md)** · **[Next: Full Comparison](06-COMPARISON.md)**
