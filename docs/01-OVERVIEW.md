# 02 · Overview: What Are We Actually Doing?

[← Reading Guide](00-GUIDE.md) · [Next: T0 in Detail](02-T0-TRANSFORMER.md) · [Comparison](06-COMPARISON.md)

## The Idea in Two Lines

We want an **Arabic → English Translator**. To choose the best architecture, we trained four
different models on **the same data, split, tokenizer, and evaluation setup**, changing only the
"block" that reads the sentence and generates the translation:

| Script | What changed |
|---|---|
| `T0` | Classic **Self-Attention** block (the original Transformer) |
| `M1` | **Mamba1 / S6** block (Selective State Space Model) |
| `M2` | **Mamba2 / SSD** block (a simpler, faster SSM formulation) |
| `M3` | **Mamba3** block (from an external repo) + PositionalEncoding + FFN |

![Shared data pipeline](../assets/pipeline.svg)

---

## 1 · Data: Where It Comes From and How It's Split

Every script uses the same source (T0 lines `72-73`; M1/M2/M3 consume its outputs):

```python
DATA_PATH = Path("ara_.txt")
DATA_URL = "https://raw.githubusercontent.com/SamirMoustafa/nmt-with-attention-for-ar-to-en/master/ara_.txt"
```

`ara_.txt` contains lines formatted **`AR\tEN`** or **`EN\tAR`** — the column order is not guaranteed!
T0 (lines `101-117`) therefore detects the direction of each line itself:

```python
AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_LETTER      = re.compile(r"[\u0600-\u06FF]")

def normalize_ar(text):
    text = unicodedata.normalize("NFKC", text)
    text = AR_DIACRITICS.sub("", text)      # strip diacritics
    text = text.replace("\u0640", "")       # strip Tatweel (ـ)
    text = re.sub("[إأآٱ]", "ا", text)       # unify alef variants
    text = text.replace("ى", "ي")            # unify yeh variants
    text = text.replace("؟", "?").replace("،", ",").replace("؛", ";")
    return re.sub(r"\s+", " ", text).strip()
```

> **Detail:** the actual code at line `93` is `re.sub(r"\s+", " ", text).strip()`.
> It also normalizes Arabic punctuation to ASCII, strips tashkeel, and maps `إ/أ/آ/ٱ → ا` and `ى → ي`.
> English only gets `NFKC` + whitespace collapsing (`normalize_en`, line `95`).

After normalization:

```python
pairs = list(dict.fromkeys(pairs))   # remove duplicates, preserve order
indices = np.random.RandomState(42).permutation(len(pairs))
train_end = int(0.8 * len(pairs))
validation_end = train_end + int(0.1 * len(pairs))
```

| Split | Ratio | Output files |
|---|---|---|
| `train` | 80% | `shared_outputs/train.tsv` + `train_ids.jsonl` |
| `validation` (dev) | 10% | `shared_outputs/validation.tsv` + `validation_ids.jsonl` |
| `test` | 10% | `shared_outputs/test.tsv` + `test_ids.jsonl` |

**Why is `split_seed = 42` fixed?** So that after T0 runs once, every model sees **the exact same
sentences**, and any difference in BLEU is due to the architecture rather than the data.
This is rule #1 of a fair comparison.

---

## 2 · Shared Tokenizer: SentencePiece BPE

T0 (lines `135-154`) builds a corpus from **training sentences only** (Arabic and English together),
then trains a **single shared vocabulary**:

```python
spm.SentencePieceTrainer.train(
    input=str(corpus_path),
    model_prefix=str(OUTPUT_DIR / "shared"),
    vocab_size=4000,
    model_type="bpe",
    character_coverage=1.0,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    minloglevel=2,
)
```

| ID | Token | Purpose |
|---|---|---|
| `0` | `<pad>` | batch padding |
| `1` | `<unk>` | unknown piece |
| `2` | `<s>` | beginning of sequence (BOS) |
| `3` | `</s>` | end of sequence (EOS) |

`V = tokenizer.get_piece_size()` = 4000 (or 800 under `SMOKE=1`).
The resulting `shared_outputs/shared.model` is loaded by M1 (line `149`), M2 (line `156`),
and M3 (line `210`).

**Why is a shared vocabulary useful?**
It allows tying the input embedding and output projection (used in M1/M2), and gives all four
models an identical output logit dimension.

---

## 3 · Turning Sentences into Tensors (Teacher Forcing)

The common idea: the decoder learns to predict the next token from the previous ones.

```text
Arabic  : [a₁, a₂, ..., aₙ, EOS]                 ← src
English : [e₁, e₂, ..., eₘ, EOS]                 ← target
decoder input  = [BOS, e₁, ..., eₘ₋₁]            ← tgt_in  (shifted right)
decoder target = [e₁, ..., eₘ, EOS]              ← tgt_out (what to predict)
```

**However, the details differ slightly across scripts** (important before comparing numbers):

| Script | Source of `src` | Long sentences |
|---|---|---|
| **T0** (`200-202`) | `src_ids[:max_len-1] + [EOS]` (from `*_ids.jsonl`) | **truncated** |
| **M1 / M2** (`176-199`) | `sp.encode(ar)[:L-1] + [EOS]` (from `*.tsv`) | **entire pair dropped** in training (`drop_long=True` if either side `>= max_len`) |
| **M3** (`264-295`) | `[BOS] + ids[:max_len-2] + [EOS]` (from `*.tsv`) | **truncated**, and adds `BOS` to the source too |

> **Note:** M1/M2 load `*_ids.jsonl` as well but actually encode from `*.tsv` using `sp`;
> M3 uses its own `TranslationDataset` that prepends `BOS` to both sides.

---

## 4 · Training: The Common Recipe

![Learning-rate schedules](../assets/lr-schedules.svg)

| Component | T0 | M1 / M2 | M3 |
|---|---|---|---|
| Optimizer | AdamW | AdamW (decay / no-decay groups) | AdamW |
| LR | `5e-4` **constant** | `5e-4` + warmup 400 + cosine → `5e-5` | `5e-4` + warmup 20 + cosine → `5e-5` |
| Weight decay | `0.01` | `0.01` (excludes bias / LayerNorm / `A_log` / `D` / `dt_bias`) | `0.01` |
| Loss | `CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)` | same | same (`reduction="sum"`, divided by token count) |
| Grad clipping | `1.0` | `1.0` | `1.0` |
| Epochs | 25 | 25 | 25 (`EPOCHS = 1` smoke first, then 25) |
| Seeds actually run | `[1, 2]` | `[1, 2]` | `SEEDS=[1,2]` defined but **only seed 1 is trained** |
| Best checkpoint | lowest `dev loss` | lowest `dev loss` | lowest `val loss` |

**Label smoothing = 0.1** stops the model from becoming 100% confident in the gold token by
spreading 10% of the probability mass over the rest of the vocabulary; this reduces overfitting
and usually helps BLEU.

---

## 5 · Decoding: Beam Search

All four scripts use `beam = 4`, `max_len = 64`, and length normalization `length ** 0.6`
when selecting the final hypothesis:

```python
score_norm = cumulative_log_prob / (length ** 0.6)
```

![Beam search](../assets/beam-search.svg)

There are **two different implementations**:

1. **M1 / M2 (advanced):** encode the source **once**, repeat memory `beam` times, call
   `model.step()` with cached SSM states, and reorder states at every step. This exploits
   Mamba's real advantage: **O(1) per generated token**.
2. **T0 / M3 (simple):** at every step, for every beam, call `model(...)` on the full prefix
   from scratch (no KV-cache or SSM cache). Easier to read, slower to run.

---

## 6 · Evaluation: How Do We Know a Model Is "Good"?

![Evaluation toolkit](../assets/eval-metrics.svg)

- **T0:** reports only corpus BLEU per seed + mean and std (`t0_results.json`).
- **M1 / M2 / M3:** include an identical **Shared Evaluation Core** pasted into all three
  (M1 `596-634`, M2 `659-697`, M3 `1116-1154`):

| Metric | Measures | Better |
|---|---|---|
| **BLEU** | 1–4 gram overlap with the reference + brevity penalty | higher |
| **95% CI of BLEU** | bootstrap over 200 resamples of test sentences | narrower |
| **chrF** | character n-gram F-score (more forgiving of morphology) | higher |
| **TER** | edits (insert/delete/substitute/shift) to reach the reference | lower |
| **Length R²** | how well hypothesis length predicts reference length (a number!) | closer to 1 |
| **Perplexity** | `exp(mean NLL)` on test tokens under teacher forcing | lower |
| **Token accuracy** | % of reference tokens guessed top-1 | higher |
| **Exact match** | % of sentences matching the reference exactly | higher |

> **Scientific caveat stated in the code itself:** `R²` is a regression metric, so it cannot be
> applied to words. Its honest use here is on a numeric property: **sentence length in words**.
> Always call it **Length R²**, never "translation R²".

---

## 7 · Output Directory Map

| Script | Output directory | Key files |
|---|---|---|
| T0 | `shared_outputs/` + `t0_outputs/` | `shared.model`, `*.tsv`, `*_ids.jsonl`, `t0_seed*.pt`, `t0_results.json` |
| M1 | `m1_outputs/` | `m1_seed*.pt`, `m1_eval_results.json`, `m1_plots.png`, `m1_metric_bars.png` |
| M2 | `m2_outputs/` | `m2_seed*.pt`, `m2_eval_results.json`, `m2_plots.png`, `m2_metric_bars.png` |
| M3 | `m3_cpu/` + `m3_cpu_outputs/` | `mamba3.py`, `best_mamba3_nmt.pt`, `m3_eval_results.json`, `m3_plots.png` |

> All of these are in `.gitignore` because they are runtime artifacts, not source files.

---

## Next

Start with **[T0 · Transformer in Detail](02-T0-TRANSFORMER.md)** because T0 creates `shared_outputs/`,
then continue with M1 → M2 → M3.
