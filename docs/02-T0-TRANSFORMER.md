# 03 · T0 — Transformer Baseline in Detail

[← Overview](01-OVERVIEW.md) · [Next: M1](03-M1-BIMAMBA1.md) · [All Reports](../README.md)

## 🪪 File Card

| | |
|---|---|
| **Script** | [`codes/Machine_translation_gpu_full_run.py`](../codes/Machine_translation_gpu_full_run.py) |
| **Origin** | Converted from `Machine_translation_gpu_full_run.ipynb` (13 cells) |
| **Lines** | 432 |
| **Roles** | (1) creates `shared_outputs/` for the whole project, (2) trains the Transformer baseline, (3) evaluates with sacreBLEU |
| **Architecture** | Encoder–Decoder Transformer: 3 encoder + 3 decoder layers, `d_model=256` |
| **Outputs** | `shared_outputs/*` + `t0_outputs/t0_seed{1,2}.pt` + `t0_results.json` |

![T0 architecture](../assets/t0-transformer.svg)

---

## 🗺️ Code Map (Cell / Line by Line)

| Cell | Lines | Responsibility |
|---|---|---|
| Cell 1 | `4-6` | Title: T0 Transformer Baseline for Arabic-to-English NMT |
| Cell 3 | `11-78` | Imports, GPU/CPU selection, `SMOKE`, `CFG`, output folders |
| Cell 5 | `83-173` | Cleaning, column-direction detection, 80/10/10 split, SentencePiece BPE training, `*_ids.jsonl` |
| Cell 7 | `178-288` | `TranslationDataset` + `collate` + `PositionalEncoding` + layer classes + `Transformer` |
| Cell 9 | `293-353` | `set_seed` + `train_seed`: teacher forcing, AdamW, best-checkpoint saving |
| Cell 11 | `358-420` | `beam_search` + `evaluate_seed` + per-seed BLEU and `t0_results.json` |
| Cell 13 | `425-432` | `translate(arabic_text)` inference helper + sample sentence |

---

## 1 · Setup and Configuration (Lines `12-78`)

### Device and smoke mode

```python
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True

SMOKE = os.environ.get("SMOKE", "0") == "1"
SEEDS = [1] if SMOKE else [1, 2]
```

- `cudnn.benchmark = True`: lets cuDNN benchmark algorithms once and pick the fastest.
- `SMOKE=1`: a quick "does it run?" configuration (vocab 800, `max_len=32`, `batch_size=32`,
  `epochs=2`, `d_model=64`, 1+1 layers, single seed) that finishes in minutes on CPU.

### Automatic dependency installation

Lines `17-38` try importing `torch / sentencepiece / sacrebleu` and call `pip install` if missing
(for PyTorch it points at the `cu130` wheel index).
> **Note:**auto-install assumes internet access and a compatible OS; installing
> `requirements.txt` up front is cleaner (see [08 · Running](08-RUNNING.md)).

### Full `CFG` (Lines `50-66`)

| Key | Value | Meaning |
|---|---|---|
| `split_seed` | `42` | fixed dataset split seed (shared by all models) |
| `vocab_size` | `4000` | shared SentencePiece BPE vocabulary |
| `max_len` | `64` | maximum tokens per sentence |
| `batch_size` | `64` | batch size |
| `epochs` | `25` | training epochs per seed |
| `learning_rate` | `5e-4` | AdamW LR (**constant**, no warmup) |
| `weight_decay` | `0.01` | L2 regularization |
| `dropout` | `0.1` | lower than M1/M2/M3 (0.3) |
| `label_smoothing` | `0.1` | label smoothing |
| `beam_size` | `4` | beam width |
| `d_model` | `256` | embedding dimension |
| `n_heads` | `8` | attention heads (32 dims each) |
| `n_encoder_layers` / `n_decoder_layers` | `3` / `3` | layer counts |
| `d_ff` | `1024` | FFN hidden dimension (4 × d_model) |

---

## 2 · Data and Tokenizer (Lines `84-173`)

This is the most important section because **all other scripts depend on it**.

### a) Column-direction detection (Lines `101-116`)

```python
first, second = fields[0], fields[1]
if AR_LETTER.search(second) and not AR_LETTER.search(first):
    arabic, english = second, first
else:
    arabic, english = first, second
    if not AR_LETTER.search(arabic):
        arabic, english = english, arabic
arabic, english = normalize_ar(arabic), normalize_en(english)
if arabic and english:
    pairs.append((arabic, english))
pairs = list(dict.fromkeys(pairs))
```

The logic identifies which column contains Arabic characters, normalizes both sides, drops empty
pairs, and removes duplicates while preserving order (`dict.fromkeys` unlike `set`).

### b) Deterministic split (Lines `119-133`)

```python
indices = np.random.RandomState(CFG["split_seed"]).permutation(len(pairs))
train_end = int(0.8 * len(pairs))
validation_end = train_end + int(0.1 * len(pairs))
```

Writes `train.tsv`, `validation.tsv`, `test.tsv`, `tokenizer_train.txt`, and later `*_ids.jsonl`.

### c) Shared BPE training (Lines `140-154`)

```python
spm.SentencePieceTrainer.train(
    input=str(corpus_path),
    model_prefix=str(OUTPUT_DIR / "shared"),
    vocab_size=CFG["vocab_size"],
    model_type="bpe",
    character_coverage=1.0,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    minloglevel=2,
)
```

- `model_type="bpe"`: Byte-Pair Encoding — starts from characters and iteratively merges the most
  frequent pair until reaching 4,000 pieces.
- `character_coverage=1.0`: required for mixed Arabic + English so no character maps to `<unk>`.
- `minloglevel=2`: silences verbose SentencePiece training logs.

It then encodes every sentence into `src_ids` / `tgt_ids` and writes `*_ids.jsonl` containing
both the text and the token IDs. **This is the shared contract between T0 and the rest of the team.**

---

## 3 · Dataset and Collate (Lines `193-211`)

```python
class TranslationDataset(Dataset):
    def __getitem__(self, index):
        record = self.records[index]
        src = record["src_ids"][:CFG["max_len"] - 1] + [EOS]
        tgt = record["tgt_ids"][:CFG["max_len"] - 1] + [EOS]
        return torch.tensor(src), torch.tensor([BOS] + tgt[:-1]), torch.tensor(tgt)
```

| Return value | Content | Shape |
|---|---|---|
| `src` | `[a₁ ... aₙ, EOS]` | `(L_src,)` |
| `dec_in` | `[BOS, e₁ ... eₘ₋₁]` | `(L_tgt,)` |
| `dec_target` | `[e₁ ... eₘ, EOS]` | `(L_tgt,)` |

> **Note the shift:** `dec_in = [BOS] + tgt[:-1]` and `dec_target = tgt` — the decoder sees the
> previous token and predicts the next one (teacher forcing).

```python
def collate(batch):
    src, dec_in, dec_target = zip(*batch)
    src = pad_sequence(src, batch_first=True, padding_value=PAD)
    ...
    src_mask = (src != PAD).unsqueeze(1).unsqueeze(2)        # (B, 1, 1, L_src)
    tgt_mask = torch.triu(torch.ones(dec_in.size(1), dec_in.size(1),
                                     dtype=torch.bool), diagonal=1)  # (L_tgt, L_tgt)
```

- `src_mask` becomes `key_padding_mask` via `~mask.squeeze(1).squeeze(1)` → `(B, L_src)`.
- `tgt_mask` is an upper-triangular causal mask: `tgt_mask[i, j] = True` when `j > i`.

---

## 4 · PositionalEncoding (Lines `213-223`)

Since attention itself is **permutation-invariant**, T0 adds the classic sinusoidal encoding:

$$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad
PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

```python
div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
pe[:, 0::2] = torch.sin(position * div)
pe[:, 1::2] = torch.cos(position * div)
self.register_buffer("pe", pe)
```

`register_buffer` means PE is not learned, but is saved with `state_dict` and follows
`.to(DEVICE)`. Different frequencies per dimension give every position a unique signature.

---

## 5 · Encoder Layer (Lines `225-237`)

```python
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x, mask):
        attn, _ = self.self_attn(x, x, x, key_padding_mask=~mask.squeeze(1).squeeze(1))
        x = self.norm1(x + self.drop(attn))          # Post-LN + residual
        x = self.norm2(x + self.drop(self.ff(x)))
        return x
```

This is **Post-LayerNorm** (the original *Attention Is All You Need* layout):
`LayerNorm(x + Sublayer(x))`. Every Arabic token attends to every other non-PAD token →
$O(L^2)$ cost in sequence length.

---

## 6 · Decoder Layer (Lines `239-260`)

Three sub-layers, each with a residual connection and LayerNorm:

1. **Masked Self-Attention** on decoder states: `attn_mask=tgt_mask` + `key_padding_mask=tgt_key_padding_mask`.
2. **Cross-Attention**: `Query` from decoder, `Key/Value` from `memory` (encoder output),
   with `key_padding_mask=~src_mask...` so Arabic PAD tokens are ignored.
3. **FFN**: `256 → 1024 → 256` with ReLU.

> **Important:** cross-attention is the only bridge between Arabic and English; without it the
> decoder would generate text without ever reading the source sentence.

---

## 7 · Full `Transformer` Class (Lines `262-285`)

```python
class Transformer(nn.Module):
    def __init__(self, cfg):
        self.embedding = nn.Embedding(V, d_model, padding_idx=PAD)
        self.pos = PositionalEncoding(d_model)
        self.encoder = nn.ModuleList([... for _ in range(cfg["n_encoder_layers"])])
        self.decoder = nn.ModuleList([... for _ in range(cfg["n_decoder_layers"])])
        self.output = nn.Linear(d_model, V)

    def forward(self, src, tgt, src_mask, tgt_mask):
        x = self.pos(self.embedding(src) * np.sqrt(self.embedding.embedding_dim))
        for layer in self.encoder:
            x = layer(x, src_mask)                 # x = memory
        y = self.pos(self.embedding(tgt) * np.sqrt(self.embedding.embedding_dim))
        tgt_key_padding_mask = tgt.eq(PAD)
        for layer in self.decoder:
            y = layer(y, x, tgt_mask, src_mask, tgt_key_padding_mask)
        return self.output(y)                      # (B, L_tgt, V)
```

- Scaling embeddings by $\sqrt{d_{model}}$ compensates for growing dot-product magnitudes before softmax.
- The output `Linear(d_model, V)` is **not tied** to the embedding (unlike M1/M2).
- Parameter count is printed at line `287` via `sum(p.numel() for p in Transformer(CFG).parameters())`.

---

## 8 · Training (Lines `294-353`)

```python
def train_seed(seed):
    set_seed(seed)
    model = Transformer(CFG).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                                  weight_decay=CFG["weight_decay"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=CFG["label_smoothing"])
    ...
    for epoch in range(1, CFG["epochs"] + 1):
        # train
        logits = model(src, dec_in, src_mask, tgt_mask)
        loss = criterion(logits.reshape(-1, V), target.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        # validation: same computation under torch.no_grad()
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), checkpoint)     # t0_seed{seed}.pt
```

Fine details:

- `ignore_index=PAD`: padding never contributes to the loss.
- `clip_grad_norm_(..., 1.0)`: prevents exploding gradients.
- **Constant LR** for the whole run: no `lr_at()` or scheduler (unlike the other three scripts).
- `DataLoader(..., pin_memory=True)`: faster CPU→GPU transfer.
- Saving occurs whenever `validation_loss` improves, so `t0_seed{seed}.pt` holds the **best dev
  weights**, not necessarily the last epoch.
- `set_seed` seeds `random`, `numpy`, `torch`, and `cuda.manual_seed_all` for reproducibility.

---

## 9 · Beam Search (Lines `359-395`)

```python
def beam_search(model, source_ids, beam_size=4, max_len=64):
    src = torch.tensor([source_ids[:max_len - 1] + [EOS]], device=DEVICE)
    src_mask = (src != PAD).unsqueeze(1).unsqueeze(2)
    beams = [(0.0, [BOS])]
    completed = []
    for _ in range(max_len):
        candidates = []
        for score, seq in beams:
            if seq[-1] == EOS:
                completed.append((score, seq)); continue
            dec = torch.tensor([seq], device=DEVICE)
            tgt_mask = torch.triu(torch.ones(dec.size(1), dec.size(1),
                                             dtype=torch.bool, device=DEVICE), diagonal=1)
            logits = model(src, dec, src_mask, tgt_mask)
            log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
            top_scores, top_ids = torch.topk(log_probs[0], beam_size)
            for token_score, token_id in zip(top_scores.tolist(), top_ids.tolist()):
                candidates.append((score + token_score, seq + [token_id]))
        normalized = sorted(candidates,
                            key=lambda item: item[0] / (len(item[1]) ** 0.6), reverse=True)
        beams = normalized[:beam_size]
        ...
    best = max(completed, key=lambda item: item[0] / (len(item[1]) ** 0.6))
    return [t for t in best[1] if t not in (PAD, BOS, EOS)]
```

Step by step:

1. Start with a single beam: `(score=0, seq=[BOS])`.
2. At each step, for each unfinished beam, compute next-token log-probabilities and take the top 4.
3. Sort all candidates by `score / length^0.6` (mild length penalty; without it beam search
   strongly prefers very short outputs).
4. Stop once all beams emit `EOS`, then return the best sequence with special tokens removed.

> **Compare with M1/M2:** here `model(...)` **re-runs the encoder for every beam at every step**
> (up to 4 × 64 full passes), whereas M1/M2 encode once and call `step()`.

---

## 10 · Evaluation and Inference (Lines `397-432`)

```python
def evaluate_seed(seed):
    model, _ = trained[seed]
    model.load_state_dict(torch.load(WORK / f"t0_seed{seed}.pt", map_location=DEVICE))
    hypotheses, references = [], []
    for record in test_records:
        ids = beam_search(model, record["src_ids"], CFG["beam_size"], CFG["max_len"])
        hypotheses.append(tokenizer.decode(ids))
        references.append(record["english"])
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return {"seed": seed, "bleu": bleu.score, ...}
```

- `test_records` is never used for training or checkpoint selection → **test-only evaluation**.
- Writes `t0_results.json` with `configuration`, `parameter_count`, `bleu_per_seed`,
  `mean_bleu`, and `spread`.
- Finally runs `translate("مرحبا كيف حالك؟")` using the first seed (`SEEDS[0]`).

---

## ⚠️ Critical Notes & Gotchas

1. **T0 is the asset producer:** running M1/M2/M3 before T0 fails with
   `FileNotFoundError: Run Machine_translation.ipynb first` because `shared_outputs/` does not exist yet.
2. **Constant LR:** no warmup or decay, unlike M1/M2/M3. This is a training-dynamics difference,
   not just an architectural one.
3. **Dropout 0.1 vs 0.3:** T0 is less regularized than the other three.
4. **Unbatched beam search:** relatively slow; re-encodes the source for every beam and step.
5. **No extended evaluation:** T0 reports only BLEU, not chrF / TER / perplexity / token accuracy
   like M1/M2/M3 → compare carefully, or port the shared evaluation core to T0 first.
6. **Misleading error message filename:** M1/M2/M3 say "Run Machine_translation.ipynb first",
   while the actual script here is `Machine_translation_gpu_full_run.py` (identical code).
7. **`SMOKE` lowers `vocab_size` to 800:** if you run T0 with `SMOKE=1` and then M1 without it,
   the tokenizer will have 800 pieces instead of 4,000 → always run T0 normally before final comparisons.

---

**[← Overview](01-OVERVIEW.md)** · **[Next: M1 · BiMamba1](03-M1-BIMAMBA1.md)**
