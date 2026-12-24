# ٠٣ · T0 — Transformer Baseline بالتفصيل الممل

[← نظرة عامة](01-OVERVIEW.md) · [التالي: M1](03-M1-BIMAMBA1.md) · [كل التقارير](../README.md)

## 🪪 بطاقة الملف

| | |
|---|---|
| **الملف** | [`codes/Machine_translation_gpu_full_run.py`](../codes/Machine_translation_gpu_full_run.py) |
| **الأصل** | محوّل من `Machine_translation_gpu_full_run.ipynb` (١٣ خلية) |
| **عدد الأسطر** | ٤٣٢ سطر |
| **الدور** | (١) يخلّق `shared_outputs/` لكل الفريق، (٢) يدرّب الـ Transformer الأساسي، (٣) يقيّمه بـ sacreBLEU |
| **المعمارية** | Encoder–Decoder Transformer: ٣ طبقات إنكودر + ٣ طبقات ديكوّدر، `d_model=256` |
| **المخرجات** | `shared_outputs/*` + `t0_outputs/t0_seed{1,2}.pt` + `t0_results.json` |

![معمارية T0](../assets/t0-transformer.svg)

---

## 🗺️ خريطة الكود (Cell / سطر بسطر)

| الخلية | الأسطر | الوظيفة |
|---|---|---|
| Cell 1 | `4-6` | العنوان: T0 Transformer Baseline for Arabic-to-English NMT |
| Cell 3 | `11-78` | استيراد الحزم، اختيار GPU/CPU، `SMOKE`، `CFG`، مجلدات المخرجات |
| Cell 5 | `83-173` | تنظيف الداتا، كشف اتجاه العمودين، تقسيم ٨٠/١٠/١٠، تدريب SentencePiece BPE، كتابة `*_ids.jsonl` |
| Cell 7 | `178-288` | `TranslationDataset` + `collate` + `PositionalEncoding` + طبقات Transformer + كلاس `Transformer` |
| Cell 9 | `293-353` | `set_seed` + `train_seed`: Teacher forcing، AdamW، حفظ أفضل checkpoint حسب dev loss |
| Cell 11 | `358-420` | `beam_search` + `evaluate_seed` + حساب BLEU لكل seed وحفظ `t0_results.json` |
| Cell 13 | `425-432` | دالة `translate(arabic_text)` للاستنتاج + جملة تجريبية |

---

## ١ · الإعداد والتكوين (الأسطر `12-78`)

### اختيار الجهاز ووضع الاختبار السريع

```python
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True

SMOKE = os.environ.get("SMOKE", "0") == "1"
SEEDS = [1] if SMOKE else [1, 2]
```

- `cudnn.benchmark = True`: بيخلي cuDNN يجرب خوارزميات الـ convolution/attention ويختار الأسرع لمرة واحدة على حساب وقت إقلاع أطول.
- `SMOKE=1`: وضع «تأكد إن الكود بيشتغل» — بيقلّل كل حاجة ( vocab ٨٠٠، `max_len=32`، `batch_size=32`، `epochs=2`، `d_model=64`، `1+1` طبقة ) وبيشغّل seed واحد بس، عشان finishes في دقايق على CPU.

### تثبيت تلقائي للاعتماديات

الأسطر `17-38` بتجرّب `import torch / sentencepiece / sacrebleu`، ولو مش موجودين بتستدعي `pip install` تلقائياً (لـ PyTorch بيستخدم رابط `cu130`).
> **ملاحظة:** التثبيت التلقائي ده بيعتمد على إنك عندك إنترنت ونظام مناسب؛ الأفضل تثبيت `requirements.txt` مسبقاً (شوف [٠٨ · التشغيل](08-RUNNING.md)).

### جدول `CFG` الكامل (الأسطر `50-66`)

| المفتاح | القيمة | المعنى |
|---|---|---|
| `split_seed` | `42` | بذرة تقسيم الداتا (ثابتة لكل الموديلات) |
| `vocab_size` | `4000` | حجم SentencePiece BPE المشترك |
| `max_len` | `64` | أقصى عدد tokens للجملة |
| `batch_size` | `64` | حجم الدفعة |
| `epochs` | `25` | عدد دورات التدريب لكل seed |
| `learning_rate` | `5e-4` | معدّل AdamW (**ثابت**، من غير warmup) |
| `weight_decay` | `0.01` | تنظيم L2 |
| `dropout` | `0.1` | أقل من M1/M2/M3 (اللي بيستخدموا ٠٫٣) |
| `label_smoothing` | `0.1` | تنعيم التسميات |
| `beam_size` | `4` | عرض الـ beam search |
| `d_model` | `256` | بُعد الـ embedding |
| `n_heads` | `8` | عدد رؤوس الانتباه (كل رأس ٢٥٦/٨ = ٣٢ بُعد) |
| `n_encoder_layers` / `n_decoder_layers` | `3` / `3` | عدد الطبقات |
| `d_ff` | `1024` | بُعد الطبقة المخفية في الـ FFN (٤ × d_model) |

---

## ٢ · إعداد الداتا والـ Tokenizer (الأسطر `84-173`)

دي أهم جزئية في الكود كله لأن **باقي الأكواد تعتمد عليها**.

### أ) كشف اتجاه الجملة (الأسطر `101-116`)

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

المنطق بيحاول يفرز أي عمود فيه حروف عربية على إنه «العربية»، والآخر «الإنجليزية»،
ثم يطبّع ويحذف الأزواج الفاضية والمكررة. `dict.fromkeys` بيحافظ على الترتيب الأصلي بعكس `set`.

### ب) التقسيم الحتمي (الأسطر `119-133`)

```python
indices = np.random.RandomState(CFG["split_seed"]).permutation(len(pairs))
train_end = int(0.8 * len(pairs))
validation_end = train_end + int(0.1 * len(pairs))
```

بيكتب ٦ ملفات TSV/JSONL + `tokenizer_train.txt` (جمل التدريب بس، عربية وإنجليزية سطر سطر).

### ج) تدريب BPE مشترك (الأسطر `140-154`)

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

- `model_type="bpe"`: Byte-Pair Encoding — بيبدأ من الحروف ويدمج أكتر زوج تكراراً لحد ما يوصل ٤٠٠٠ قطعة.
- `character_coverage=1.0`: إجباري عشان العربية والإنجليزية مع بعض، وممنوع أي حرف يطلع `<unk>`.
- `minloglevel=2`: بيكتم رسائل التدريب الكتيرة بتاعة SentencePiece.

ثم يترجم كل الجمل لـ `src_ids` و`tgt_ids` ويحفظها في `*_ids.jsonl` كـ JSON فيه النص الأصلي + الـ IDs.
**دي هي «العقد المشترك» بين T0 وباقي الفريق.**

---

## ٣ · Dataset و Collate (الأسطر `193-211`)

```python
class TranslationDataset(Dataset):
    def __getitem__(self, index):
        record = self.records[index]
        src = record["src_ids"][:CFG["max_len"] - 1] + [EOS]
        tgt = record["tgt_ids"][:CFG["max_len"] - 1] + [EOS]
        return torch.tensor(src), torch.tensor([BOS] + tgt[:-1]), torch.tensor(tgt)
```

شكل كل عيّنة:

| العائد | المحتوى | الشكل |
|---|---|---|
| `src` | `[a₁ ... aₙ, EOS]` | `(L_src,)` |
| `dec_in` | `[BOS, e₁ ... eₘ₋₁]` | `(L_tgt,)` |
| `dec_target` | `[e₁ ... eₘ, EOS]` | `(L_tgt,)` |

> **انتبه للـ shift:** `dec_in = [BOS] + tgt[:-1]` و`dec_target = tgt` — يعني ديكوّدر بيشوف الكلمة السابقة ويتنبّأ بالجاية (Teacher forcing).

```python
def collate(batch):
    src, dec_in, dec_target = zip(*batch)
    src = pad_sequence(src, batch_first=True, padding_value=PAD)
    ...
    src_mask = (src != PAD).unsqueeze(1).unsqueeze(2)        # (B, 1, 1, L_src)
    tgt_mask = torch.triu(torch.ones(dec_in.size(1), dec_in.size(1),
                                     dtype=torch.bool), diagonal=1)  # (L_tgt, L_tgt)
```

- `src_mask` بيتحوّل لـ `key_padding_mask` عن طريق `~mask.squeeze(1).squeeze(1)` → `(B, L_src)`.
- `tgt_mask` مثلث علوي (بالتقطير) بيمنع الانتباه للمستقبل: `tgt_mask[i, j] = True` لو `j > i`.

---

## ٤ · PositionalEncoding (الأسطر `213-223`)

بما إن الانتباه نفسه **مش بيعرف ترتيب الكلمات**، T0 بيضيف ترميز الجيب/جيب التمام الكلاسيكي:

$$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad
PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

```python
div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
pe[:, 0::2] = torch.sin(position * div)
pe[:, 1::2] = torch.cos(position * div)
self.register_buffer("pe", pe)
```

`register_buffer` معناها إن الـ PE مش معامل قابل للتعلّم، بس بيتحفظ مع الـ state_dict وبيتحرّك مع `.to(DEVICE)`.
الـ `forward` بيعمل `x + self.pe[:x.size(1)].unsqueeze(0)` — ترددات مختلفة لكل بُعد، فكل موضع ليها «بصمة» فريدة.

---

## ٥ · طبقة الإنجكودر (الأسطر `225-237`)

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

ترتيب الطبقة هو **Post-LayerNorm** (الأصلي في ورقة *Attention Is All You Need*):
`LayerNorm(x + Sublayer(x))`، مش Pre-LN الحديث.
كل token في العربية بيحضر كل الـ tokens التانية (باستثناء الـ PAD) → تعقيد $O(L^2)$ في الطول.

---

## ٦ · طبقة الديكوّدر (الأسطر `239-260`)

ثلاث sub-layers بـ residuals و LayerNorm:

1. **Masked Self-Attention** على مخرجات الديكوّدر: `attn_mask=tgt_mask` + `key_padding_mask=tgt_key_padding_mask`.
2. **Cross-Attention**: `Query` من الديكوّدر، و`Key/Value` من `memory` (مخرجات الإنجكودر)، مع `key_padding_mask=~src_mask...` عشان ما يقرأش الـ PAD بتاع العربية.
3. **FFN**: `256 → 1024 → 256` مع ReLU.

> **مهم:** الـ `cross_attn` هي الجسر الوحيد بين العربية والإنجليزية؛ من غيرها الديكوّدر هيولّد كلمات من غير ما يشوف الجملة العربية.

---

## ٧ · كلاس `Transformer` الكامل (الأسطر `262-285`)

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

- ضرب الـ embedding في $\sqrt{d_{model}}$ بيعوّض تضخيم الـ dot products قبل الـ softmax.
- الـ output `Linear(d_model, V)` **مش مرتبط** بالـ embedding في T0 (عكس M1/M2).
- عدد المعاملات يُطبع في السطر `287`: `sum(p.numel() for p in Transformer(CFG).parameters())`.

---

## ٨ · التدريب (الأسطر `294-353`)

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
        # validation: نفس الحساب بدون grad
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), checkpoint)     # t0_seed{seed}.pt
```

نقاط دقيقة:

- `ignore_index=PAD`: الـ PAD ما بيدخلش في حساب الخسارة (ما نعاقبش الموديل على حشو وهمي).
- `clip_grad_norm_(..., 1.0)`: بيمنع انفجار التدرّجات (خصوصاً في أول epochs).
- **معدّل التعلّم ثابت** طول التدريب: مفيش `lr_at()` ولا scheduler في T0 (عكس الثلاثة التانية).
- `DataLoader(..., pin_memory=True)`: نقل أسرع CPU→GPU.
- الحفظ بيحصل لما `validation_loss` تحسّن، يعني ملف `t0_seed{seed}.pt` فيه **أفضل وزن حسب الـ dev**، مش آخر عصر بالضرورة.
- `set_seed` بيضبط `random` و`numpy` و`torch` و`cuda.manual_seed_all` عشان النتائج تكون قابلة للتكرار.

---

## ٩ · Beam Search (الأسطر `359-395`)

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

الخطوات ببساطة:

1. نبدأ بـ beam واحد:`(score=0, seq=[BOS])`.
2. في كل خطوة، لكل beam غير منتهي، نحسب احتمالات الـ token الجاي وناخد أعلى ٤.
3. نرتب كل المرشحين حسب `score / length^0.6` (عقوبة خفيفة ضد الجمل القصيرة جداً، لأن لو مفيش تطبيع الـ beam search بيفضّل الجمل القصيرة).
4. لما كل الـ beams تطلع `EOS` نوقف، ونرجّع أحسن تسلسل بعد شيل الرموز الخاصة.

> **قارن بـ M1/M2:** هنا `model(...)` بتعيد حساب الإنجكودر **لكل beam في كل خطوة** (٤ × ٦٤ مرة في أسوأ حالة)،
> بينما M1/M2 بيحسبوا الإنجكودر مرة واحدة ويستخدموا `step()`.

---

## ١٠ · التقييم والاستنتاج (الأسطر `397-432`)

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

- `test_records` ما استُخدمتش في التدريب ولا في اختيار الـ checkpoint → **تقييم على test فقط**.
- بيحفظ `t0_results.json` فيه `configuration` و`parameter_count` و`bleu_per_seed` و`mean_bleu` و`spread`.
- أخيراً `translate("مرحبا كيف حالك؟")`يستخدم أول seed (`SEEDS[0]`).

---

## ⚠️ ملاحظات نقدية وحقائق لازم تنتبه لها

1. **T0 هو «صانع الأصول المشتركة»:** لو شغّلت M1/M2/M3 قبل T0 هيفشلوا برسالة `FileNotFoundError: Run Machine_translation.ipynb first` لإن `shared_outputs/` لسه متعملتش.
2. **ثابت LR:** مفيش warmup ولا decay في T0، بينما M1/M2/M3 بيستخدموا Warmup + Cosine. ده عامل اختلاف في ديناميكية التدريب مش بس في المعمارية.
3. **Dropout ٠٫١ مقابل ٠٫٣:** T0 أقل تنظيماً (regularization) من الثلاثة التانية.
4. **Beam search غير مجمّع (unbatched):** بطيء نسبياً، وبيعيد حساب الإنجكودر في كل خطوة لكل beam.
5. **لا يوجد Extended Evaluation:** T0 بيطلع BLEU بس، ومش بيحسب chrF / TER / perplexity / token accuracy زي M1/M2/M3 → المقارنة الكاملة لازم تكون بحذر أو بعد إضافة نفس الكود لـ T0.
6. **اسم الملف في رسالة الخطأ:** M1/M2/M3 بيقولوا «Run Machine_translation.ipynb first» بينما الملف الفعلي في الريبو ده اسمه `Machine_translation_gpu_full_run.py` (نفس الكود).
7. **`SMOKE` بيقلّل `vocab_size` لـ ٨٠٠:** لو شغّلت T0 بـ `SMOKE=1` ثم شغّلت M1 بدون Smoke، الـ tokenizer هيبقى ٨٠٠ مش ٤٠٠٠ → لازم تشغّل T0 بالوضع العادي قبل أي مقارنة نهائية.

---

**[← نظرة عامة](01-OVERVIEW.md)** · **[التالي: M1 · BiMamba1](03-M1-BIMAMBA1.md)**
