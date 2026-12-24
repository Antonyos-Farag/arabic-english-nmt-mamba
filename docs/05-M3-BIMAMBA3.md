# ٠٦ · M3 — BiMamba3 + PE + FFN بالتفصيل الممل

[← M2](04-M2-BIMAMBA2.md) · [المقارنة الكاملة](06-COMPARISON.md) · [دليل الـ GUI](07-GUI.md)

## 🪪 بطاقة الملف

| | |
|---|---|
| **الملف** | [`codes/M3_BiMamba3_NMT_with_eval.py`](../codes/M3_BiMamba3_NMT_with_eval.py) |
| **الأصل** | محوّل من `M3_BiMamba3_NMT_with_eval.ipynb` (٣٣ خلية) |
| **عدد الأسطر** | ١٢٦٧ سطر (أطول كود في المجموعة) |
| **العنوان** | BiMamba3 NMT with eval |
| **المعمارية** | Encoder: Fwd + Bwd `Mamba3` + **PositionalEncoding** + **GELU FFN** · Decoder: `Mamba3` + Cross-Attn + **GELU FFN** + PE |
| **البلوك** | **خارجي**: بينزّل `mamba3.py` من مستودع `BarryWangQwQ/Mamba-3` وقت التشغيل |
| **المخرجات** | `mamba3_cpu/mamba3.py` + `m3_cpu_outputs/best_mamba3_nmt.pt` + `m3_eval_results.json` + `m3_plots.png` |

![معمارية M3](../assets/m3-bimamba3.svg)

> **خلاصة الفرق عن M1/M2 في سطر:** M3 هو «أقرب موديل للـ Transformer» من ناحية الهيكل
> (بيضيف PositionalEncoding + FFN زي T0)، مع استبدال الانتباه الذاتي بـ `Mamba3`،
> لكنه **أقل نضجاً من ناحية كفاءة الاستنتاج والمقارنة العادلة** (شوف الملاحظات النقدية في الآخر).

---

## 🗺️ خريطة الكود (٣٣ خلية)

| الخلية | الأسطر | الوظيفة |
|---|---|---|
| Cell 1-2 | `4-9` | أوامر `%pip install` (mamba من state-spaces، sentencepiece، sacrebleu، einops) |
| Cell 3 | `11-24` | **تنزيل `mamba3.py`** من GitHub إلى `mamba3_cpu/` |
| Cell 4 | `26-52` | اختبار Forward: `Mamba3(d_model=64, d_state=16, expand=2, headdim=32, ngroups=1, is_mimo=False)` |
| Cell 5 | `54-94` | اختبار Backward: `MSELoss` + `loss.backward()` + عدّ المعاملات اللي وصلها gradient |
| Cell 7 | `99-151` | `SEEDS=[1,2]`، إجبار CUDA، `CFG`، `set_seed` |
| Cell 8 | `153-233` | تحميل `shared_outputs/` + `SUBSET` / `N_TEST_EVAL` + أسماء بديلة للـ IDs |
| Cell 9-11 | `235-244` | خلايا محذوفة عمداً (التنظيف اتعمل في T0) |
| Cell 12 | `246-349` | `TranslationDataset` + `collate_fn` + تعريف الـ DataLoaders وطباعة شكل أول batch |
| Cell 13 | `351-507` | `PositionalEncoding` + `Mamba3EncoderBlock` + `Mamba3Encoder` |
| Cell 14 | `509-621` | `Mamba3DecoderBlock` + `Mamba3Decoder` |
| Cell 15 | `623-687` | `Mamba3NMT` + عدّ المعاملات |
| Cell 16 | `689-716` | اختبار تمرير أمامي والتحقق من شكل `logits` |
| Cell 17-18 | `718-774` | `criterion` + `optimizer` + `lr_at` (متكرّر مرتين!) + `run_epoch` |
| Cell 19 | `776-836` | **Smoke training**: عصر واحد + حفظ `best_mamba3_nmt.pt` |
| Cell 20 | `838-873` | **Causality test**: تغيير المستقبل ما يأثرش على الماضي |
| Cell 21 | `875-919` | **Full training**: ٢٥ عصر + `history` + حفظ أفضل val loss |
| Cell 22 | `921-942` | تحميل أفضل checkpoint + حساب `test_loss` |
| Cell 23 | `944-950` | تحميل `shared_outputs/shared.model` |
| Cell 24 | `952-1024` | `beam_search()` (غير مجمّع، من غير cache) |
| Cell 25 | `1026-1037` | ترجمة جملة تجريبية |
| Cell 26 | `1039-1091` | توليد ترجمات كل الـ test + `sacrebleu.corpus_bleu` |
| Cell 27-28 | `1093-1182` | Shared Evaluation Core + `teacher_forced_metrics` + `m3_eval_results.json` |
| Cell 29-31 | `1184-1257` | رسومات matplotlib (٢×٢) — `plot_metric_bars` معرّفة لكن **مش مستدعاة** |
| Cell 32-33 | `1259-1267` | Fair-comparison checklist + طباعة `SEEDS = [1, 2]` |

---

## ١ · تثبيت وتنزيل بلوك Mamba3 (الأسطر `4-94`)

### أ) الاعتماديات

```python
# %pip install --no-build-isolation git+https://github.com/state-spaces/mamba.git
# %pip install sentencepiece sacrebleu
# %pip install einops
```

### ب) تنزيل الكود الخارجي وقت التشغيل

```python
url = "https://raw.githubusercontent.com/BarryWangQwQ/Mamba-3/main/mamba3.py"
os.makedirs("mamba3_cpu", exist_ok=True)
urllib.request.urlretrieve(url, "mamba3_cpu/mamba3.py")
sys.path.insert(0, os.path.abspath("mamba3_cpu"))
from mamba3 import Mamba3
```

> ⚠️ **نقطة مهمة للـ reproducibility:** الموديل بيتنزّل من فرع `main` **بدون تثبيت commit محدد**،
> فلو اتعدّل `mamba3.py` على GitHub ممكن النتائج تتغيّر. للأمان احفظ نسخة من الملف بجانب الكود أو ثبّت commit.

### ج) اختبارات ما قبل التدريب (Cell 4-5)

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

الهدف: التأكد إن `Mamba3` بيشتغل على الجهاز وبيمرّر التدرّجات قبل ما ندخل في التدريب الطويل.
معنى `is_mimo=False`: وضع **SISO** (Single-Input Single-Output) بدل MIMO متعدد القنوات.

---

## ٢ · `CFG` (الأسطر `114-142`)

```python
SEEDS = [1, 2]; SEED = SEEDS[0]
CFG = {
    "seed": SEED, "vocab_size": 4000, "max_len": 64,
    "batch_size": 16,                             # ← أصغر بكتير من 64 في T0/M1/M2
    "epochs": 3 if SMOKE else 25,
    "warmup": 20,                                 # ← أصغر بكتير من 400
    "learning_rate": 5e-4, "weight_decay": 0.01,
    "dropout": 0.3, "label_smoothing": 0.1,
    "d_model": 128,                               # ← أصغر من 512 في M1/M2
    "n_encoder_layers": 3, "n_decoder_layers": 3,
    "d_state": 16, "expand": 2, "headdim": 32,
    "ngroups": 1, "is_mimo": False,
    "beam_size": 4,
}
```

| المعامل | T0 | M1 / M2 | M3 | ليه مختلف؟ |
|---|---|---|---|---|
| `d_model` | 256 | 512 | **128** | `mamba3.py` أثقل في الذاكرة، فصغّروا النموذج |
| `batch_size` | 64 | 64 | **16** | نفس السبب (VRAM) |
| `warmup` | — | 400 | **20** | عدد خطوات أقل لأن `batch_size` أصغر → خطوات أكثر لكل عصر |
| `n_heads` (cross-attn) | 8 (CFG) | 8 (CFG) | **4 (مكتوب بـ hardcode في `Mamba3NMT`)** | مش موجود في `CFG` إطلاقاً |
| `PositionalEncoding` | ✅ | ❌ | ✅ | M3 بيضيف PE |
| `FFN` لكل بلوك | ✅ (ReLU, 4d) | ❌ | ✅ (GELU, 4d) | M3 أقرب للـ Transformer |

---

## ٣ · Dataset و Collate (الأسطر `255-331`)

**فرق واضح عن M1/M2:** كل من `src` و`tgt` بياخدوا `BOS` في الأول:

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

بيستخدم `pad_sequence` من PyTorch (زي T0) ويرجّع **dict** مش tuple (زي M1/M2).
كمان `collate_fn` بيرجّع `tgt_padding_mask` بس ما بيستخدمهاش فعلياً في التدريب (الـ loss بيستخدم `ignore_index=PAD_ID`).

---

## ٤ · PositionalEncoding (الأسطر `362-383`)

نفس فكرة T0 (sin/cos)، بس بـ `dropout` و`max_len=512` ومع `div_term[:d_model // 2]` في الـ cos:

```python
pe = torch.zeros(1, max_len, d_model)
pe[0, :, 0::2] = torch.sin(position * div_term)
pe[0, :, 1::2] = torch.cos(position * div_term[:d_model // 2])
```

> **مفارقة تصميمية:** M1 وM2 ما احتاجوش PE لأن الـ recurrence نفسها بيحمل الترتيب.
> M3 بيضيفه رغم إن `Mamba3` كمان SSM — ده بيخلّي_encoder/decoder «هجين» أقرب للـ Transformer،
> وقد يكون سبباً في تحسّن الترجمة أو العكس؛ مفيش اختبار مقارن داخل الكود يثبت أيهما.

---

## ٥ · `Mamba3EncoderBlock` (الأسطر `386-472`)

التركيبة (Pre-LN زي M1/M2 + FFN زي T0):

```text
x → LayerNorm1 → [ Forward Mamba3(→)  +  Backward Mamba3(←) ]
                 → concat(2d) → Linear(2d→d) → dropout → +residual
                 → masked_fill(PAD → 0)
                 → LayerNorm2 → FFN(d → 4d → GELU → d) → dropout → +residual
```

### الانعكاس الآمن للـ PAD (الأسطر `437-455`)

هنا فرق تنفيذي مهم عن M1/M2: بدل `torch.gather` المتجهي، M3 بيستخدم **حلقة Python على صفوف الـ batch**:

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

- **النتيجة صحيحة** (نفس فكرة `make_rev_idx` بس بطريقة تانية).
- **الأداء أبطأ** لأن `.tolist()` بيعمل CPU sync لكل batch وحلقة Python بتمشي على كل جملة.
- كمان `x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)` بيصفّر الـ PAD بعد دمج الاتجاهين عشان ما يتأثرش الـ FFN والـ LayerNorm بالحشو.

`Mamba3Encoder` (الأسطر `475-504`): `embedding * sqrt(d)` → `PositionalEncoding` → `masked_fill(PAD=0)` → ٣ `Mamba3EncoderBlock` → `LayerNorm`.

---

## ٦ · `Mamba3DecoderBlock` و `Mamba3Decoder` (الأسطر `511-618`)

```python
x = residual + dropout(self.mamba(self.norm1(x)))                    # Causal Mamba3
a, _ = self.cross_attention(query=self.norm2(x), key=encoder_output,
                            value=encoder_output,
                            key_padding_mask=src_padding_mask, need_weights=False)
x = residual + dropout(a)
x = x + dropout(self.feed_forward(self.norm3(x)))                    # GELU FFN 4×d
```

`Mamba3Decoder` بيضيف `PositionalEncoding`، و**بيستخدم `output_projection = nn.Linear(d_model, vocab_size)` مستقل**
(مفيش Weight Tying عكس M1/M2).
وفي `Mamba3NMT` (السطر `647`) عدد رؤوس الـ cross-attention مكتوب `n_heads=4` مباشرة.

---

## ٧ · `run_epoch` والـ LR Schedule (الأسطر `725-811`)

```python
criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID,
                                label_smoothing=CFG["label_smoothing"], reduction="sum")
optimizer = optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                        weight_decay=CFG["weight_decay"])
LR_STEP = 0
LR_TOTAL_STEPS = CFG["epochs"] * max(1, len(train_loader))
```

![منحنيات LR](../assets/lr-schedules.svg)

- `lr_at(step)`: Warmup خطي لـ ٢٠ خطوة ثم Cosine حتى ١٠٪ من LR (`5e-5`).
- `run_epoch()`: بيجمع `loss_sum` و`valid_tokens` ويرجّع **متوسط الخسارة لكل token** (دقيق، زي `dev_loss` في M1/M2).
- `clip_grad_norm_(..., max_norm=1.0)` قبل `optimizer.step()`.
- `LR_STEP` **متغير عام** بيكمل من الـ smoke training للـ full training (ما بيتصفّرش).

---

## ٨ · اختبار السببية (Causality Test) (الأسطر `840-873`)

```python
modified_tgt = tgt.clone()
modified_tgt[:, test_position:] = torch.randint(low=4, high=VOCAB_SIZE, ...)
difference = (original_logits[:, :test_position, :] -
              modified_logits[:, :test_position, :]).abs().max().item()
print("Causality test passed!" if difference < 1e-5 else "Causality test failed!")
```

فكرته: لو غيّرنا الكلمات من الموضع ٣ وما بعده، **مفيش أي تغيير مفروض يظهر في التنبؤات قبل الموضع ٣**.
ده بيثبت إن الديكوّدر سببي (ما بيتطلّعش للمستقبل) رغم إن مفيهوش `tgt_mask` صريح.
> ملاحظة: الكود بيطبع النتيجة بس **ما بيعملش `assert`** (عكس M1/M2 اللي بيوقفوا عند الفشل).

---

## ٩ · التدريب: Smoke ثم Full (الأسطر `877-942`)

### Smoke (Cell 19)
`EPOCHS = 1` بس، بيحفظ `best_mamba3_nmt.pt` وبيطبع «Training smoke test completed».

### Full (Cell 21)
```python
EPOCHS = CFG["epochs"]          # 25
for epoch in range(EPOCHS):
    train_loss = run_epoch(model, train_loader, training=True)
    val_loss   = run_epoch(model, val_loader, training=False)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    print(f"\nEpoch {epoch + 2}/{EPOCHS + 1}")     # ← +2 لأن عصر الـ smoke سبقه
    if val_loss < best_val_loss:
        torch.save({"epoch": epoch + 2, "model_state_dict": ...,
                    "optimizer_state_dict": ..., "val_loss": ..., "config": CFG}, BEST_MODEL_PATH)
```

> **انتبه:** الموديل **ما بيتعادش تهيئته** قبل الـ full training، يعني بيدّرب من وزن الـ smoke مش من الصفر،
> و`LR_STEP` كمان مستمر. ده مقصود غالباً كـ «يكمل التدريب» بس لازم تُذكر في التقرير.

ثم Cell 22 بيحمّل أفضل checkpoint ويحسب `test_loss` (خسارة teacher forcing على test).

---

## ١٠ · Beam Search واختبار الـ Test (الأسطر `956-1091`)

```python
def beam_search(model, sentence, sp, beam_size=4, max_len=CFG["max_len"], alpha=0.6):
    src_ids = [BOS_ID] + sp.encode(sentence, out_type=int) + [EOS_ID]
    beams = [([BOS_ID], 0.0, False)]
    for _ in range(max_len - 1):
        for tokens, score, finished in beams:
            tgt = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
            logits = model(src, tgt, src_padding_mask)    # ← إعادة تشغيل كاملة لكل beam!
            log_probs = F.log_softmax(logits[0, -1], dim=-1)
            top_scores, top_ids = torch.topk(log_probs, beam_size)
        beams = sorted(candidates, key=normalized_score, reverse=True)[:beam_size]
        if all(beam[2] for beam in beams): break
    best_tokens = beams[0][0]
    return sp.decode([t for t in best_tokens if t not in (PAD_ID, BOS_ID, EOS_ID)])
```

**مقارنة سريعة:**

| | M1 / M2 | M3 |
|---|---|---|
| Encoder | مرة واحدة | مرة واحدة لكل beam/خطوة (جوه `model(...)`) |
| Decoder | `step()` بذاكرة مخزّنة | إعادة حساب من الصفر |
| الموازاة | `(B × beam)` دفعة واحدة | جملة واحدة، حلقة Python |

Cell 26 بيمرّ على `test_loader`، يفكّ ترميز `src` بـ `sp.decode` ثم يدخلها `beam_search` اللي **يعيد ترميزها بـ `sp.encode`**،
ويحسب `sacrebleu.corpus_bleu(hypotheses, [references])`.
كمان الـ `references` هنا متفكّكة من `tgt_output` (يعني مرّت على الـ tokenizer)،
عكس M1/M2 اللي بيقارنوا بالـ English الخام من `*.tsv` → **فرق بسيط في تطبيق BLEU بين M3 والباقي**.

---

## ١١ · التقييم الموسّع والرسومات (الأسطر `1093-1257`)

نفس الـ Shared Evaluation Core بتاع M1/M2 + `teacher_forced_metrics(model, test_loader)` + `m3_eval_results.json`.
الرسومات: `make_plots(hypotheses, references, ..., hist, "m3_cpu_outputs/m3_plots.png")` بس (٢×٢)،
ودالة `plot_metric_bars` معرّفة لكن **ما اتستدعتش** لأن M3 ما عندهوش `all_eval` لكل seed.

---

## ⚠️ ملاحظات نقدية وحقائق لازم تنتبه لها (مهمة جداً للتقرير)

1. **Seed واحد بس فعلياً:** رغم إن `SEEDS = [1, 2]` في السطر `114` وبيتطبع في Cell 33 كـ «Required fair-comparison seeds»،
   الكود **ما بيعملش حلقة على الـ seeds** وبيستخدم `SEED = SEEDS[0]` بس. يعني M3 مش ملتزم ببروتوكول «seedين + mean/std» اللي M1/M2 التزموا بيه.
2. **تنزيل خارجي غير مثبّت:** `mamba3.py` بيتنزّل من `main` وقت التشغيل، فالنسخة مش مضمونة.
3. **أبعاد مختلفة بكتير:** `d_model=128` و`batch_size=16` و`warmup=20` مقابل `512 / 64 / 400` في M1/M2.
   فالفرق في النتائج بين M3 والباقي **مش ناتج عن نوع البلوك وحده**، بل عن حجم الموديل والموارد كمان.
4. **PositionalEncoding + FFN:** خلّوا M3 أقرب للـ Transformer، بس عكس وفّر الـ PE اللي M1/M2 استغنوا عنه.
5. **انعكاس بـ Python loop:** صحيح وظيفياً لكن أبطأ من `torch.gather` المتجهي في M1/M2.
6. **مفيش `step()` ولا KV/SSM cache:** فالـ beam search أبطأ بكتير من M1/M2.
7. **تكرار تعريف `criterion` و`optimizer` في Cell 17 وCell 18:** بيصفّر حالة الـ optimizer قبل `run_epoch` (لا ضرر قبل التدريب، بس غير نظيف).
8. **`n_heads=4` hardcode** في `Mamba3NMT` مش في `CFG`، فتعديله محتاج تعديل الكود مباشرة.
9. **اختبار السببية بلا `assert`:** بيطبع «passed/failed» بس وما بيوقفش التنفيذ لو فشل.
10. **اسم مجلد المخرجات `m3_cpu_outputs`** رغم إن الكود بيجبر على CUDA (`raise RuntimeError` لو مفيش GPU).
11. **`plot_metric_bars` غير مستدعاة** ولا فيه مقارنة بين seedين.
12. **اعتماد `tqdm`:** مستورد في Cell 26 بدون تثبيت تلقائي → لازم يكون مثبّت مسبقاً.

---

**[← M2](04-M2-BIMAMBA2.md)** · **[التالي: المقارنة الكاملة](06-COMPARISON.md)**
