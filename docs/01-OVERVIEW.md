# ٠٢ · نظرة عامة: إحنا بنعمل إيه بالظبط؟

[← دليل القراءة](00-GUIDE.md) · [التالي: T0 بالتفصيل](02-T0-TRANSFORMER.md) · [المقارنة](06-COMPARISON.md)

## الفكرة في سطرين

إحنا عايزين **Translator عربي → إنجليزي**. عشان نختار أنسب معمارية، درّبنا ٤ موديلات مختلفة
على **نفس الداتا** و**نفس التقسيم** و**نفس الـ tokenizer** و**نفس ميزان التقييم**، وغيّرنا بس «البلوك»
اللي بيقرأ الجملة ويولّد الترجمة:

| الكود | اللي اتغيّر |
|---|---|
| `T0` | بلوك **Self-Attention** الكلاسيكي (الـ Transformer الأصلي) |
| `M1` | بلوك **Mamba1 / S6** (Selective State Space Model) |
| `M2` | بلوك **Mamba2 / SSD** (نسخة أسرع وأبسط رياضياً من SSM) |
| `M3` | بلوك **Mamba3** (من repo خارجي) + PositionalEncoding + FFN |

![خط أنابيب الداتا المشترك](../assets/pipeline.svg)

---

## ١ · الداتا: منين جابت الداتا وأزاي اتقسّمت؟

مصدر الداتا في كل الأكواد هو نفس الرابط (T0 سطر `72-73`، و M1/M2/M3 في `CFG["data_url"]` أو بيقرؤوا الناتج مباشرة):

```python
DATA_PATH = Path("ara_.txt")
DATA_URL = "https://raw.githubusercontent.com/SamirMoustafa/nmt-with-attention-for-ar-to-en/master/ara_.txt"
```

ملف `ara_.txt` عبارة عن أسطر **`AR\tEN`** أو **`EN\tAR`** (اتجاه العمودين مش مضمون!).
عشان كده كود T0 (الأسطر `101-117`) بيكتشف اتجاه كل سطر بنفسه:

```python
AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_LETTER      = re.compile(r"[\u0600-\u06FF]")

def normalize_ar(text):
    text = unicodedata.normalize("NFKC", text)
    text = AR_DIACRITICS.sub("", text)      # شيل التشكيل
    text = text.replace("\u0640", "")       # شيل Tatweel (ـ)
    text = re.sub("[إأآٱ]", "ا", text)       # توحيد الألف
    text = text.replace("ى", "ي")            # توحيد الياء
    text = text.replace("؟", "?").replace("،", ",").replace("؛", ";")
    return re.sub(r"\s+", " ", text).strip()
```

> **تفصيلة مهمة:** الكود الفعلي في السطر `93` هو `re.sub(r"\s+", " ", text).strip()`.
> كمان بيوحّد علامات الترقيم العربية للإنجليزية، بيشيل التشكيل، وبيوحّد `إ/أ/آ/ٱ → ا` و`ى → ي`.
> الإنجليزية بتاخد `NFKC` وتوحيد المسافات بس (`normalize_en`، سطر `95`).

بعد التنظيف:

```python
pairs = list(dict.fromkeys(pairs))   # إزالة التكرار مع الحفاظ على الترتيب
indices = np.random.RandomState(42).permutation(len(pairs))
train_end      = int(0.8 * len(pairs))
validation_end = train_end + int(0.1 * len(pairs))
```

| Split | النسبة | الملفات الناتجة |
|---|---|---|
| `train` | ٨٠٪ | `shared_outputs/train.tsv` + `train_ids.jsonl` |
| `validation` (dev) | ١٠٪ | `shared_outputs/validation.tsv` + `validation_ids.jsonl` |
| `test` | ١٠٪ | `shared_outputs/test.tsv` + `test_ids.jsonl` |

**ليه `split_seed = 42` ثابت؟** عشان لو شغّلت T0 مرة واحدة، كل موديلات M1/M2/M3 تشتغل على **نفس الجمل بالظبط**، فالفرق في النتيجة يبقى بسبب المعمارية مش بسبب الداتا. دي أول قاعدة في «المقارنة العادلة».

---

## ٢ · الـ Tokenizer المشترك: SentencePiece BPE

T0 الأسطر `135-154` بيعمل corpus من جمل التدريب بس (العربية والإنجليزية مع بعض في ملف واحد)، ثم يدرّب ** vocabulary واحد مشترك**:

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

| ID | الرمز | الاستخدام |
|---|---|---|
| `0` | `<pad>` | حشو الجمل القصيرة في الـ batch |
| `1` | `<unk>` | أي token مش معروف |
| `2` | `<s>` | بداية الجملة (BOS) |
| `3` | `</s>` | نهاية الجملة (EOS) |

`V = tokenizer.get_piece_size()` = ٤٠٠٠ (أو ٨٠٠ في وضع `SMOKE=1`).
الملف `shared_outputs/shared.model` هو اللي M1/M2/M3 بيحمّلوه ( T0 سطر `152`، M1 سطر `149`، M2 سطر `156`، M3 سطر `210` ).

**ليه vocabulary مشترك ميزة؟**
لأن الـ embedding والـ output projection ممكن يتشاركوا (Weight Tying) في M1/M2،
وحتى في T0/M3 اللي بيستخدموا `nn.Linear(d_model, V)` فعدد الـ logits ثابت ومقارن.

---

## ٣ · تحويل الجمل لـ Tensors (Teacher Forcing)

الفكرة موحّدة: الديكوّدر يتعلّم يتنبّأ بالـ token الجاي من اللي قبله.

```text
Arabic  : [a₁, a₂, ..., aₙ, EOS]                 ← src
English : [e₁, e₂, ..., eₘ, EOS]                 ← target
decoder input  = [BOS, e₁, ..., eₘ]              ← tgt_in  (مزحوف يمين)
decoder target = [e₁, ..., eₘ, EOS]              ← tgt_out (اللي لازم يتنبأ بيه)
```

لكن **التفاصيل تختلف قليلاً بين الأكواد** (دي حاجة لازم تعرفها قبل ما تقارن أرقام):

| الكود | مصدر الـ src | معاملة الطول |
|---|---|---|
| **T0** (`200-202`) | `src_ids[:max_len-1] + [EOS]` (من `*_ids.jsonl`) | **يقتطع** (truncate) الزيادة |
| **M1 / M2** (`176-199`) | `sp.encode(ar)[:L-1] + [EOS]` (من `*.tsv`) | **يحذف الجملة الطويلة تماماً** في التدريب (`drop_long=True` لو الطول `>= max_len`) |
| **M3** (`264-295`) | `[BOS] + ids[:max_len-2] + [EOS]` (من `*.tsv`) | **يقتطع**، وبيضيف `BOS` للـ src كمان |

> **ملاحظة:** M1/M2 بيستخدموا `train_pairs` (الـ TSV) مع `sp` مش `*_ids.jsonl` رغم إنهم بيحمّلوا الـ JSONL كمان،
> و M3 بيستخدم `TranslationDataset` الخاص بيه اللي بيضيف BOS للـ source.

---

## ٤ · التدريب: الصيغة العامة

![منحنيات معدّل التعلّم](../assets/lr-schedules.svg)

| العنصر | T0 | M1 / M2 | M3 |
|---|---|---|---|
| Optimizer | AdamW | AdamW (مجموعتين: decay / no-decay) | AdamW |
| LR | `5e-4` **ثابت** | `5e-4` + Warmup 400 + Cosine → `5e-5` | `5e-4` + Warmup 20 + Cosine → `5e-5` |
| Weight decay | `0.01` | `0.01` (ما بيطبّقش على Bias / LayerNorm / `A_log` / `D` / `dt_bias`) | `0.01` |
| Loss | `CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)` | زيها | زيها (`reduction="sum"` ثم قسمة على عدد الـ tokens) |
| Grad clipping | `1.0` | `1.0` | `1.0` |
| Epochs | 25 | 25 | 25 (`EPOCHS = 1` Smoke أولاً ثم 25) |
| Seeds | `[1, 2]` | `[1, 2]` | `SEEDS=[1,2]` بس التدريب الفعلي بـ `SEED=SEEDS[0]` |
| أفضل checkpoint | حسب أقل `dev loss` | حسب أقل `dev loss` | حسب أقل `val loss` |

**Label smoothing = 0.1** معناها إن الموديل ما يبقاش واثق ١٠٠٪ في الـ token الصح،
وبيوزّع ١٠٪ من الاحتمال على باقي الـ vocabulary؛ ده بيقلّل الـ overfitting ويحسّن الـ BLEU غالباً.

---

## ٥ · التوليد: Beam Search

كل الأكواد بتستخدم `beam = 4`، `max_len = 64`، وتطبيع الطول `length ** 0.6` عند اختيار المسار النهائي:

```python
score_norm = cumulative_log_prob / (length ** 0.6)
```

![Beam search](../assets/beam-search.svg)

لكن في **تنفيذين مختلفين**:

1. **M1 / M2 (متقدّم):** بيشغّلوا الـ encoder **مرة واحدة**، يكرّروا الـ memory `beam` مرات، ويستخدموا `model.step()` (ذاكرة الـ SSM المخزّنة) ويُعيدوا ترتيب الـ states كل خطوة. سريع وبيستغل ميزة Mamba الحقيقية: **O(1) لكل token**.
2. **T0 / M3 (بسيط):** في كل خطوة ولكل beam بيستدعوا `model(...)` على كامل الجملة من جديد (من غير KV-cache ولا SSM-cache). أسهل في القراءة لكن أبطأ.

---

## ٦ · التقييم: إزاي نعرف الموديل «كويس»؟

![أدوات التقييم](../assets/eval-metrics.svg)

- **T0:** بيعرض corpus BLEU لكل seed + المتوسط والانحراف المعياري بس (`t0_results.json`).
- **M1 / M2 / M3:** فيه «Shared Evaluation Core» واحد مكرر في الثلاثة (M1 `596-634`، M2 `659-697`، M3 `1116-1154`) بيحسب:

| المقياس | يقيس إيه | الأفضل |
|---|---|---|
| **BLEU** | تطابق n-grams (1–4) مع الترجمة المرجعية + عقوبة القصر | أعلى |
| **95% CI of BLEU** | فترة ثقة بـ ٢٠٠ إعادة سحب (bootstrap) للجمل | أضيق |
| **chrF** | تشابه character n-grams (أرحم للتصريفات) | أعلى |
| **TER** | عدد التعديلات (إدراج/حذف/استبدال/نقل) | أقل |
| **Length R²** | مدى ملاءمة طول الترجمة لطول المرجع (رقم!) | أقرب لـ 1 |
| **Perplexity** | `exp(mean NLL)` على test tokens تحت teacher forcing | أقل |
| **Token accuracy** | نسبة الـ tokens اللي الموديل اختارها صح (top-1) | أعلى |
| **Exact match** | نسبة الجمل المطابقة تماماً | أعلى |

> **تنبيه علمي موجود في الكود نفسه:** `R²` مقياس انحدار، فلا يُطبّق على الكلمات،
> لكن على خاصية عددية واحدة هي «طول الجملة بالكلمات». عشان كده بيتسمّى **Length R²** مش «translation R²».

---

## ٧ · خريطة المخرجات (Outputs)

| الموديل | مجلد المخرجات | أهم الملفات |
|---|---|---|
| T0 | `shared_outputs/` + `t0_outputs/` | `shared.model`, `*.tsv`, `*_ids.jsonl`, `t0_seed*.pt`, `t0_results.json` |
| M1 | `m1_outputs/` | `m1_seed*.pt`, `m1_eval_results.json`, `m1_plots.png`, `m1_metric_bars.png` |
| M2 | `m2_outputs/` | `m2_seed*.pt`, `m2_eval_results.json`, `m2_plots.png`, `m2_metric_bars.png` |
| M3 | `m3_cpu/` + `m3_cpu_outputs/` | `mamba3.py`, `best_mamba3_nmt.pt`, `m3_eval_results.json`, `m3_plots.png` |

> كل المجلدات دي في `.gitignore`، لأنها نتائج تشغيل مش ملفات مصدر.

---

## التالي

ابدأ بـ **[T0 · Transformer بالتفصيل الممل](02-T0-TRANSFORMER.md)** عشان T0 هو اللي بيخلّق `shared_outputs/`،
وبعدها امشي على M1 ← M2 ← M3.
