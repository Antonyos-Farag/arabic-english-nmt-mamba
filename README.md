<div align="center">

# 🇪🇬🇬🇧 من العربية للإنجليزية: رحلة ترجمة عصبية عبر ٤ معماريات

**Transformer → Mamba 1 → Mamba 2 → Mamba 3**

[![Arabic → English NMT](assets/pipeline.svg)](assets/pipeline.svg)

</div>

> **الهدف من الريبو ده بسيط جداً:** عمل **Translator** من العربية للإنجليزية.
> بس عشان نختار أحسن معمارية، جرّبنا **٤ أكواد** على **نفس الداتا، نفس التقسيم، نفس الـ Tokenizer، نفس التقييم**:
> `T0: Transformer`، `M1: BiMamba1`، `M2: BiMamba2`، `M3: BiMamba3`.
> كل كود هنا مشروح **سطر بسطر / خلية بخلية**، مع رسومات وألوان وخريطة تتنقل فيها من غير ما تتيه.

---

## 🧭 ابدأ من هنا: خريطة الريبو (Index)

| لو عايز… | افتح | فيه إيه |
|---|---|---|
| فهم عام للفكرة والداتا قبل أي حاجة | **[٠٢ · نظرة عامة](docs/01-OVERVIEW.md)** | الداتا، التنظيف، التقسيم ٨٠/١٠/١٠، الـ Shared BPE، التقييم العادل |
| تعرف تقرأ الريبو بالترتيب الصح | **[٠١ · دليل القراءة](docs/00-GUIDE.md)** | شجرة قرار: «أنا جاي عايز إيه؟» + ترتيب مقترح |
| تفهم **كود T0 (Transformer)** بالتفصيل الممل | **[T0](docs/02-T0-TRANSFORMER.md)** | ٤٣٢ سطر، من `import` لحد `translate()` |
| تفهم **كود M1 (BiMamba1 / S6)** بالتفصيل الممل | **[M1](docs/03-M1-BIMAMBA1.md)** | ٧٥١ سطر، الـ Selective SSM، الباكوارد الآمن للـ Padding، الـ `step()` |
| تفهم **كود M2 (BiMamba2 / SSD)** بالتفصيل الممل | **[M2](docs/04-M2-BIMAMBA2.md)** | ٨١٤ سطر، الـ Chunked SSD، الفرق الدقيق عن M1 |
| تفهم **كود M3 (BiMamba3)** بالتفصيل الممل | **[M3](docs/05-M3-BIMAMBA3.md)** | ١٢٦٧ سطر، `mamba3.py` الخارجي، الـ FFN، والملاحظات النقدية |
| تقارن الأربعة جنب بعض | **[المقارنة الكاملة](docs/06-COMPARISON.md)** | جداول هندسة + هايبربارامترات + تقييم + نقاط عدالة |
| **تشغّل الواجهة وتكتب كلمة فتترجم لك** | **[الـ GUI](docs/07-GUI.md)** | اختيار الموديل، ترجمة فورية أثناء الكتابة، مقارنة الأربعة |
| تشغّل الكودs وتحمّل checkpoint | **[دليل التشغيل](docs/08-RUNNING.md)** | الأوامر، المتغيرات البيئية، ترتيب التنفيذ، استكشاف الأخطاء |

---

## 🎨 بطاقات الموديلات الأربعة

| | الموديل | Encoder | Decoder | الملف | التقرير |
|---|---|---|---|---|---|
| 🟣 | **T0** · Transformer | Self-Attention (O(L²)) | Self-Attn + Cross-Attn + FFN | [`codes/Machine_translation_gpu_full_run.py`](codes/Machine_translation_gpu_full_run.py) | [التفصيل](docs/02-T0-TRANSFORMER.md) |
| 🟢 | **M1** · BiMamba1 (S6) | Fwd S6 + Bwd S6 | Causal S6 + Cross-Attn | [`codes/M1_BiMamba1_NMT_with_eval_GPU_run.py`](codes/M1_BiMamba1_NMT_with_eval_GPU_run.py) | [التفصيل](docs/03-M1-BIMAMBA1.md) |
| 🟠 | **M2** · BiMamba2 (SSD) | Fwd SSD + Bwd SSD | Causal SSD + Cross-Attn | [`codes/M2_BiMamba2_NMT_with_eval.py`](codes/M2_BiMamba2_NMT_with_eval.py) | [التفصيل](docs/04-M2-BIMAMBA2.md) |
| 🟣 | **M3** · BiMamba3 | Fwd + Bwd Mamba3 + PE + FFN | Mamba3 + PE + Cross-Attn + FFN | [`codes/M3_BiMamba3_NMT_with_eval.py`](codes/M3_BiMamba3_NMT_with_eval.py) | [التفصيل](docs/05-M3-BIMAMBA3.md) |

![مقارنة المعماريات](assets/architecture-comparison.svg)

---

## 🖥️ الواجهة الرسومية (GUI)

اختار الموديل، اكتب عربية، والترجمة بتطلع **فوراً أثناء الكتابة** (Live typing)، مع وضع «قارن الأربعة» جنب بعض.

```bash
python3 gui/server.py
# افتح: http://localhost:8000
```

- **وضع المعاينة (Demo):** بيشتغل فوراً من غير GPU ولا حزم إضافية — واضح ومكتوب على الواجهة إنه معاينة للواجهة فقط، مش موديل مدرب.
- **وضع الترجمة الحقيقية:** لو حطّيت `shared_outputs/shared.model` وملفات الـ checkpoints في `checkpoints/` مع تثبيت `requirements.txt`، الواجهة بتحمّل الموديل المختار وتترجم بيه فعلياً. التفاصيل في [docs/07-GUI.md](docs/07-GUI.md).

> **ملاحظة أمانة علمية:** الريبو ده بيشرح الأكواد وبيوفّر واجهة تشغيل، **ولا فيه أوزان مدربة (checkpoints) ولا أرقام BLEU مُختلقة**. أي نتيجة بتظهر في وضع الـ Demo معروفة ومُعلّمة كده، وأرقام التقييم الحقيقية بتطلع بس لما تشغّل الأكواد على داتاك.

---

## 🗂️ هيكل الملفات

```text
.
├── README.md                    ← أنت هنا: الصفحة الرئيسية والـ Index
├── docs/
│   ├── 00-GUIDE.md              ← دليل القراءة (ابدأ منه لو تايه)
│   ├── 01-OVERVIEW.md           ← الفكرة العامة + خط أنابيب الداتا
│   ├── 02-T0-TRANSFORMER.md     ← شرح مفصّل لكود T0
│   ├── 03-M1-BIMAMBA1.md        ← شرح مفصّل لكود M1
│   ├── 04-M2-BIMAMBA2.md        ← شرح مفصّل لكود M2
│   ├── 05-M3-BIMAMBA3.md        ← شرح مفصّل لكود M3
│   ├── 06-COMPARISON.md         ← مقارنة شاملة + جدول عدالة
│   ├── 07-GUI.md                ← شرح واستخدام الواجهة الرسومية
│   └── 08-RUNNING.md            ← تشغيل وتنزيل الداتا والـ checkpoints
├── assets/
│   ├── generate_assets.py       ← مولّد كل الرسومات (SVG) من غير مكتبات
│   └── *.svg                    ← ١٢ رسم توضيحي ومخطط
├── codes/                       ← الأكواد الأربعة الأصلية كما هي تماماً
└── gui/
    ├── index.html / styles.css / app.js   ← الواجهة (بدون أي تبعيات)
    ├── server.py                ← سيرفر محلي بـ Python القياسي
    └── inference.py             ← جسر التشغيل الحقيقي عند توفر الـ checkpoints
```

---

## 📌 قاعدة ذهبية قبل القراءة

كل الموديلات بتقرأ من **`shared_outputs/`** اللي بيخلقها كود `T0` أول مرة:
`train.tsv` · `validation.tsv` · `test.tsv` · `*_ids.jsonl` · `shared.model`.
فـ **أول خطوة دايماً هي تشغيل T0**، وبعدها أي موديل من M1 / M2 / M3 يشتغل مستقل.
شوف [دليل التشغيل](docs/08-RUNNING.md) للتفاصيل.
