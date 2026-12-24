# ٠٩ · دليل التشغيل العملي (من الصفر لحد ترجمة حقيقية)

[← الـ GUI](07-GUI.md) · [دليل القراءة](00-GUIDE.md) · [الرئيسية](../README.md)

## ١ · التثبيت

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

اللي بيتثبّت: `torch`, `numpy`, `sentencepiece`, `sacrebleu`, `mambapy` (لـ M1),
`einops` + `tqdm` + `matplotlib` (لـ M3 والرسومات).

> **GPU:** M1 وM2 وM3 بيجبروا على CUDA (`raise RuntimeError` لو مفيش GPU).
> T0 بيشتغل على CPU أو GPU. لو عندك GPU تأكد إن نسخة `torch` المثبّتة بتدعم CUDA.

---

## ٢ · ترتيب التشغيل (مهم جداً)

```text
1) T0  ← يخلّق shared_outputs/ (الداتا + الـ tokenizer المشترك)
   │
   ├── 2) M1   (يقرأ shared_outputs فقط)
   ├── 3) M2   (يقرأ shared_outputs فقط)
   └── 4) M3   (يقرأ shared_outputs + ينزّل mamba3.py)
```

### الخطوة ١: T0 (إلزامية أولاً)

```bash
python3 codes/Machine_translation_gpu_full_run.py
```

الناتج:
- `shared_outputs/shared.model` (الـ tokenizer المشترك)
- `shared_outputs/{train,validation,test}.tsv` و`*_ids.jsonl`
- `t0_outputs/t0_seed1.pt`, `t0_seed2.pt`, `t0_results.json`

> **لو هتجرّب بسرعة:** `SMOKE=1 python3 codes/Machine_translation_gpu_full_run.py`
> بس **ما تستخدمش الـ shared_outputs الناتجة عن Smoke في المقارنة النهائية** لأن `vocab_size` هيبقى ٨٠٠ بدل ٤٠٠٠.

### الخطوة ٢: M1

```bash
python3 codes/M1_BiMamba1_NMT_with_eval_GPU_run.py
```
الناتج في `m1_outputs/`: `m1_seed1.pt`, `m1_seed2.pt`, `m1_eval_results.json`, `m1_plots.png`, `m1_metric_bars.png`.

### الخطوة ٣: M2

```bash
python3 codes/M2_BiMamba2_NMT_with_eval.py
```
الناتج في `m2_outputs/`: نفس نمط M1.

### الخطوة ٤: M3

```bash
python3 codes/M3_BiMamba3_NMT_with_eval.py
```
- بينزّل `mamba3_cpu/mamba3.py` من `BarryWangQwQ/Mamba-3` (فرع `main`) تلقائياً.
- الناتج في `m3_cpu_outputs/`: `best_mamba3_nmt.pt`, `m3_eval_results.json`, `m3_plots.png`.
- ⚠️ احفظ نسخة من `mamba3_cpu/mamba3.py` عشان تضمن تكرار النتائج لو الملف اتغيّر على GitHub.

---

## ٣ · متغيرات بيئية مفيدة لـ M1 / M2 / M3

| المتغير | المعنى | مثال |
|---|---|---|
| `SMOKE=1` | تشغيل سريع بحجم صغير للتحقق من سلامة الكود | `SMOKE=1 python3 codes/M2_...py` |
| `CFG_OVERRIDE` | تعديل أي مفتاح في `CFG` كـ JSON بدون تعديل الملف | `CFG_OVERRIDE='{"dropout":0.2}' python3 codes/M1_...py` |
| `SUBSET` | تقليص عدد الجمل (يأخذ أول N بعد التقسيم) | `SUBSET=5000 python3 codes/M1_...py` |
| `N_TEST_EVAL` | تقييم على أول N جملة من test بس | `N_TEST_EVAL=200 python3 codes/M2_...py` |

> تذكير: في M1/M2، `SUBSET` و`N_TEST_EVAL` بيتقرؤوا تاني بعد تعريف `CFG` (شوف ملاحظات التقارير)،
> فمرّرهم دايماً كمتغيرات بيئية.

---

## ٤ · تشغيل الـ GUI مع الأوزان الحقيقية

بعد ما تدرّب (أو تجيب checkpoints جاهزة):

```bash
mkdir -p checkpoints
cp t0_outputs/t0_seed1.pt      checkpoints/
cp m1_outputs/m1_seed1.pt      checkpoints/
cp m2_outputs/m2_seed1.pt      checkpoints/
cp m3_cpu_outputs/best_mamba3_nmt.pt checkpoints/
# لـ M3 كمان: تأكد إن mamba3_cpu/mamba3.py موجود
python3 gui/server.py
```

تقدر تغيّر مكان الأوزان بـ:
```bash
GUI_CHECKPOINT_DIR=/path/to/weights GUI_SHARED_DIR=/path/to/shared_outputs python3 gui/server.py
```

افتح `http://localhost:8000` → البطاقات اللي ليها وزن هتظهر بـ 🟢 «وزن محمّل»،
والباقي يفضل 🟠 «معاينة (بدون checkpoint)» بوضوح.

---

## ٥ · استكشاف الأخطاء الشائعة

| الرسالة / العَرَض | السبب | الحل |
|---|---|---|
| `FileNotFoundError: Run Machine_translation.ipynb first` | `shared_outputs/` غير موجود | شغّل T0 أولاً بالوضع العادي |
| `This notebook kernel cannot access CUDA` | مفيش GPU / CUDA | شغّل على جهاز فيه NVIDIA + `torch` CUDA، أو استخدم T0 على CPU |
| vocab طلع ٨٠٠ بدل ٤٠٠٠ | T0 اشتغل بـ `SMOKE=1` | احذف `shared_outputs/` وأعد تشغيل T0 بدون Smoke |
| `ModuleNotFoundError: mambapy` | ناقص حزمة M1 | `pip install mambapy` |
| `ModuleNotFoundError: einops` / `tqdm` | ناقص حزم M3 | `pip install einops tqdm` |
| الـ GUI بيقول «وضع تجريبي» رغم وجود checkpoint | اسم الملف مش مطابق أو مسار غلط | راجع الجدول في [docs/07-GUI.md](07-GUI.md#🟢-الترجمة-الحقيقية-live) و`GUI_CHECKPOINT_DIR` |
| `mamba3.py` فشل في M3 | تنزيل GitHub أو اعتماد ناقص | احط نسخة محلية في `mamba3_cpu/` وثبّت `einops` |
| الـ sanity check فشل (`assert d1 < 1e-4` / `d2 < 1e-3`) | تعديل في منطق الـ reversal أو الـ `step()` | راجع `make_rev_idx` / `reverse_padded` / `step()` قبل أي تدريب |

---

## ٦ · إعادة توليد الرسومات

كل الرسومات (SVG) في `assets/` متولّدة من سكربت واحد بدون أي مكتبات:

```bash
python3 assets/generate_assets.py
```

---

**[← الـ GUI](07-GUI.md)** · **[الرئيسية](../README.md)**
