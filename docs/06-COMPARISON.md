# ٠٧ · المقارنة الكاملة بين الأربعة

[← M3](05-M3-BIMAMBA3.md) · [الـ GUI](07-GUI.md) · [التشغيل](08-RUNNING.md)

> **قاعدة أساسية:** الريبو ده بيشرح الأكواد الأربعة **without shipping trained weights**،
> فمفيش أرقام BLEU جاهزة هنا. الجداول أدناه مقارنة **مخرجة من الكود نفسه** (معاملات، خيارات، خوارزميات)،
> أما النتائج العددية فبتطلع لما تشغّل كل كود على داتاك وتقارن ملفات `*_eval_results.json`.

![مقارنة المعماريات](../assets/architecture-comparison.svg)

---

## ١ · جدول المعمارية (ماذا يوجد داخل كل بلوك؟)

| | **T0 · Transformer** | **M1 · BiMamba1** | **M2 · BiMamba2** | **M3 · BiMamba3** |
|---|---|---|---|---|
| **الملف** | `Machine_translation_gpu_full_run.py` | `M1_BiMamba1_NMT_with_eval_GPU_run.py` | `M2_BiMamba2_NMT_with_eval.py` | `M3_BiMamba3_NMT_with_eval.py` |
| **الأسطر** | ٤٣٢ | ٧٥١ | ٨١٤ | ١٢٦٧ |
| **مصدر البلوك** | `torch.nn.MultiheadAttention` | `mambapy` (S6) | **مكتوب من الصفر** (SSD) | `mamba3.py` خارجي |
| **Encoder** | Self-Attention + FFN | Fwd S6 + Bwd S6 + merge | Fwd SSD + Bwd SSD + merge | Fwd Mamba3 + Bwd Mamba3 + FFN |
| **Decoder** | Causal Self-Attn + Cross-Attn + FFN | Causal S6 + Cross-Attn | Causal SSD + Cross-Attn | Mamba3 + Cross-Attn + FFN |
| **Positional Encoding** | ✅ sin/cos | ❌ (الـ recurrence كافي) | ❌ (الـ recurrence كافي) | ✅ sin/cos |
| **FFN لكل بلوك** | ✅ ReLU 4d | ❌ | ❌ | ✅ GELU 4d |
| **Weight Tying** | ❌ (`nn.Linear` منفصل) | ✅ (`emb.weight.T`) | ✅ (`emb.weight.T`) | ❌ (`nn.Linear` منفصل) |
| **حالة التوليد** | لا يوجد cache | `conv_state` + `ssm_state`, `step()` | `conv_state` + `ssm_state`, `step()` | لا يوجد cache |
| **تعقيد الانتباه الذاتي** | $O(L^2)$ | $O(L)$ SSM + $O(L^2)$ cross-attn | $O(L)$ SSD + $O(L^2)$ cross-attn | $O(L)$ Mamba3 + $O(L^2)$ cross-attn |

![نمط التعقيد](../assets/complexity.svg)

---

## ٢ · جدول الهايبربارامترات (من `CFG` مباشرة)

| | T0 | M1 | M2 | M3 |
|---|---|---|---|---|
| `vocab_size` | ٤٠٠٠ | ٤٠٠٠ | ٤٠٠٠ | ٤٠٠٠ |
| `max_len` | ٦٤ | ٦٤ | ٦٤ | ٦٤ |
| `split_seed` | ٤٢ | ٤٢ | ٤٢ | ٤٢ |
| `d_model` | **٢٥٦** | **٥١٢** | **٥١٢** | **١٢٨** |
| طبقات Enc / Dec | ٣ / ٣ | ٣ / ٣ | ٣ / ٣ | ٣ / ٣ |
| `d_ff` | ١٠٢٤ | — | — | `4 × d_model = 512` |
| `d_state` | — | **١٦** | **٦٤** | **١٦** |
| `d_conv` | — | ٤ | ٤ | (داخل Mamba3) |
| `expand` | — | ٢ | ٢ | ٢ |
| `headdim` / `chunk` | — | — | **٦٤ / ١٦** | **٣٢ / —** |
| `n_heads` (cross-attn) | ٨ | ٨ | ٨ | **٤** (hardcode) |
| `batch_size` | ٦٤ | ٦٤ | ٦٤ | **١٦** |
| `epochs` | ٢٥ | ٢٥ | ٢٥ | ١ (smoke) + ٢٥ |
| `lr` | ٥e-٤ | ٥e-٤ | ٥e-٤ | ٥e-٤ |
| `warmup` | **لا يوجد** | **٤٠٠** | **٤٠٠** | **٢٠** |
| `weight_decay` | ٠٫٠١ | ٠٫٠١ (باستثناءات) | ٠٫٠١ (باستثناءات) | ٠٫٠١ |
| `dropout` | **٠٫١** | **٠٫٣** | **٠٫٣** | **٠٫٣** |
| `label_smoothing` | ٠٫١ | ٠٫١ | ٠٫١ | ٠٫١ |
| `beam` / `α` | ٤ / ٠٫٦ | ٤ / ٠٫٦ | ٤ / ٠٫٦ | ٤ / ٠٫٦ |
| `seeds` المنفّذة فعلياً | `[1, 2]` | `[1, 2]` | `[1, 2]` | **`[1]` فقط** |
| GPU مطلوب؟ | لا (CPU/GPU) | **نعم CUDA** | **نعم CUDA** | **نعم CUDA** |

![منحنيات LR](../assets/lr-schedules.svg)

---

## ٣ · جدول معاملة الداتا والتدريب

| | T0 | M1 | M2 | M3 |
|---|---|---|---|---|
| مصدر الجمل | `shared_outputs/*_ids.jsonl` | `shared_outputs/*.tsv` + `sp` | `shared_outputs/*.tsv` + `sp` | `shared_outputs/*.tsv` + `sp` |
| `BOS` في الـ src؟ | ❌ | ❌ | ❌ | ✅ |
| الجمل الأطول من `max_len` | **تُقتطع** (truncate) | **تُحذف** في التدريب (`drop_long=True`) | **تُحذف** في التدريب | **تُقتطع** |
| Teacher forcing | `BOS + tgt[:-1]` | `[BOS] + tgt`, `tgt + [EOS]` | زي M1 | `tgt[:, :-1]` / `tgt[:, 1:]` |
| Loss | CE + smoothing, ignore PAD | CE + smoothing, ignore PAD | CE + smoothing, ignore PAD | CE `reduction="sum"` / tokens |
| Optimizer groups | مجموعة واحدة | decay / no-decay (`A_log`, `D`, bias) | + `dt_bias` | مجموعة واحدة |
| Grad clipping | ١٫٠ | ١٫٠ | ١٫٠ | ١٫٠ |
| حفظ أفضل نموذج | أقل dev loss | أقل dev loss | أقل dev loss | أقل val loss |
| شكل الـ checkpoint | `state_dict` خام | `dict(cfg, vocab, state, ...)` | `dict(cfg, vocab, state, ...)` | `dict(epoch, model_state_dict, ...)` |

---

## ٤ · جدول التوليد والتقييم

| | T0 | M1 | M2 | M3 |
|---|---|---|---|---|
| تنفيذ Beam | بسيط، غير مجمّع، يعيد تشغيل الموديل لكل beam | **مجمّع + `step()` + إعادة ترتيب الحالات** | **مجمّع + `step()` + إعادة ترتيب الحالات** | بسيط، غير مجمّع |
| تطبيع الطول | `length ** 0.6` | `length ** 0.6` | `length ** 0.6` | `length ** 0.6` |
| اختبارات سلامة | لا يوجد | Padding + Step | Padding + Step (SSD == recurrence) | Forward + Backward + Causality |
| BLEU | ✅ | ✅ | ✅ | ✅ |
| 95% CI / chrF / TER / Length R² | ❌ | ✅ | ✅ | ✅ |
| Perplexity / Token accuracy | ❌ | ✅ | ✅ | ✅ |
| رسومات matplotlib | ❌ | ✅ ٢×٢ + أعمدة | ✅ ٢×٢ + أعمدة | ✅ ٢×٢ فقط |

![أدوات التقييم](../assets/eval-metrics.svg)

---

## ٥ · «مين فيهم أنسب لمشروعنا؟» — خلاصة تحليلية بلا أرقام مُختلقة

لو هدفنا بس **Translator عربي → إنجليزي** وندّرب على داتا بحجم `ara_.txt`:

| المعيار | المرشّح الأقوى | السبب من الكود |
|---|---|---|
| **أسهل تشغيل وأقل اعتماديات** | **T0** | بيشتغل CPU/GPU، من غير `mambapy` ولا تنزيل خارجي، وبيخلّق `shared_outputs/` |
| **أسرع استنتاج (live typing)** | **M1 / M2** | الـ `step()` بذاكرة مخزّنة + beam مجمّع = O(1) لكل token |
| **أحدث صياغة رياضية وأسرع تدريب SSM** | **M2** | SSD بـ einsums يستغل Tensor Cores، و`d_state=64` |
| **أقرب للـ Transformer في الهيكل** | **M3** | PE + GELU FFN + Cross-Attn |
| **أعدل مقارنة مع M1** | **M2** | كل شئ متطابق إلا البلوك |
| **جاهزية بروتوكول التقييم** | **M1 / M2** | seedين + Extended Evaluation + رسوم مقارنة |

> **الخلاصة العملية للـ GUI:** الأكواد الأربعة بتستخدم نفس الـ `shared.model`، فالواجهة تقدر تبدّل بينها
> بمجرد توفر checkpoint لكل موديل — وده بالظبط اللي بيوفّره [`gui/inference.py`](../gui/inference.py).

---

## ٦ · قائمة فحص «المقارنة العادلة» (Fair-comparison checklist)

قبل ما تكتب أي استنتاج «موديل X أحسن من Y»، تأكد من كل دول:

- [ ] **شغّلت T0 أولاً بالوضع العادي** (بدون `SMOKE=1`) عشان `shared_outputs/` يبقى vocab ٤٠٠٠.
- [ ] **نفس الـ test set** لكل موديل (الـ `split_seed=42`).
- [ ] **نفس `beam=4` و`max_len=64` و`α=0.6`** (موجود في كل الأكواد).
- [ ] **٢ seed على الأقل لكل موديل** + mean/std — ⚠️ M3 حالياً بيعمل seed واحد بس.
- [ ] **سجّلت عدد المعاملات** (`count_params` / `parameter_count`) — الموديلات مش بنفس الحجم.
- [ ] **انتبهت لفرق معاملة الجمل الطويلة** (M1/M2 بيحذفوا، T0/M3 بيقتطعوا).
- [ ] **انتبهت لفرق المرجع في BLEU** (M1/M2 مقابل نص TSV، M3 مقابل نص مُعاد فكّه من tokenizer).
- [ ] **سجّلت زمن الترجمة وذروة الذاكرة** (M1/M2 بيطبعوا `ms/sentence` و`peak_mem_mb`، التانيين لا).
- [ ] **ما قارنتش Length R² على إنه «دقة ترجمة»** — هو مقياس لتطابق الطول بس.
- [ ] **وثّقت إصدار `mamba3.py`** لو شغّلت M3 (الأفضل تحفظ نسخة محلية).

---

**[← M3](05-M3-BIMAMBA3.md)** · **[التالي: دليل الـ GUI](07-GUI.md)**
