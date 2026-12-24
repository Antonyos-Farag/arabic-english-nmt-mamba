# ٠٤ · M1 — BiMamba1 (S6) + Hybrid Decoder بالتفصيل الممل

[← T0](02-T0-TRANSFORMER.md) · [التالي: M2](04-M2-BIMAMBA2.md) · [المقارنة](06-COMPARISON.md)

## 🪪 بطاقة الملف

| | |
|---|---|
| **الملف** | [`codes/M1_BiMamba1_NMT_with_eval_GPU_run.py`](../codes/M1_BiMamba1_NMT_with_eval_GPU_run.py) |
| **الأصل** | محوّل من `M1_BiMamba1_NMT_with_eval_GPU_run.ipynb` (٢٩ خلية) |
| **عدد الأسطر** | ٧٥١ سطر |
| **العنوان** | ROB 301 – Arabic → English NMT: Model M1 |
| **المعمارية** | Encoder: **BiMamba1** (Forward S6 + Backward S6) · Decoder: **Causal Mamba1 + Cross-Attention** |
| **البلوك** | `mambapy.mamba.MambaBlock` (pure PyTorch، من غير تجميع CUDA) |
| **المخرجات** | `m1_outputs/m1_seed*.pt` · `m1_eval_results.json` · `m1_plots.png` · `m1_metric_bars.png` |

![معمارية M1](../assets/m1-bimamba1.svg)

---

## 🗺️ خريطة الكود (خلية بخلية)

| الخلية | الأسطر | الوظيفة |
|---|---|---|
| Cell 1 | `4-16` | العنوان + «Design choices» المهمة للتقرير |
| Cell 3 | `22-86` | استيراد `mambapy`، إجبار CUDA، `CFG`، `SMOKE` / `CFG_OVERRIDE` / `SUBSET`، `set_seed` |
| Cell 5 | `92-168` | التحقق من وجود `shared_outputs/` وتحميل التقسيم الجاهز والـ tokenizer |
| Cell 7 | `175-200` | `encode_pair`, `PairDS`, `pad_to`, `collate`, فلترة الجمل الطويلة |
| Cell 9 | `203-242` | `MambaBlock` (غلاف على `mambapy`) + `init_state()` + `step()` |
| Cell 11 | `245-289` | `make_rev_idx` / `reverse_padded` + `BiMambaEncoderLayer` + `HybridDecoderLayer` |
| Cell 13 | `292-342` | `MambaNMT` الكامل + `count_params` |
| Cell 15 | `345-369` | **Sanity checks**: اختبار الـ Padding واختبار الـ `step()` |
| Cell 17 | `372-431` | `beam_search` المجمّع + `translate_texts` + `evaluate_bleu` |
| Cell 19 | `434-516` | `make_optimizer`, `lr_at`, `dev_loss`, `train_model` + تدريب seed ١ و٢ |
| Cell 21 | `519-550` | جدول النتائج + BLEU حسب طول الجملة + تحليل الأخطاء |
| Cell 23 | `553-573` | `load_m1()` + `translate()` + أمثلة |
| Cell 25 | `576-634` | **Shared Evaluation Core** (BLEU / CI / chrF / TER / Length R² / PPL / Token acc) |
| Cell 26 | `636-674` | `teacher_forced_metrics` + جدول المتوسط والانحراف + `m1_eval_results.json` |
| Cell 28-29 | `677-751` | رسومات matplotlib (٢×٢ + أعمدة المقاييس) وحفظ PNG |

---

## ١ · الإعداد و `CFG` (الأسطر `22-86`)

### إجبار GPU

```python
if not torch.cuda.is_available():
    raise RuntimeError("This notebook kernel cannot access CUDA. ...")
DEVICE = torch.device("cuda:0")
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
```

على عكس T0، **M1 ما بيشتغلش على CPU إطلاقاً** وبي رمي استثناء واضح لو مفيش CUDA.
`set_float32_matmul_precision("high")` بيسمح لـ TF32 على Tensor Cores (أسرع بدقة أقل قليلاً).

### التكوين

| المفتاح | القيمة | ملاحظة |
|---|---|---|
| `split_seed` / `vocab_size` / `max_len` | `42` / `4000` / `64` | **مطابق لـ T0** |
| `batch_size` / `epochs` / `seeds` | `64` / `25` / `[1, 2]` | مطابق |
| `lr` / `weight_decay` / `label_smoothing` | `5e-4` / `0.01` / `0.1` | مطابق |
| `warmup` | `400` | **جديد** (T0 مفيهوش) |
| `dropout` | `0.3` | أعلى من T0 (٠٫١) |
| `beam` / `len_alpha` | `4` / `0.6` | مطابق |
| `d_model` | `512` | **ضعف T0** |
| `n_enc` / `n_dec` | `3` / `3` | مطابق |
| `d_state` / `d_conv` / `expand` | `16` / `4` / `2` | معاملات Mamba1 S6 |
| `n_heads` | `8` | **رؤوس الـ Cross-Attention فقط** (مش رؤوس SSM) |

متغيرات بيئية مفيدة:
```bash
SMOKE=1            # د_model=64, epochs=3, seeds=[1], ...
CFG_OVERRIDE='{"dropout":0.2}'   # تعديل سريع من غير ما تعدّل الملف
SUBSET=2500        # تقليص حجم الداتا
N_TEST_EVAL=100    # تقييم على ١٠٠ جملة بس للتجربة
```
> ⚠️ **فخّ في الكود:** الأسطر `80-81` بتقرأ `SUBSET` و`N_TEST_EVAL` بقيم Smoke،
> ثم الأسطر `153-154` بتعيد تعريفهم بـ `0` (يعني `None`) فـ **القيم الأولى بتتكتب فوقها**.
> لو عايز تستخدمهم، حطّهم في البيئة واعرف إن التعريف التاني بيقرأ من البيئة كمان فهيشتغل بس لما تمرّرهم أنت.

---

## ٢ · تحميل الأصول المشتركة (الأسطر `99-168`)

```python
DATA_DIR = Path("shared_outputs")
required = [DATA_DIR / f"{s}.tsv" for s in ("train", "validation", "test")] + \
           [DATA_DIR / f"{s}_ids.jsonl" for s in ("train", "validation", "test")] + \
           [DATA_DIR / "shared.model"]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise FileNotFoundError("Run Machine_translation.ipynb first. Missing: " + ...)
```

الموديل **ما بيعملش أي preprocessing ولا tokenizer جديد**: بيقرأ `shared.model` وبياخد منه `PAD, UNK, BOS, EOS, V`.
دي نقطة جوهرية في المقارنة العادلة.

---

## ٣ · Dataset و Teacher Forcing (الأسطر `176-207`)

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

- `train_ds = PairDS(train_pairs, drop_long=True)` → **بيحذف** أي جملة طولها `>= 64` token من أي جهة (عشان ما يتدربش على مقاطع مقطوعة).
- `dev_ds` من غير فلترة.
- `pad_to()` بيحشو بـ `PAD` لأطول جملة في الـ batch (`B × L`).
- `collate()` بيرجّع `(src, dec_in, dec_target)` كـ `LongTensor`.

---

## ٤ · قلب Mamba1: الـ Selective SSM (S6) (الأسطر `203-242`)

### الفكرة الرياضية

بدل ما كل token «ينظر» لكل الـ tokens السابقة (انتباه $O(L^2)$)، الـ SSM بيحتفظ بـ **حالة مخفية $h_t$** بتتحدّث خطوة بخطوة:

$$h_t = \exp(\Delta_t A) \odot h_{t-1} + (\Delta_t B_t)\, x_t$$
$$y_t = C_t\, h_t + D\, x_t$$

شكل الحالة: `h` بحجم `[d_inner × d_state]` حيث `d_inner = expand × d_model = 1024` و`d_state = 16`.

**إيه اللي خلّاها «Selective» (S6)؟**
إن $\Delta_t, B_t, C_t$ **مش ثوابت ولا معاملات بس، دي بتتولّد من الـ input $x_t$ نفسه**:
فالموديل يقرر لكل token يُحدّث الذاكرة بسرعة كبيرة ولا صغيرة (يتذكّر / ينسى بشكل انتقائي)،
ودي هي القفزة اللي ميزت Mamba عن SSMs القديمة.

البلوك كمان فيه:
- **Causal depth-wise convolution** (`d_conv = 4`) قبل الـ SSM لالتقاط أنماط محلية قصيرة،
- **SiLU gate**،
- **in_proj / out_proj**.

### الغلاف في الكود

```python
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        self.config = MambaConfig(d_model=d_model, n_layers=1,
                                  d_state=d_state, d_conv=d_conv, expand_factor=expand)
        self.block = MambaSSMBlock(self.config)      # من مكتبة mambapy

    def forward(self, x):                            # تدريب: تسلسل كامل (B, L, d)
        return self.block(x)

    def init_state(self, batch_size, device):        # حالة ابتدائية فاضية
        inputs = torch.zeros(batch_size, self.config.d_inner,
                             self.config.d_conv - 1, device=device,
                             dtype=self.block.in_proj.weight.dtype)
        return None, inputs                          # (ssm_state=None, conv_state)

    def step(self, x, state):                        # استنتاج: token واحد
        return self.block.step(x, state)
```

> **نقطة تصميم مهمة:** الكود ما كتبش S6 من الصفر، استخدم `mambapy` (pure PyTorch) عشان يشتغل على أي GPU من غير `selective_scan_cuda` ولا تجميع C++.
> (في المقابل M2 كتب SSD من الصفر، وM3 استورد `mamba3.py` خارجي — شوف [المقارنة](06-COMPARISON.md)).

![S6 مقابل SSD](../assets/ssm-vs-ssd.svg)

---

## ٥ · الإنجكودر الثنائي الاتجاه + الحماية من الـ Padding (الأسطر `245-271`)

المشكلة: عشان تعمل «Backward Mamba» لازم تقلب الجملة، **لكن لو قلبت الـ batch كله فالـ PAD هييجي في الأول** وبيفسد الـ scan.

الحل في الكود أنيق جداً:

```python
def make_rev_idx(lengths, L):
    t = torch.arange(L, device=lengths.device).unsqueeze(0)   # (1, L)
    n = lengths.unsqueeze(1)                                  # (B, 1)
    return torch.where(t < n, n - 1 - t, t)                   # (B, L)

def reverse_padded(x, rev_idx):
    return torch.gather(x, 1, rev_idx.unsqueeze(-1).expand_as(x))
```

مثال لجملة طولها الحقيقي `n = 4` داخل batch طوله `L = 8`:

![عكس آمن للـ Padding](../assets/padding-reversal.svg)

- للـ tokens الحقيقية (`t < n`): `idx[t] = n - 1 - t` ← انعكاس.
- للـ PAD (`t >= n`): `idx[t] = t` ← يفضل في مكانه في الآخر.
- **Collapse**: الانعكاس معكوس نفسه، فتطبيق `reverse_padded` تاني بعد الـ backward scan بيرجّع المحاذاة زي ما كانت.

```python
class BiMambaEncoderLayer(nn.Module):
    def forward(self, x, rev_idx):
        h = self.norm(x)                                              # Pre-LN
        f = self.fwd(h)
        b = reverse_padded(self.bwd(reverse_padded(h, rev_idx)), rev_idx)
        return x + self.drop(self.merge(torch.cat([f, b], dim=-1)))  # 2d → d + residual
```

> **ليه نحتاج اتجاهين أصلاً؟** في الترجمة، فهم كلمة عربية محتاج السياق اللي قبلها **واللي بعدها** (مثلاً التصريف والجنس والتأكيد). Mamba الأصلي أحادي الاتجاه، فبيعملوا نسختين: `fwd` و`bwd` ويدمجوا مخرجاتهم بـ `Linear(2d → d)`.

---

## ٦ · الديكوّدر الهجين (الأسطر `273-289`)

Mamba **ما عندهاش Cross-Attention مدمجة**، فالكود بيضيفها بجانب بلوك Mamba سببي (causal):

```python
class HybridDecoderLayer(nn.Module):
    def forward(self, x, mem, mem_pad):
        x = x + self.drop(self.mamba(self.norm1(x)))        # causal: مفيش tgt_mask!
        a, _ = self.cross(self.norm2(x), mem, mem,
                          key_padding_mask=mem_pad, need_weights=False)
        return x + self.drop(a)

    def step(self, x, state, mem, mem_pad):                 # token واحد للـ beam search
        m, state = self.mamba.step(self.norm1(x), state)
        x = x + m
        a, _ = self.cross(self.norm2(x).unsqueeze(1), mem, mem,
                          key_padding_mask=mem_pad, need_weights=False)
        return x + a.squeeze(1), state
```

- **ملاحظة:** الـ Mamba بطبيعته «سببي» (كل token بيشوف بس اللي قبله)، فمفيش حاجة لـ `tgt_mask` عكس T0.
- `need_weights=False` بيوفّر حساب مصفوفة الانتباه الكاملة (مش محتاجينها للتدريب).
- `step()` هي الجسر بين التدريب المتوازي والاستنتاج المتسلسل: نفس الأوزان، حساب O(1) لكل token.

---

## ٧ · كلاس `MambaNMT` والـ Weight Tying (الأسطر `297-333`)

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

**مفيش PositionalEncoding هنا** — لأن الـ recurrence نفسها بتحمل ترتيب الـ tokens (عكس T0 وM3).
**Weight tying**: مخرجات الـ logits بتُحسب بضرب `dec_norm(x)` في `emb.weight.T` بدل طبقة `Linear` مستقلة؛
ده بيقلّل المعاملات (٤٠٠٠ × ٥١٢ ≈ ٢٫٠٥ مليون) وبيفترض إن المعنى «عربي/إنجليزي» في نفس الفضاء (مبرّر بسبب الـ shared BPE).

---

## ٨ · اختبارات السلامة (Sanity Checks) (الأسطر `350-369`)

دي من أذكى أجزاء الكود، وبتثبت إن الحاجات المعقّدة صح:

```python
# 1) Padding test: الجملة لوحدها == الجملة جوه batch فيها جمل أطول؟
e_alone, _ = m.encode(a)
e_batch, _ = m.encode(ab)
d1 = (e_alone[0] - e_batch[0, :5]).abs().max().item()
assert d1 < 1e-4

# 2) Step test: فك token بـ token == تمرير التسلسل كله مرة واحدة؟
full = m.decode(tgt, mem, pad)
for t in range(tgt.size(1)):
    lg, states = m.step(tgt[:, t], states, mem, pad)
assert (full - torch.stack(outs, 1)).abs().max().item() < 1e-3
```

لو اختبار الـ padding فشل، معناه إن الـ PAD بيتسرّب للـ backward pass.
ولو اختبار الـ step فشل، معناه إن الـ cached state في الاستنتاج مش مطابق للتدريب (كارثة صامتة في أي SSM).

---

## ٩ · Beam Search المجمّع مع إعادة ترتيب الحالات (الأسطر `380-409`)

![Beam search](../assets/beam-search.svg)

الهدف: نشغّل `(B × beam)` مسار في نفس الوقت ونستخدم `step()` بدل ما نعيد تشغيل الديكوّدر من الصفر.

```python
mem, mem_pad = model.encode(src)
mem, mem_pad = mem.repeat_interleave(beam, 0), mem_pad.repeat_interleave(beam, 0)  # B → B·beam
states = model.init_states(B * beam, dev)
tok = torch.full((B * beam,), BOS, device=dev)
scores = torch.zeros(B, beam, device=dev); scores[:, 1:] = -1e9  # بس beam 0 حي في البداية
...
for _ in range(max_len):
    logits, states = model.step(tok, states, mem, mem_pad)
    logp = F.log_softmax(logits.float(), -1)
    logp[finished] = -1e9; logp[finished, PAD] = 0.0    # المسار المنتهي بيطلع PAD بس
    cand = (scores.reshape(-1, 1) + logp).view(B, beam * Vv)
    scores, idx = cand.topk(beam, dim=-1)
    flat = (base + idx // Vv).reshape(-1)               # أي beam قديم اتوسّع؟
    tok = (idx % Vv).reshape(-1)
    seqs = torch.cat([seqs[flat], tok.unsqueeze(1)], 1)
    finished, lens = finished[flat], lens[flat]
    states = [(c[flat], s[flat]) for c, s in states]    # ← إعادة ترتيب الـ SSM/conv states!
    lens = lens + (~finished).float()
    finished = finished | tok.eq(EOS)
    if finished.all(): break
best = (scores / lens.clamp(min=1).view(B, beam) ** alpha).argmax(1)
```

**السطر الأهم:** `states = [(c[flat], s[flat]) for c, s in states]`.
لأن كل مسار جديد قد يكون جاي من مسار قديم مختلف، **لازم الذاكرة المخفية تتنقل معه**، وإلا هتختلط المسارات.
دي بالظبط ميزة الـ SSM في التوليد: ما بنعيدش حساب الماضي، بنسحب حالته بس.

`translate_texts()` بيرتّب الجمل حسب الطول (sort by length) قبل الـ batching عشان يقلّل الهدر في الـ padding،
ثم يرجّع النتائج لترتيبها الأصلي (`out[j] = ...`).

---

## ١٠ · التدريب، الـ Optimizer، وجدول LR (الأسطر `438-516`)

### تقسيم المعاملات لـ decay / no-decay

```python
def make_optimizer(model):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or n.endswith("A_log") or n.endswith(".D") else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": CFG["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=CFG["lr"], betas=(0.9, 0.98))
```

 Bias وLayerNorm (`ndim < 2`) ومعاملات الـ SSM الحساسة (`A_log`, `D`) **ما بياخدوش weight decay** — ممارسة قياسية في Mamba.

### Warmup + Cosine Decay

![منحنيات LR](../assets/lr-schedules.svg)

```python
def lr_at(step, total):
    if step < CFG["warmup"]:
        return CFG["lr"] * (step + 1) / CFG["warmup"]       # خطي من 0 إلى 5e-4 خلال 400 خطوة
    p = (step - CFG["warmup"]) / max(1, total - CFG["warmup"])
    return CFG["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))  # cos حتى 5e-5
```

### حلقة التدريب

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

`dev_loss` بيحسب **متوسط الخسارة لكل token غير-PAD** (`tot / n`) مش متوسط لكل batch، فالمقارنة بين الدورات أدق.
بعد التدريب بيعيد بناء الموديل ويحمّل أفضل checkpoint (`best-dev`).

---

## ١١ · التقييم الموسّع والرسومات (الأسطر `519-751`)

### جدول النتائج وتحليل الأخطاء (Cell 21)
- متوسط وانحراف BLEU على seed ١ و٢، متوسط `ms/sentence`، ذروة ذاكرة GPU، ومدة التدريب.
- **BLEU حسب طول الجملة المرجعية**: حزم `(1-4)`, `(5-8)`, `(9-12)`, `(13+)` كلمات — بيبيّن الموديل بيتعب عند الجمل الطويلة ولا لا.
- **٨ أسوأ جمل** (أقل sentence BLEU) + **٤ أحسن جمل** لمراجعة الأخطاء يدوياً.

### Shared Evaluation Core (Cell 25-26)
موجود **نفسه حرفياً** في M1 وM2 وM3 (شوف [٠٢ · نظرة عامة](01-OVERVIEW.md#٦--التقييم-إزاي-نعرف-الموديل-كويس)):

![أدوات التقييم](../assets/eval-metrics.svg)

```python
def bootstrap_bleu_ci(hyps, refs, n_boot=200, seed=0):
    rng = np.random.RandomState(seed); n = len(hyps); scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        scores.append(sacrebleu.corpus_bleu([hyps[i] for i in idx],
                                            [[refs[i] for i in idx]]).score)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
```

### الرسومات (Cell 28)
`make_plots()` بيرسم ٢×٢:
1. منحنيات train/dev لكل seed + خط متقطّع عند أفضل dev epoch (بيكشف الـ overfitting).
2. أعمدة BLEU لكل حزمة طول.
3. Scatter لطول الـ hypothesis مقابل الـ reference + خط `y=x` + `R²`.
4. هيستوجرام توزيع sentence BLEU + متوسطه.

و`plot_metric_bars()` بيرسم BLEU / chrF / TER لكل seed مع خط المتوسط.

---

## ١٢ · الاستنتاج بحفظ الـ Checkpoint (الأسطر `557-573`)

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

نموذج الـ checkpoint: `{"cfg": CFG, "vocab": V, "state": state_dict, "dev_loss":..., "epoch":...}`.
الـ GUI في الريبو ده بيعرف يقرأ نفس الشكل (شوف [٠٧ · الـ GUI](07-GUI.md)).

---

## ⚠️ ملاحظات نقدية وحقائق لازم تنتبه لها

1. **مطلوب CUDA:** عكس T0 وM2 ما بيشتغلش على CPU (`raise RuntimeError`).
2. **التعليق في Cell 9 بيقول «written from scratch»** بس الكود فعلياً بيستدعي `mambapy` الجاهز — الصحيح: «غلاف رقيق على mambapy pure-PyTorch S6».
3. **تعريف `read_pairs` مكرر جوه حلقة الـ seeds (الأسطر `494-501` و`503-510`):** تكرار بلا ضرر (shadowing) بس غير نظيف.
4. **تعليق Cell 22 بيذكر `spm.model` / `spm.vocab` جوه `m1_outputs/`:** غير دقيق؛ الـ tokenizer الفعلي هو `shared_outputs/shared.model`.
5. **`normalize_ar(text)` في السطر `377` هي `text.strip()` بس** (عكس تنظيف T0) — بيشتغل صح لأن `shared_outputs/` أصلاً متنظّفة، لكن لو أدخلت نص خام بره الداتا فمش هيتنظّف.
6. **المقارنة مع T0 مش متطابقة ١٠٠٪ في الداتا:** M1 بيحذف الجمل الطويلة (`drop_long=True`) بينما T0 بيقتطعها. و`d_model` مختلف (٥١٢ مقابل ٢٥٦)، و`dropout` مختلف (٠٫٣ مقابل ٠٫١)، وفيه Warmup. عشان كده الفرق في BLEU مش «أثر المعمارية وحدها» بالضرورة — مفروض تذكر ده في التقرير النهائي.
7. **قوة M1 الحقيقية:** اختبار الـ `step()` + إعادة ترتيب الحالات في الـ beam search هما اللي بيخلّيا الاستنتاج O(1) لكل token، مش مجرد كلام نظري.

---

**[← T0](02-T0-TRANSFORMER.md)** · **[التالي: M2 · BiMamba2](04-M2-BIMAMBA2.md)**
