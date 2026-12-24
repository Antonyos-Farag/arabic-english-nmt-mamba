# ٠٥ · M2 — BiMamba2 (SSD) بالتفصيل الممل

[← M1](03-M1-BIMAMBA1.md) · [التالي: M3](05-M3-BIMAMBA3.md) · [المقارنة](06-COMPARISON.md)

## 🪪 بطاقة الملف

| | |
|---|---|
| **الملف** | [`codes/M2_BiMamba2_NMT_with_eval.py`](../codes/M2_BiMamba2_NMT_with_eval.py) |
| **الأصل** | محوّل من `M2_BiMamba2_NMT_with_eval.ipynb` (٢٩ خلية) |
| **عدد الأسطر** | ٨١٤ سطر |
| **العنوان** | ROB 301 – Arabic → English NMT: Model M2 |
| **المعمارية** | **Mamba2 نسخة M1**: كل حاجة متطابقة إلا بلوك Mamba1 ← بلوك **Mamba2 (SSD)** |
| **البلوك** | مكتوب **من الصفر بـ PyTorch خالص** (Chunked State-Space Duality) |
| **المخرجات** | `m2_outputs/m2_seed*.pt` · `m2_eval_results.json` · `m2_plots.png` · `m2_metric_bars.png` |

![معمارية M2](../assets/m2-bimamba2.svg)

> **الجملة الذهبية من تعليق الكود نفسه (الأسطر `8-11`):**
> «It is the Mamba2 version of M1: everything except the Mamba block is identical to M1
> (same data, split, tokenizer, optimizer, beam search), so the BLEU difference is
> attributable to Mamba1 → Mamba2.»
> يعني M2 مصمّم خصيصاً عشان يكون **تجربة مضبوطة (controlled experiment)** على تغيير البلوك بس.

---

## 🗺️ خريطة الكود (خلية بخلية)

| الخلية | الأسطر | الوظيفة |
|---|---|---|
| Cell 1 | `4-21` | العنوان + قائمة «إيه اللي اتغيّر من M1 لـ M2» (مهمة جداً للتقرير) |
| Cell 3 | `28-93` | إعداد CUDA + `CFG` + `SMOKE` / `CFG_OVERRIDE` / `SUBSET` |
| Cell 5 | `95-175` | تحميل `shared_outputs/` (نفس كود M1 حرفياً) |
| Cell 7 | `177-207` | `encode_pair` / `PairDS` / `pad_to` / `collate` (نفس M1) |
| Cell 9 | `209-320` | **قلب M2**: `segsum`, `ssd_chunked`, `RMSNormGated`, `Mamba2Block` (`forward` + `step`) |
| Cell 11 | `322-367` | `make_rev_idx`, `reverse_padded`, `BiMambaEncoderLayer`, `HybridDecoderLayer` |
| Cell 13 | `369-420` | `Mamba2NMT` + `count_params` |
| Cell 15 | `422-448` | Sanity checks: padding + **_step vs chunked SSD_** |
| Cell 17 | `450-510` | Beam search المجمّع + `translate_texts` + `evaluate_bleu` |
| Cell 19 | `512-579` | `make_optimizer` (بـ `dt_bias`) + `lr_at` + `dev_loss` + `train_model` |
| Cell 21 | `581-613` | جدول النتائج + BLEU حسب الطول + تحليل الأخطاء |
| Cell 23 | `615-636` | `load_m2()` + `translate()` |
| Cell 25-29 | `638-814` | Shared Evaluation Core + teacher-forced metrics + رسومات matplotlib |

---

## ١ · `CFG`: إيه اللي اتغيّر عن M1؟ (الأسطر `58-80`)

```python
CFG = dict(
    # ---- مشترك مع كل الموديلات ----
    split_seed=42, split=(0.8, 0.1, 0.1), vocab_size=4000, max_len=64,
    batch_size=64, epochs=25, lr=5e-4, warmup=400,
    weight_decay=0.01, label_smoothing=0.1, dropout=0.3,
    beam=4, len_alpha=0.6, seeds=[1, 2],
    # ---- Mamba2-specific ----
    d_model=512, n_enc=3, n_dec=3,
    d_state=64, d_conv=4, expand=2, n_heads=8,
    headdim=64,   # ← جديد: n_ssm_heads = expand*d_model/headdim = 1024/64 = 16
    chunk=16,     # ← جديد: طول القطعة في خوارزمية SSD
)
```

| المعامل | M1 | M2 | الأثر |
|---|---|---|---|
| `d_model` / `n_enc` / `n_dec` | 512 / 3 / 3 | 512 / 3 / 3 | متطابق |
| `d_state` (حجم الذاكرة) | **16** | **64** | SSD بيسمح بذاكرة أكبر بكفاءة |
| `headdim` | — | **64** | تقسيم `d_inner=1024` لـ **١٦ SSM head** |
| `chunk` | — | **16** | طول الـ chunk في التدريب |
| `n_heads` | 8 (cross-attn) | 8 (cross-attn) | متطابق |

> **فرق مهم:** `n_heads = 8` في الـ CFG بتاع M2 هو رؤوس **Cross-Attention**،
> أما رؤوس الـ SSM فعددها `d_inner / headdim = 16` (اتحسبت جوه `Mamba2Block`).
> خلطهم هو غلطة شائعة في قراءة الكود.

---

## ٢ · الفكرة الرياضية: من S6 إلى State-Space Duality

![S6 مقابل SSD](../assets/ssm-vs-ssd.svg)

في Mamba1 كانت الحالة مصفوفة كاملة `[d_inner × d_state]` و$A$ مصفوفة قطرية بحجمها.
**Mamba2 بيبسّطها** عشان يحوّل الحساب من scan متسلسل إلى **ضرب مصفوفات (Tensor Cores)**:

$$h_t = \exp(\Delta_t A_h)\, h_{t-1} + (\Delta_t x_t)\otimes B_t,\qquad
y_t = h_t \cdot C_t + D_h x_t$$

الاختلافات الستة اللي عدّدها تعليق الكود (الأسطر `15-18`):

| # | Mamba1 (S6) | Mamba2 (SSD) |
|---|---|---|
| ١ | $A$ مصفوفة `[d_inner × d_state]` | $A_h$ **scalar واحد لكل head** (سالب دايماً: `-exp(A_log)`) |
| ٢ | كل القنوات تتشارك نفس التحكم | القنوات متقسّمة **Heads** (`headdim = 64`)، كل head بيشارك نفس $\Delta_t$ و$A_h$ |
| ٣ | — | $B_t, C_t$ **مشتركة بين كل الـ heads** (`ngroups = 1`) |
| ٤ | `x_proj` ثم `dt_proj` على مراحل | **إسقاط إدخال واحد متوازي** `[z \| x \| B \| C \| Δ]` |
| ٥ | SiLU gate | **Gated RMSNorm** قبل `out_proj` |
| ٦ | Parallel associative scan | **Chunked SSD** (٤ `einsum` + تمرير الحالة بين القطع)، و`d_state` يكبر لـ ٦٤ |

---

## ٣ · `segsum` و `ssd_chunked` (الأسطر `227-256`) — قلب الخوارزمية

### `segsum`: مصفوفة الفترات الآمنة عددياً

```python
def segsum(x):
    """out[..., i, j] = sum_{k=j+1..i} x[..., k] for i >= j, -inf otherwise."""
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)                     # (..., T, T)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~keep, 0)
    xs = torch.cumsum(x, dim=-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~keep, float("-inf"))
```

الهدف: نحسب $\sum_{k=j+1}^{i} A_k$ لكل زوج مواضع $(i, j)$ بـ cumulative sum (بدل حلقة مزدوجة)،
ونحط `-inf` فوق القطر عشان **مفيش تسريب من المستقبل (causality)**.
بعد `exp()`، الـ `-inf` بيتحوّل لـ `0`، فالمصفوفة بتشتغل زي «قناع انتباه سببي مع تضخيم/تلاشي»

### `ssd_chunked`: ٤ خطوات

```python
def ssd_chunked(X, A, B, C, chunk):
    # X: (b, l, h, p) = x*dt ; A: (b, l, h) = A_h*dt (<= 0) ; B, C: (b, l, h, n)
    b, l, h, p = X.shape; n = B.size(-1); c = l // chunk
    X = X.reshape(b, c, chunk, h, p); B = B.reshape(b, c, chunk, h, n)
    C = C.reshape(b, c, chunk, h, n)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)      # (b, h, c, l)
    A_cum = torch.cumsum(A, dim=-1)

    # 1) جوه كل chunk: صيغة «شبه الانتباه» (ال doubly-masked Lmat)
    Lmat = torch.exp(segsum(A))                            # (b, h, c, l, l)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lmat, X)

    # 2) الحالة اللي بيطلعها كل chunk
    decay_states = torch.exp(A_cum[..., -1:] - A_cum)      # (b, h, c, l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # 3) تمرير الحالة من chunk للي بعده (recurrence صغيرة على c قطع بس)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]

    # 4) مساهمة الحالة المتراكمة من القطع السابقة في كل موضع
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(A_cum))
    return (Y_diag + Y_off).reshape(b, l, h, p)
```

**ترجمة الخطوات لكلام بسيط:**
- `Y_diag`: تأثير الـ tokens اللي **جوه نفس الـ chunk** (ضرب مصفوفات واحد، زي الانتباه).
- `states`: «ملخّص الذاكرة» اللي خلّفته كل chunk.
- الخطوة ٣: نمرّر الملخّص ده بين الـ chunks (بدل ما نمرّره بين كل token والتاني).
- `Y_off`: تأثير كل الـ chunks السابقة على كل موضع.
- الناتج = `Y_diag + Y_off` → **نفس نتيجة الـ recurrence بالظبط** بس باستخدام GEMMs أسرع على GPU.

> **شرط مهم:** `l` لازم تكون مضاعف لـ `chunk`، فـ `forward` بيحشو **في الآخر بس** (`pad = (-L) % self.chunk`) عشان ما يكسرش الـ causality، وبعدين بيقصّ الناتج `[:, :L]`.

---

## ٤ · `RMSNormGated` و `Mamba2Block` (الأسطر `258-320`)

```python
class RMSNormGated(nn.Module):
    def forward(self, y, z):
        y = y * F.silu(z)                                      # بوابة أولاً
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
```

### `forward` (التدريب)

```python
z, xBC, dt = self._split(self.in_proj(x))                      # [z | xBC | dt]
xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :L].transpose(1, 2))
xs, Bm, Cm = xBC.split([self.d_inner, self.d_state, self.d_state], dim=-1)
dt = F.softplus(dt + self.dt_bias)                            # (B,L,H) دايماً موجب
A  = -torch.exp(self.A_log.float())                           # (H,) دايماً سالب
xh = xs.reshape(Bsz, L, self.nheads, self.headdim)
X, Adt = xh * dt.unsqueeze(-1), A * dt
Bh = Bm.unsqueeze(2).expand(Bsz, L, self.nheads, self.d_state)  # B, C مشتركة
Ch = Cm.unsqueeze(2).expand(Bsz, L, self.nheads, self.d_state)
pad = (-L) % self.chunk
...
y = ssd_chunked(X, Adt, Bh, Ch, self.chunk)[:, :L]
y = (y + xh * self.D.view(1, 1, -1, 1)).reshape(Bsz, L, self.d_inner)
return self.out_proj(self.norm(y, z))
```

تهيئة ذكية لـ `dt_bias`:
```python
dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # softplus^-1(dt)
```
يعني بيهيّئ `dt` الأولي عشان يقع بين `1e-3` و`0.1` بعد تطبيق `softplus`،
بدل ما يبدأ بقيم عشوائية لا معنى لها.

### `init_state` و `step` (الاستنتاج)

```python
def init_state(self, B, device):
    return (torch.zeros(B, self.conv_dim, self.d_conv, device=device),
            torch.zeros(B, self.nheads, self.headdim, self.d_state, device=device))

def step(self, x, state):                       # x: (B, d_model) — token واحد
    conv_state, h = state
    z, xBC, dt = self._split(self.in_proj(x))
    conv_state = torch.cat([conv_state[:, :, 1:], xBC.unsqueeze(-1)], dim=-1)  # نافذة منزلقة
    xBC = F.silu((conv_state * self.conv1d.weight.squeeze(1)).sum(-1) + self.conv1d.bias)
    ...
    h = h * torch.exp(dt * A).unsqueeze(-1).unsqueeze(-1) \
        + (dt.unsqueeze(-1) * xh).unsqueeze(-1) * Bm.unsqueeze(1).unsqueeze(1)
    y = (h * Cm.unsqueeze(1).unsqueeze(1)).sum(-1) + xh * self.D.view(1, -1, 1)
    return self.out_proj(self.norm(y, z)), (conv_state, h)
```

- حالة الاستنتاج عندها جزآن: **نافذة الـ conv** (`d_conv=4`) + **مصفوفة الحالة** `[nheads, headdim, d_state]` = `[16, 64, 64]`.
- `step()` بيستخدم **الـ recurrence المباشرة** (مش `ssd_chunked`) لأن عندنا token واحد بس — ودي O(1) لكل token.

---

## ٥ · الإنجكودر / الديكوّدر / `Mamba2NMT` (الأسطر `322-411`)

**مطابقة لـ M1 تقريباً** مع استبدال `MambaBlock` بـ `Mamba2Block`:

- `make_rev_idx` / `reverse_padded`: نفس الحماية الآمنة من الـ PAD (شوف [رسم العكس](../assets/padding-reversal.svg)).
- `BiMambaEncoderLayer`: `LayerNorm` → `fwd` + `bwd` (عكس آمن) → `concat` → `Linear(2d→d)` → residual + dropout.
- `HybridDecoderLayer`: `Causal Mamba2` + `Cross-Attention (8 heads)`، و`step()` بنفس فكرة M1.
- `Mamba2NMT`: embedding مشترك + **Weight Tying** (`dec_norm(x) @ emb.weight.t()`)، **من غير PositionalEncoding**.

---

## ٦ · Sanity Checks (الأسطر `429-448`) — ليه ده مهم في M2 بالذات

```python
c = dict(CFG); c.update(d_model=64, ..., d_state=16, headdim=32, chunk=4)
...
d1 = (e_alone[0] - e_batch[0, :5]).abs().max().item()        # < 1e-4
d2 = (full - torch.stack(outs, 1)).abs().max().item()        # < 1e-3
assert d1 < 1e-4 and d2 < 1e-3
```

اختار `chunk=4` عشان يضمن إن الاختبار يمرّ على **أكتر من chunk** و**مسار الحشو لمضاعف الـ chunk**،
وبيقارن `m.decode()` (اللي بيستخدم `ssd_chunked`) بـ `m.step()` (اللي بيستخدم الـ recurrence).
يعني ده **إثبات عملي إن الـ SSD المكتوب من الصفر صح** — أهم اختبار في الكود كله.

---

## ٧ · Beam Search والتدريب (الأسطر `450-579`)

- `beam_search`: **نفس كود M1 حرفياً** (مجمّع، `repeat_interleave(beam)`، إعادة ترتيب `(conv_state, h)` بـ `flat`) — شوف [شرحها المفصّل في M1](03-M1-BIMAMBA1.md#٩--beam-search-المجمّع-مع-إعادة-ترتيب-الحالات).
- `make_optimizer`: زي M1 **+ استثناء `dt_bias`** من الـ weight decay:
```python
(no_decay if p.ndim < 2 or n.endswith("A_log") or n.endswith(".D")
           or n.endswith("dt_bias") else decay)
```
- `lr_at` و`dev_loss` و`train_model`: مطابقة لـ M1 (Warmup 400 + Cosine، حفظ أفضل dev loss).
- الفرق الصغير: M2 بيضيف فحص `if len(train_ds) == 0: raise ...` قبل التدريب.

---

## ٨ · التقييم والرسومات (الأسطر `581-814`)

مطابقة لـ M1 بالكامل: Shared Evaluation Core (BLEU + 95% CI + chrF + TER + Length R² + Perplexity + Token accuracy + Exact match)،
رسومات ٢×٢، وأعمدة المقاييس per seed، ومخرجات `m2_eval_results.json` / `m2_plots.png` / `m2_metric_bars.png`.
شوف [أدوات التقييم](../assets/eval-metrics.svg) و[قسم التقييم في النظرة العامة](01-OVERVIEW.md#٦--التقييم-إزاي-نعرف-الموديل-كويس).

---

## ⚠️ ملاحظات نقدية وحقائق لازم تنتبه لها

1. **أقرب تجربة مضبوطة بين الأربعة:** M2 مقابل M1 بيغيّر البلوك بس (نفس الداتا، الـ CFG المشترك، الـ optimizer، الـ beam). الفرق الوحيد الإضافي هو `d_state: 16 → 64` ومعاملات SSD الجديدة، وده جزء من تصميم Mamba2 نفسه.
2. **التعليق في Cell 23 بيقول `spm.model`/`spm.vocab` في `m2_outputs/`:** غير دقيق (زي M1)؛ الـ tokenizer في `shared_outputs/shared.model`.
3. **نفس فخّ `SUBSET` / `N_TEST_EVAL` الموجود في M1** (الأسطر `87-88` ثم `160-161`).
4. **`chunk=16` و`max_len=64`:** يعني كل جملة تمرّ على ٤ chunks بالظبط في التدريب (أو أقل بسبب الحشو) — قيمة مناسبة، وتقدر تجرّب `CFG_OVERRIDE='{"chunk": 32}'` وتتحقق إن الـ step test لسه بيعدي.
5. **التعقيد النظري:** الـ SSD بيحوّل جزء كبير من الحساب لـ matmuls، فبيستفيد من Tensor Cores أكتر من scan Mamba1، خصوصاً مع `d_state` أكبر. بس عند `L = 64` الفرق العملي مش هائل، والـ cross-attention في الديكوّدر لسه $O(L^2)$.
6. **الاعتماد على CUDA:** زي M1، بي رفع استثناء لو مفيش GPU.

---

**[← M1](03-M1-BIMAMBA1.md)** · **[التالي: M3 · BiMamba3](05-M3-BIMAMBA3.md)**
