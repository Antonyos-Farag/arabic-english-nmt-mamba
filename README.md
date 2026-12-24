<div align="center">

# 🇪🇬🇬🇧 Arabic → English Neural Machine Translation across 4 Architectures

**Transformer → Mamba 1 → Mamba 2 → Mamba 3**

[![Shared data pipeline](assets/pipeline.svg)](assets/pipeline.svg)

</div>

> **The goal of this repository is simple: build an Arabic → English Translator.**
> To pick the best architecture, we trained **4 models** on **the exact same data, split, tokenizer,
> and evaluation protocol**: `T0: Transformer`, `M1: BiMamba1`, `M2: BiMamba2`, `M3: BiMamba3`.
> Every single script is documented **cell by cell / line by line**, with diagrams, colors,
> and a clear index so you always know where to go next.

---

## 🧭 Repository Index (start here)

| If you want… | Open | What's inside |
|---|---|---|
| The big picture and shared data pipeline | **[02 · Overview](docs/01-OVERVIEW.md)** | Dataset, cleaning, 80/10/10 split, shared BPE, fair evaluation |
| A guided reading route (never get lost) | **[01 · Reading Guide](docs/00-GUIDE.md)** | "Where do I start?" decision tree + 3 reading paths |
| A line-by-line breakdown of **T0 (Transformer)** | **[T0](docs/02-T0-TRANSFORMER.md)** | 432 lines, from `import` to `translate()` |
| A line-by-line breakdown of **M1 (BiMamba1 / S6)** | **[M1](docs/03-M1-BIMAMBA1.md)** | 751 lines, Selective SSM, padding-safe reversal, `step()` |
| A line-by-line breakdown of **M2 (BiMamba2 / SSD)** | **[M2](docs/04-M2-BIMAMBA2.md)** | 814 lines, chunked SSD, exact differences from M1 |
| A line-by-line breakdown of **M3 (BiMamba3)** | **[M3](docs/05-M3-BIMAMBA3.md)** | 1,267 lines, external `mamba3.py`, FFN, critical notes |
| A side-by-side comparison of all four | **[Full Comparison](docs/06-COMPARISON.md)** | Architecture + hyperparameters + evaluation + fairness checklist |
| **Run the GUI and translate as you type** | **[GUI Guide](docs/07-GUI.md)** | Model picker, live typing, compare-all-4 |
| Actually run the scripts and load checkpoints | **[Running Guide](docs/08-RUNNING.md)** | Commands, env vars, execution order, troubleshooting |

---

## 🎨 The Four Models at a Glance

| | Model | Encoder | Decoder | Script | Report |
|---|---|---|---|---|---|
| 🔵 | **T0** · Transformer | Self-Attention (O(L²)) | Self-Attn + Cross-Attn + FFN | [`codes/Machine_translation_gpu_full_run.py`](codes/Machine_translation_gpu_full_run.py) | [Details](docs/02-T0-TRANSFORMER.md) |
| 🟢 | **M1** · BiMamba1 (S6) | Fwd S6 + Bwd S6 | Causal S6 + Cross-Attn | [`codes/M1_BiMamba1_NMT_with_eval_GPU_run.py`](codes/M1_BiMamba1_NMT_with_eval_GPU_run.py) | [Details](docs/03-M1-BIMAMBA1.md) |
| 🟠 | **M2** · BiMamba2 (SSD) | Fwd SSD + Bwd SSD | Causal SSD + Cross-Attn | [`codes/M2_BiMamba2_NMT_with_eval.py`](codes/M2_BiMamba2_NMT_with_eval.py) | [Details](docs/04-M2-BIMAMBA2.md) |
| 🟣 | **M3** · BiMamba3 | Fwd + Bwd Mamba3 + PE + FFN | Mamba3 + PE + Cross-Attn + FFN | [`codes/M3_BiMamba3_NMT_with_eval.py`](codes/M3_BiMamba3_NMT_with_eval.py) | [Details](docs/05-M3-BIMAMBA3.md) |

![Architecture comparison](assets/architecture-comparison.svg)

---

## 🖥️ Interactive GUI

Pick a model, type Arabic, and get an English translation **live as you type**, plus a "Compare all 4" view.

```bash
python3 gui/server.py
# open: http://localhost:8000
```

- **Preview (Demo) mode:** works immediately with no GPU and no extra packages — clearly labelled in the UI
  as a UI preview backed by a small phrasebook, **not** a trained model.
- **Real inference mode:** place `shared_outputs/shared.model` and checkpoints in `checkpoints/` and install
  `requirements.txt`; the GUI then loads the selected model and translates for real.
  See [docs/07-GUI.md](docs/07-GUI.md) for exact checkpoint filenames.

> **Scientific honesty note:** this repo documents the four codes and provides a runnable GUI.
> It does **not** ship trained weights or fabricated BLEU numbers. Demo output is explicitly labelled;
> real metrics appear only when you run the scripts on your own data.

---

## 🗂️ Repository Layout

```text
.
├── README.md                    ← you are here: landing page + index
├── docs/
│   ├── 00-GUIDE.md              ← reading guide (start here if unsure)
│   ├── 01-OVERVIEW.md           ← big picture + shared data pipeline
│   ├── 02-T0-TRANSFORMER.md     ← detailed T0 walkthrough
│   ├── 03-M1-BIMAMBA1.md        ← detailed M1 walkthrough
│   ├── 04-M2-BIMAMBA2.md        ← detailed M2 walkthrough
│   ├── 05-M3-BIMAMBA3.md        ← detailed M3 walkthrough
│   ├── 06-COMPARISON.md         ← full comparison + fairness checklist
│   ├── 07-GUI.md                ← GUI guide
│   └── 08-RUNNING.md            ← running / data / checkpoints / troubleshooting
├── assets/
│   ├── generate_assets.py       ← zero-dependency SVG diagram generator
│   └── *.svg                    ← 12 color-coded diagrams
├── codes/                       ← the four original scripts, verbatim
└── gui/
    ├── index.html / styles.css / app.js   ← zero-dependency frontend
    ├── server.py                ← local server using Python stdlib only
    └── inference.py             ← optional real-inference bridge
```

---

## 📌 Golden Rule Before Reading

All four scripts read from **`shared_outputs/`**, created once by the `T0` script:
`train.tsv` · `validation.tsv` · `test.tsv` · `*_ids.jsonl` · `shared.model`.
So **always run T0 first**, then run M1 / M2 / M3 independently.
See [Running Guide](docs/08-RUNNING.md) for details.
