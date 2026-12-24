# 01 · Reading Guide: Where Should I Start?

[← Home](../README.md) · [Next: Overview](01-OVERVIEW.md)

> The purpose of this guide is to make sure you **never feel lost in a repo with many files**.
> Everything has one obvious home, and each of the four scripts has its own self-contained,
> line-referenced report.

---

## 🌳 Quick Decision Tree

```text
What do you want to do?
│
├─ Understand the idea in 3 minutes ..............→ [01-OVERVIEW.md](01-OVERVIEW.md)
│
├─ Open the GUI and translate as you type ........→ [07-GUI.md](07-GUI.md)
│
├─ Understand one specific script line by line ...→ pick its card:
│     ├─ T0 Transformer .........................→ [02-T0-TRANSFORMER.md](02-T0-TRANSFORMER.md)
│     ├─ M1 BiMamba1 ............................→ [03-M1-BIMAMBA1.md](03-M1-BIMAMBA1.md)
│     ├─ M2 BiMamba2 ............................→ [04-M2-BIMAMBA2.md](04-M2-BIMAMBA2.md)
│     └─ M3 BiMamba3 ............................→ [05-M3-BIMAMBA3.md](05-M3-BIMAMBA3.md)
│
├─ Compare the four architectures ................→ [06-COMPARISON.md](06-COMPARISON.md)
│
└─ Run the scripts on a GPU ......................→ [08-RUNNING.md](08-RUNNING.md)
```

---

## 🧭 Three Suggested Reading Paths

### ⚡ Quick path (10 minutes)
1. [02 · Overview](01-OVERVIEW.md) — "The idea in two lines" + the data pipeline diagram.
2. [06 · Comparison](06-COMPARISON.md) — "What changes between models?" tables.
3. [07 · GUI](07-GUI.md) — try the interface yourself.

### 📖 Student / researcher path (full reading)
1. [02 · Overview](01-OVERVIEW.md)
2. `T0` → `M1` → `M2` → `M3` in order (each builds on the previous one).
3. [06 · Comparison](06-COMPARISON.md) + [08 · Running](08-RUNNING.md).

### 🔍 Critical review / auditing path
Open each report and jump to **"Critical Notes & Gotchas"** at the end:
there are real differences across the scripts (e.g. M3 prints `SEEDS = [1, 2]` but only trains
one seed; T0 has no attention cache during beam search; M3 adds PositionalEncoding while M1/M2
do not). Every point is backed by line numbers and matters for an honest final report.

---

## 📐 Structure of Every Model Report

All four reports follow the same template so you can open any of them and navigate instantly:

| Section | What's inside | Why it helps |
|---|---|---|
| **File card** | Filename, line count, inputs, outputs, output directory | Know what the script consumes and produces at a glance |
| **Cell / line map** | Table: line range → responsibility | Jump straight to any part without reading everything |
| **Detailed walkthrough** | Every function / class with code, formulas, tensor shapes | True line-by-line understanding |
| **Diagram** | Dedicated color-coded SVG | Visual anchor for the idea |
| **Connection to the others** | What changed from the previous model | Makes comparisons obvious, not guesswork |
| **Critical notes** | Real strengths, differences, and caveats | Scientific honesty + report readiness |

---

## 📚 Glossary of Terms You'll See Everywhere

| Term | Plain meaning |
|---|---|
| **NMT** | Neural Machine Translation |
| **BPE / SentencePiece** | Splitting words into subword pieces so the vocabulary stays manageable |
| **Shared vocabulary** | One 4,000-piece vocabulary for both Arabic and English |
| **Teacher forcing** | During training, feed the ground-truth previous token to the decoder instead of its own guess |
| **Causal mask** | Prevent the decoder from attending to future tokens |
| **Cross-attention** | Layer letting the decoder read the encoder's output |
| **SSM / S6** | Selective State Space Model — a recurrent memory updated token by token instead of full attention |
| **SSD** | State-Space Duality — reformulating the SSM as matrix multiplications over chunks |
| **Beam search** | Keep 4 candidate hypotheses at each step instead of greedily picking one token |
| **sacreBLEU / chrF / TER** | Translation quality metrics against a reference |
| **Perplexity** | "How surprised" the model is by the correct tokens; lower is better |
| **Checkpoint** | A `.pt` file containing trained weights |

---

![Shared data pipeline](../assets/pipeline.svg)

**[← Home](../README.md)** · **[Next: 02 · Overview](01-OVERVIEW.md)**
