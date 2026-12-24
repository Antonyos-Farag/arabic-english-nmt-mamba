# 09 · Practical Running Guide (From Zero to Real Translation)

[← GUI](07-GUI.md) · [Reading Guide](00-GUIDE.md) · [Home](../README.md)

## 1 · Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Installs: `torch`, `numpy`, `sentencepiece`, `sacrebleu`, `mambapy` (for M1),
`einops` + `tqdm` + `matplotlib` (for M3 and plots).

> **GPU:** M1, M2, and M3 require CUDA (`raise RuntimeError` without it).
> T0 runs on CPU or GPU. Make sure your `torch` build supports CUDA if you have an NVIDIA card.

---

## 2 · Execution Order (Important)

```text
1) T0  ← creates shared_outputs/ (data splits + shared tokenizer)
   │
   ├── 2) M1   (reads shared_outputs only)
   ├── 3) M2   (reads shared_outputs only)
   └── 4) M3   (reads shared_outputs + downloads mamba3.py)
```

### Step 1: T0 (mandatory first)

```bash
python3 codes/Machine_translation_gpu_full_run.py
```

Outputs:
- `shared_outputs/shared.model` (shared tokenizer)
- `shared_outputs/{train,validation,test}.tsv` and `*_ids.jsonl`
- `t0_outputs/t0_seed1.pt`, `t0_seed2.pt`, `t0_results.json`

> **For a quick check:** `SMOKE=1 python3 codes/Machine_translation_gpu_full_run.py`
> but **do not use Smoke-generated `shared_outputs/` for final comparisons** because
> `vocab_size` becomes 800 instead of 4,000.

### Step 2: M1

```bash
python3 codes/M1_BiMamba1_NMT_with_eval_GPU_run.py
```
Outputs in `m1_outputs/`: `m1_seed1.pt`, `m1_seed2.pt`, `m1_eval_results.json`,
`m1_plots.png`, `m1_metric_bars.png`.

### Step 3: M2

```bash
python3 codes/M2_BiMamba2_NMT_with_eval.py
```
Outputs in `m2_outputs/`: same pattern as M1.

### Step 4: M3

```bash
python3 codes/M3_BiMamba3_NMT_with_eval.py
```
- Downloads `mamba3_cpu/mamba3.py` from `BarryWangQwQ/Mamba-3` (branch `main`) automatically.
- Outputs in `m3_cpu_outputs/`: `best_mamba3_nmt.pt`, `m3_eval_results.json`, `m3_plots.png`.
- ⚠️ Keep a snapshot of `mamba3_cpu/mamba3.py` so results stay reproducible if the upstream file changes.

---

## 3 · Useful Environment Variables (M1 / M2 / M3)

| Variable | Meaning | Example |
|---|---|---|
| `SMOKE=1` | tiny fast run to check the pipeline | `SMOKE=1 python3 codes/M2_...py` |
| `CFG_OVERRIDE` | override any `CFG` key as JSON without editing the file | `CFG_OVERRIDE='{"dropout":0.2}' python3 codes/M1_...py` |
| `SUBSET` | limit the number of sentences (first N after splitting) | `SUBSET=5000 python3 codes/M1_...py` |
| `N_TEST_EVAL` | evaluate on the first N test sentences only | `N_TEST_EVAL=200 python3 codes/M2_...py` |

> Reminder: in M1/M2, `SUBSET` and `N_TEST_EVAL` are read a second time after `CFG` is defined
> (see the Critical Notes in their reports), so always pass them as environment variables.

---

## 4 · Running the GUI with Real Weights

After training (or obtaining checkpoints):

```bash
mkdir -p checkpoints
cp t0_outputs/t0_seed1.pt             checkpoints/
cp m1_outputs/m1_seed1.pt             checkpoints/
cp m2_outputs/m2_seed1.pt             checkpoints/
cp m3_cpu_outputs/best_mamba3_nmt.pt  checkpoints/
# for M3 also ensure mamba3_cpu/mamba3.py exists
python3 gui/server.py
```

Override directories with:
```bash
GUI_CHECKPOINT_DIR=/path/to/weights GUI_SHARED_DIR=/path/to/shared_outputs python3 gui/server.py
```

Open `http://localhost:8000` — models with valid weights show a 🟢 "weights loaded" badge,
while others remain clearly labelled 🟠 "Demo (no checkpoint)".

---

## 5 · Troubleshooting

| Symptom / Message | Cause | Fix |
|---|---|---|
| `FileNotFoundError: Run Machine_translation.ipynb first` | `shared_outputs/` missing | Run T0 first in normal mode |
| `This notebook kernel cannot access CUDA` | no GPU / CUDA toolkit | Run on a CUDA-capable machine with a CUDA `torch` build, or use T0 on CPU |
| vocab is 800 instead of 4,000 | T0 ran with `SMOKE=1` | Delete `shared_outputs/` and rerun T0 without Smoke |
| `ModuleNotFoundError: mambapy` | M1 dependency missing | `pip install mambapy` |
| `ModuleNotFoundError: einops` / `tqdm` | M3 dependencies missing | `pip install einops tqdm` |
| GUI stays in "Demo" despite having checkpoints | wrong filename or path | Check the filename table in [docs/07-GUI.md](07-GUI.md#🟢-real-inference-live-mode) and `GUI_CHECKPOINT_DIR` |
| `mamba3.py` fails in M3 | GitHub download or missing dependency | Place a local copy in `mamba3_cpu/` and install `einops` |
| Sanity check fails (`assert d1 < 1e-4` / `d2 < 1e-3`) | changed reversal or `step()` logic | Inspect `make_rev_idx` / `reverse_padded` / `step()` before any training |

---

## 6 · Regenerating the Diagrams

All SVGs in `assets/` are produced by one zero-dependency script:

```bash
python3 assets/generate_assets.py
```

---

**[← GUI](07-GUI.md)** · **[Home](../README.md)**
