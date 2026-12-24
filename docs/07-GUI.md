# 08 · Interactive GUI: Type a Word, Get a Translation

[← Comparison](06-COMPARISON.md) · [Next: Running Guide](08-RUNNING.md) · [Home](../README.md)

## Quick Start

```bash
python3 gui/server.py
# then open: http://localhost:8000
```

The server uses **Python standard library only** (no Flask / FastAPI / Node) and binds to
`0.0.0.0` so it works with the live preview environment.
Change the port with `PORT=8080 python3 gui/server.py`.

> **Even without the server:** you can open `gui/index.html` directly in a browser;
> the full UI works in the clearly labelled offline **Preview (Demo)** mode.

---

## What the GUI Does (Step by Step)

| # | Component | Description |
|---|---|---|
| 1 | **Model cards** | Four color-coded cards (`T0` indigo, `M1` teal, `M2` amber, `M3` violet). Each shows its architecture and checkpoint status. |
| 2 | **Arabic input box** | RTL, with clickable example chips, character counter, clear button, and a **Live translation** switch (on by default). |
| 3 | **Debounce slider** | 150–1200 ms (default 400 ms): waits briefly after the last keystroke instead of sending a request per character, and discards stale responses. |
| 4 | **English output box** | LTR, shows the translation + status badge (`Real inference` or `Demo preview`) + latency in ms + token count + device + copy button. |
| 5 | **⚖️ Compare all 4** | Translates the same sentence with all four models simultaneously into four side-by-side cards. |
| 6 | **"About this model" card** | Architecture summary for the selected model + direct links to its line-by-line report and original script. |

**Shortcut:** `Enter` translates immediately, `Shift + Enter` inserts a newline.

---

## Preview (Demo) Mode vs Real Inference Mode

This distinction is essential for scientific honesty:

### 🟠 Preview (Demo) Mode
Activates automatically when no checkpoint is loaded.
Translations come from a **small built-in phrasebook** in `gui/app.js` meant only for testing the
UI, and the interface says so explicitly: **not the output of a trained model**.
Words missing from the phrasebook appear inside `[ ... ]` so they cannot be mistaken for real output.

### 🟢 Real Inference (Live) Mode
When the following are available, the GUI loads **the exact model definitions from `codes/*.py`**
and translates for real:

1. Install `requirements.txt` (plus `mambapy` for M1, `einops` for M3).
2. Run `codes/Machine_translation_gpu_full_run.py` first to create `shared_outputs/shared.model`.
3. Place the weights in `checkpoints/` (or set `GUI_CHECKPOINT_DIR`):

| Model | Expected checkpoint filename |
|---|---|
| T0 | `checkpoints/t0_seed1.pt` (raw `state_dict`) + optional `t0_config.json` |
| M1 | `checkpoints/m1_seed1.pt` (contains `cfg`, `vocab`, `state`) |
| M2 | `checkpoints/m2_seed1.pt` (same format) |
| M3 | `checkpoints/best_mamba3_nmt.pt` + a local `mamba3.py` in `mamba3_cpu/` or `codes/` |

4. Start `python3 gui/server.py` — models with valid weights show a 🟢 "weights loaded" badge.

---

## How `gui/inference.py` Runs All Four Scripts Without Retraining

The four training scripts are **notebook exports**: importing any of them would start training
from line 1. Instead, `inference.py` uses a safe approach:

```python
tree = ast.parse(source_path.read_text(...))
# keep ONLY allow-listed import / FunctionDef / ClassDef nodes
exec(compile(ast.Module(body=keep, ...)), ns)
# then inject runtime globals: PAD, BOS, EOS, V, DEVICE, CFG, Mamba3
```

This means:
- **No training, download, or `pip install` lines from the scripts are executed.**
- **The architecture used at inference is identical to `codes/*.py`** (no duplicated copy that
  could drift out of sync).
- **M3 never downloads `mamba3.py` at runtime** for security and reproducibility; a local copy is required.
- Each model is loaded **lazily on first use** and cached afterwards.

---

## API Endpoints (for integration)

| Endpoint | Method | Description |
|---|---|---|
| `/api/status` | `GET` | Server status + each model's mode (`live` / `demo`) + reason if unavailable |
| `/api/translate` | `POST` | JSON: `{"model":"M1","text":"Hello","beam":4,"max_len":64}` |
| `/api/health` | `GET` | `{"ok": true}` |

Example:
```bash
curl -X POST http://localhost:8000/api/translate \
     -H 'Content-Type: application/json' \
     -d '{"model":"M1","text":"مرحبا كيف حالك؟","beam":4,"max_len":64}'
```

---

## GUI Files

```text
gui/
├── index.html     ← structure (RTL Arabic UI + LTR English output)
├── styles.css     ← color system, cards, responsive layout
├── app.js         ← interactions, debounce, demo phrasebook
├── server.py      ← zero-dependency Python HTTP server
└── inference.py   ← optional real-inference bridge
```

**[← Comparison](06-COMPARISON.md)** · **[Next: Running Guide](08-RUNNING.md)**
