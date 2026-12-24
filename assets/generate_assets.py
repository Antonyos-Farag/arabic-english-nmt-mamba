#!/usr/bin/env python3
"""
Generate every SVG diagram used in the documentation.

Pure standard library - no matplotlib / Pillow needed.
Run:  python3 assets/generate_assets.py

Design system (also used by the GUI):
  T0 Transformer : indigo  #4F46E5
  M1 BiMamba1    : teal    #0D9488
  M2 BiMamba2    : amber   #D97706
  M3 BiMamba3    : violet  #7C3AED
  shared pipeline: blue    #2563EB
"""
from __future__ import annotations

import html
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent

C = {
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#475569",
    "faint": "#94A3B8",
    "line": "#CBD5E1",
    "t0": "#4F46E5",
    "t0_bg": "#EEF2FF",
    "m1": "#0D9488",
    "m1_bg": "#CCFBF1",
    "m2": "#D97706",
    "m2_bg": "#FEF3C7",
    "m3": "#7C3AED",
    "m3_bg": "#EDE9FE",
    "blue": "#2563EB",
    "blue_bg": "#DBEAFE",
    "green": "#16A34A",
    "green_bg": "#DCFCE7",
    "red": "#DC2626",
    "red_bg": "#FEE2E2",
}

FONT = "'Segoe UI', Tahoma, Arial, sans-serif"
MONO = "'Cascadia Code', 'SFMono-Regular', Consolas, monospace"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


class Canvas:
    def __init__(self, w: int, h: int, title: str, subtitle: str = ""):
        self.w, self.h = w, h
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">',
            f"<defs>"
            f'<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{C["muted"]}"/></marker>'
            f'<marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{C["blue"]}"/></marker>'
            f'<filter id="sh" x="-10%" y="-10%" width="120%" height="130%">'
            f'<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.08"/>'
            f"</filter></defs>",
            f'<rect width="{w}" height="{h}" rx="16" fill="{C["bg"]}"/>',
            f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="15" '
            f'fill="none" stroke="{C["line"]}" stroke-width="1"/>',
        ]
        self.text(28, 40, title, 21, C["ink"], "700")
        if subtitle:
            self.text(28, 62, subtitle, 12, C["muted"], "400")

    def text(self, x, y, s, size=13, fill=None, weight="400", anchor="start", font=FONT):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill or C["ink"]}" text-anchor="{anchor}">{esc(s)}</text>'
        )

    def multiline(self, x, y, lines, size=12, fill=None, weight="400", anchor="start", lh=17):
        for i, line in enumerate(lines):
            self.text(x, y + i * lh, line, size, fill, weight, anchor)

    def box(self, x, y, w, h, label, fill=None, stroke=None, text_color=None,
            size=12, weight="600", radius=10, sub=None, shadow=False, mono=False):
        fill = fill or C["card"]
        stroke = stroke or C["line"]
        attrs = f' filter="url(#sh)"' if shadow else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"{attrs}/>'
        )
        f = MONO if mono else FONT
        if sub is None:
            self.text(x + w / 2, y + h / 2 + size * 0.35, label, size,
                      text_color or C["ink"], weight, "middle", f)
        else:
            self.text(x + w / 2, y + h / 2 - 4, label, size,
                      text_color or C["ink"], weight, "middle", f)
            self.text(x + w / 2, y + h / 2 + 14, sub, max(9, size - 2),
                      C["muted"], "400", "middle", FONT)

    def arrow(self, x1, y1, x2, y2, color=None, label=None, label_dy=-8):
        col = color or C["muted"]
        marker = "arr-blue" if col == C["blue"] else "arr"
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" '
            f'stroke-width="2" marker-end="url(#{marker})"/>'
        )
        if label:
            self.text((x1 + x2) / 2, (y1 + y2) / 2 + label_dy, label, 10, col, "600", "middle")

    def pill(self, x, y, w, h, label, fill, text_color=None, size=11):
        self.box(x, y, w, h, label, fill, fill, text_color or C["ink"], size, "700", h / 2)

    def line(self, x1, y1, x2, y2, color=None, width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color or C["line"]}" stroke-width="{width}"{d}/>'
        )

    def polyline(self, pts, color, width=2.5, dash=None):
        p = " ".join(f"{x},{y}" for x, y in pts)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<polyline points="{p}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{d}/>'
        )

    def footer(self, note):
        self.line(28, self.h - 34, self.w - 28, self.h - 34, C["line"])
        self.text(28, self.h - 16, note, 10, C["faint"], "400")

    def save(self, name: str):
        self.parts.append("</svg>")
        (OUT / name).write_text("\n".join(self.parts) + "\n", encoding="utf-8")
        print("wrote", name)


def pipeline():
    c = Canvas(1180, 430, "Shared data pipeline",
               "One deterministic preprocessing pass feeds all four models - so every comparison is fair")
    c.pill(28, 84, 150, 26, "STEP 0 · DATA", C["blue_bg"], C["blue"])
    c.box(28, 122, 170, 74, "ara_.txt", C["card"], C["blue"], size=14, sub="tab-separated AR ⇄ EN", shadow=True)
    c.arrow(202, 159, 232, 159, C["blue"])
    c.box(236, 122, 185, 74, "Clean + detect direction", C["blue_bg"], C["blue"],
          sub="NFKC · strip diacritics · dedup", shadow=True)
    c.arrow(425, 159, 455, 159, C["blue"])
    c.box(459, 122, 185, 74, "Fixed split · seed 42", C["blue_bg"], C["blue"],
          sub="80% train / 10% dev / 10% test", shadow=True)
    c.arrow(648, 159, 678, 159, C["blue"])
    c.box(682, 122, 205, 74, "SentencePiece BPE", C["blue_bg"], C["blue"],
          sub="vocab 4000 · shared.model", shadow=True)
    c.arrow(891, 159, 921, 159, C["blue"])
    c.box(925, 122, 225, 74, "shared_outputs/", C["card"], C["blue"],
          sub="*.tsv + *_ids.jsonl + tokenizer", shadow=True)

    c.pill(28, 236, 180, 26, "STEP 1 · FOUR MODELS", C["t0_bg"], C["t0"])
    models = [
        ("T0 · Transformer", "Self-attention + cross-attn", C["t0"], C["t0_bg"]),
        ("M1 · BiMamba1", "S6 selective SSM + cross-attn", C["m1"], C["m1_bg"]),
        ("M2 · BiMamba2", "SSD chunked + cross-attn", C["m2"], C["m2_bg"]),
        ("M3 · BiMamba3", "Mamba3 + PE + FFN + cross-attn", C["m3"], C["m3_bg"]),
    ]
    for i, (title, sub, col, bg) in enumerate(models):
        x = 28 + i * 284
        c.box(x, 274, 268, 72, title, bg, col, col, 13, "700", 10, sub=sub, shadow=True)
        c.arrow(x + 134, 122, x + 134, 268, C["faint"])
        c.arrow(x + 134, 350, x + 134, 378, col)

    c.box(28, 382, 1122, 34, "Beam search (beam = 4, max_len = 64, length exponent α = 0.6)  →  sacreBLEU + chrF + TER + length R² + perplexity + token accuracy",
          C["green_bg"], C["green"], C["green"], 12, "700", 8)
    c.footer("The four training scripts never re-split or re-tokenise: they only read shared_outputs/ produced by T0.")
    c.save("pipeline.svg")


def arch_comparison():
    c = Canvas(1200, 560, "Architecture comparison at a glance",
               "What each encoder / decoder block is actually made of")
    lanes = [
        ("T0", "Transformer", C["t0"], C["t0_bg"],
         ["Embed + Sin/Cos PE", "Self-Attention (L²)", "FFN 256→1024→256"],
         ["Embed + Sin/Cos PE", "Causal Self-Attn", "Cross-Attn", "FFN"],
         "constant LR · d=256 · 3+3 layers"),
        ("M1", "BiMamba1 (S6)", C["m1"], C["m1_bg"],
         ["Embed (no PE)", "Fwd S6 + Bwd S6", "Concat → Linear 2d→d"],
         ["Embed (no PE)", "Causal S6", "Cross-Attn"],
         "warmup 400 + cosine · d=512 · 3+3"),
        ("M2", "BiMamba2 (SSD)", C["m2"], C["m2_bg"],
         ["Embed (no PE)", "Fwd SSD + Bwd SSD", "Concat → Linear 2d→d"],
         ["Embed (no PE)", "Causal SSD", "Cross-Attn"],
         "warmup 400 + cosine · d=512 · 3+3"),
        ("M3", "BiMamba3", C["m3"], C["m3_bg"],
         ["Embed + Sin/Cos PE", "Fwd Mamba3 + Bwd Mamba3", "FFN (4d, GELU)"],
         ["Embed + Sin/Cos PE", "Mamba3", "Cross-Attn", "FFN (4d, GELU)"],
         "warmup 20 + cosine · d=128 · 3+3"),
    ]
    for i, (tag, name, col, bg, enc, dec, note) in enumerate(lanes):
        y = 92 + i * 112
        c.pill(28, y + 20, 46, 34, tag, col, "#FFFFFF", 15)
        c.text(86, y + 32, name, 14, C["ink"], "700")
        c.text(86, y + 51, note, 10, C["muted"], "400")
        # Encoder
        c.text(360, y, "ENCODER", 10, col, "700")
        x = 360
        for j, step in enumerate(enc):
            w = 148 if j != 1 else 168
            c.box(x, y + 10, w, 54, step, bg, col, C["ink"], 10, "600", 8)
            if j < len(enc) - 1:
                c.arrow(x + w + 2, y + 37, x + w + 14, y + 37, col)
            x += w + 16
        # Decoder
        c.text(360, y + 78, "DECODER", 10, col, "700")
        x = 430
        for j, step in enumerate(dec):
            w = 132 if len(step) < 16 else 152
            c.box(x, y + 66, w, 36, step, C["card"], col, C["ink"], 10, "600", 7)
            if j < len(dec) - 1:
                c.arrow(x + w + 2, y + 84, x + w + 12, y + 84, col)
            x += w + 14
        c.line(28, y + 104, 1172, y + 104, C["line"], 1, "4,4")
    c.footer("All four decode with beam = 4 and length normalisation α = 0.6; only M1/M2 cache SSM states during beam search.")
    c.save("architecture-comparison.svg")


def t0_diagram():
    c = Canvas(1120, 470, "T0 · Transformer baseline",
               "Machine_translation_gpu_full_run.py · 432 lines · pure PyTorch nn.MultiheadAttention")
    # Encoder lane
    c.pill(28, 88, 160, 26, "ENCODER (×3)", C["t0_bg"], C["t0"])
    x = 28
    enc = [("Arabic BPE ids", C["card"]), ("Embedding(4000,256)", C["t0_bg"]),
           ("+ Sin/Cos PE", C["t0_bg"]), ("Self-Attention", C["card"]),
           ("Add + LayerNorm", C["card"]), ("FFN 1024 · ReLU", C["card"])]
    for i, (lab, bg) in enumerate(enc):
        w = 152 if i < 2 else 136
        c.box(x, 126, w, 58, lab, bg, C["t0"], size=11, shadow=(i in (1, 3)))
        if i < len(enc) - 1:
            c.arrow(x + w + 2, 155, x + w + 16, 155, C["t0"])
        x += w + 18
    c.text(28, 208, "key_padding_mask = ~(src != PAD)   ·   src_mask shape (B, 1, 1, L)", 11, C["muted"], font=MONO)

    # Decoder lane
    c.pill(28, 232, 170, 26, "DECODER (×3)", C["t0_bg"], C["t0"])
    x = 28
    dec = [("BOS + shifted EN ids", C["card"]), ("Embedding + PE", C["t0_bg"]),
           ("Masked Self-Attn", C["card"]), ("Cross-Attn ↔ memory", C["t0_bg"]),
           ("FFN 1024", C["card"]), ("Linear(256→4000)", C["t0_bg"])]
    for i, (lab, bg) in enumerate(dec):
        w = 154 if i == 0 else 138
        c.box(x, 270, w, 58, lab, bg, C["t0"], size=11, shadow=(i in (2, 3)))
        if i < len(dec) - 1:
            c.arrow(x + w + 2, 299, x + w + 16, 299, C["t0"])
        x += w + 18
    # cross-attention connection from encoder end
    c.parts.append(f'<path d="M 990 184 L 990 222 L 720 222 L 720 266" fill="none" '
                   f'stroke="{C["t0"]}" stroke-width="2" marker-end="url(#arr)"/>')
    c.text(760, 215, "encoder memory", 10, C["t0"], "600")
    c.text(28, 352, "tgt_mask = torch.triu(ones(L, L, bool), diagonal=1)   →   causal, no future tokens", 11, C["muted"], font=MONO)

    c.box(28, 376, 1064, 62,
          "Training: teacher forcing · CrossEntropy(ignore_index=PAD, label_smoothing=0.1) · AdamW(lr=5e-4, wd=0.01), no warmup\n"
          "Decoding: unbatched beam_search() re-runs the full encoder for every beam at every step (simple, but slower)",
          C["t0_bg"], C["t0"], C["ink"], 11, "500", 10)
    c.footer("T0 produces shared_outputs/ (splits, *_ids.jsonl and shared.model) before training itself.")
    c.save("t0-transformer.svg")


def m1_diagram():
    c = Canvas(1140, 470, "M1 · Bidirectional Mamba1 (S6) + Hybrid decoder",
               "M1_BiMamba1_NMT_with_eval_GPU_run.py · 751 lines · mambapy pure-PyTorch S6")
    c.pill(28, 88, 215, 26, "BiMAMBA1 ENCODER (×3)", C["m1_bg"], C["m1"])
    c.box(28, 126, 160, 66, "Embed(d=512)", C["card"], C["m1"], sub="no positional encoding", shadow=True)
    c.arrow(192, 159, 218, 159, C["m1"])
    c.box(222, 126, 150, 66, "LayerNorm", C["m1_bg"], C["m1"])
    c.arrow(376, 159, 402, 159, C["m1"])
    c.box(406, 112, 200, 44, "Forward S6  (→)", C["m1_bg"], C["m1"], sub="left to right")
    c.box(406, 164, 200, 44, "Backward S6  (←)", C["m1_bg"], C["m1"], sub="reverse → scan → reverse")
    c.arrow(610, 134, 642, 159, C["m1"])
    c.arrow(610, 186, 642, 159, C["m1"])
    c.box(646, 126, 190, 66, "Concat + Linear", C["card"], C["m1"], sub="2d → d, residual + dropout", shadow=True)
    c.arrow(840, 159, 866, 159, C["m1"])
    c.box(870, 126, 240, 66, "EncNorm → memory", C["m1_bg"], C["m1"], sub="+ padding mask B", shadow=True)

    c.pill(28, 228, 250, 26, "HYBRID MAMBA1 DECODER (×3)", C["m1_bg"], C["m1"])
    x = 28
    steps = [("Embed(d=512)", C["card"]), ("Causal S6 block", C["m1_bg"]),
             ("Cross-Attention (8 heads)", C["card"]), ("Linear tied to emb", C["m1_bg"])]
    for i, (lab, bg) in enumerate(steps):
        w = 178 if i == 2 else 166
        c.box(x, 266, w, 66, lab, bg, C["m1"], sub=["no PE", "recurrent step()", "attends to memory", "logits (B,L,4000)"][i], shadow=True)
        if i < 3:
            c.arrow(x + w + 2, 299, x + w + 18, 299, C["m1"])
        x += w + 20
    c.parts.append(f'<path d="M 990 196 L 990 224 L 500 224 L 500 262" fill="none" '
                   f'stroke="{C["m1"]}" stroke-width="2" marker-end="url(#arr)"/>')
    c.text(700, 218, "encoder memory", 10, C["m1"], "600")

    c.box(28, 358, 1082, 80,
          "S6 recurrence:   h_t = exp(Δ_t · A) ⊙ h_(t-1) + (Δ_t · B_t) · x_t       y_t = C_t · h_t + D · x_t\n"
          "Δ_t, B_t, C_t depend on x_t (selectivity)  ·  training = parallel scan via mambapy  ·  inference = O(1) per token step()",
          C["m1_bg"], C["m1"], C["ink"], 11, "500", 10)
    c.footer("Sanity checks verify: padding-safe reversal equals single-sentence encoding, and step() equals parallel decode().")
    c.save("m1-bimamba1.svg")


def m2_diagram():
    c = Canvas(1160, 500, "M2 · Bidirectional Mamba2 (SSD) + Hybrid decoder",
               "M2_BiMamba2_NMT_with_eval.py · 814 lines · pure-PyTorch State-Space Duality")
    c.pill(28, 86, 225, 26, "MAMBA2 BLOCK INTERNALS", C["m2_bg"], C["m2"])
    c.box(28, 124, 170, 62, "in_proj (parallel)", C["m2_bg"], C["m2"], sub="[z | x | B | C | Δ]", shadow=True)
    c.arrow(202, 155, 226, 155, C["m2"])
    c.box(230, 124, 195, 62, "Causal depthwise conv", C["card"], C["m2"], sub="d_conv=4 on [x|B|C] + SiLU", shadow=True)
    c.arrow(429, 155, 453, 155, C["m2"])
    c.box(457, 124, 230, 62, "SSD chunked (chunk=16)", C["m2_bg"], C["m2"], sub="intra-chunk matmul + state pass", shadow=True)
    c.arrow(691, 155, 715, 155, C["m2"])
    c.box(719, 124, 190, 62, "+ D·x · Gated RMSNorm", C["card"], C["m2"], sub="RMSNorm(y ⊙ SiLU(z))", shadow=True)
    c.arrow(913, 155, 937, 155, C["m2"])
    c.box(941, 124, 190, 62, "out_proj → d_model", C["m2_bg"], C["m2"], shadow=True)

    c.pill(28, 216, 260, 26, "BIDIRECTIONAL ENCODER / HYBRID DECODER", C["m2_bg"], C["m2"])
    c.box(28, 254, 260, 64, "BiMamba2EncoderLayer (×3)", C["m2_bg"], C["m2"],
          sub="Fwd SSD + padding-safe Bwd SSD", shadow=True)
    c.arrow(292, 286, 326, 286, C["m2"])
    c.box(330, 254, 250, 64, "HybridDecoderLayer (×3)", C["card"], C["m2"],
          sub="Causal SSD + Cross-Attention", shadow=True)
    c.arrow(584, 286, 618, 286, C["m2"])
    c.box(622, 254, 230, 64, "Tied output projection", C["m2_bg"], C["m2"],
          sub="dec_norm(x) @ emb.weight.T", shadow=True)
    c.box(876, 254, 255, 64, "Batched beam search", C["card"], C["m2"],
          sub="step() + state re-ordering", shadow=True)

    c.box(28, 344, 1103, 124,
          "What changed from M1 → M2:\n"
          "• A is ONE scalar per SSM head (not a [d_inner × d_state] matrix); 16 heads of headdim 64 share B, C (1 group)\n"
          "• d_state grows 16 → 64; Δ, B, C come from one parallel projection; gated RMSNorm replaces the SiLU gate\n"
          "• Training uses 4 einsums over chunks (Y_diag + Y_off) instead of a sequential scan; step() still uses the plain recurrence",
          C["m2_bg"], C["m2"], C["ink"], 11, "500", 10)
    c.footer("The step test proves chunked SSD (training) and recurrent step() (decoding) compute the same function (< 1e-3).")
    c.save("m2-bimamba2.svg")


def m3_diagram():
    c = Canvas(1140, 470, "M3 · Bidirectional Mamba3 + Positional Encoding + FFN",
               "M3_BiMamba3_NMT_with_eval.py · 1267 lines · external mamba3.py downloaded at runtime")
    c.pill(28, 86, 220, 26, "EXTERNAL DEPENDENCY", C["red_bg"], C["red"])
    c.box(28, 124, 1082, 48,
          "Cell 3 downloads https://raw.githubusercontent.com/BarryWangQwQ/Mamba-3/main/mamba3.py → mamba3_cpu/mamba3.py, then sys.path.insert(0, ...)",
          C["red_bg"], C["red"], C["ink"], 11, "500", 8, mono=False)

    c.pill(28, 196, 225, 26, "Mamba3EncoderBlock (×3)", C["m3_bg"], C["m3"])
    x = 28
    for i, lab in enumerate(["Embed + Sin/Cos PE", "Forward Mamba3 (→)", "Backward Mamba3 (←)", "Concat → Linear 2d→d", "FFN 4d · GELU"]):
        w = 186 if i in (0, 4) else 172
        c.box(x, 232, w, 56, lab, C["m3_bg"] if i in (1, 2) else C["card"], C["m3"], size=10, shadow=(i in (1, 2)))
        if i < 4:
            c.arrow(x + w + 2, 260, x + w + 14, 260, C["m3"])
        x += w + 16

    c.pill(28, 314, 225, 26, "Mamba3DecoderBlock (×3)", C["m3_bg"], C["m3"])
    x = 28
    for i, lab in enumerate(["Embed + Sin/Cos PE", "Causal Mamba3", "Cross-Attention (4 heads)", "FFN 4d · GELU", "Linear → vocab"]):
        w = 186 if i == 2 else 172
        c.box(x, 350, w, 56, lab, C["m3_bg"] if i == 1 else C["card"], C["m3"], size=10, shadow=(i == 1))
        if i < 4:
            c.arrow(x + w + 2, 378, x + w + 14, 378, C["m3"])
        x += w + 16

    c.footer("Unlike M1/M2: M3 keeps positional encoding, adds a GELU FFN per block, reverses via a Python loop, and has no recurrent step() cache.")
    c.save("m3-bimamba3.svg")


def ssm_vs_ssd():
    c = Canvas(1180, 460, "Selective SSM (S6) vs State-Space Duality (SSD)",
               "The mathematical evolution that separates Mamba1 from Mamba2 and Mamba3")
    c.box(28, 88, 350, 324, "", C["m1_bg"], C["m1"], radius=12)
    c.pill(48, 104, 230, 26, "MAMBA1 · SELECTIVE S6", C["m1"], "#FFFFFF")
    c.multiline(48, 164, ["State:  h ∈ R^(d_inner × d_state)", "A ∈ R^(d_inner × d_state)   (learned diagonal)",
                          "Δ_t, B_t, C_t = f(x_t)   ← selectivity"], 12, C["ink"])
    c.multiline(48, 240, ["h_t = exp(Δ_t·A) ⊙ h_(t-1)", "        + (Δ_t·B_t) · x_t",
                          "y_t = C_t · h_t + D · x_t"], 12, C["m1"], "700", lh=20)
    c.multiline(48, 330, ["Compute: hardware-aware parallel scan", "Decode: O(1) per token via step()"], 11, C["muted"])

    c.arrow(386, 250, 424, 250, C["muted"])

    c.box(430, 88, 350, 324, "", C["m2_bg"], C["m2"], radius=12)
    c.pill(450, 104, 240, 26, "MAMBA2 · CHUNKED SSD", C["m2"], "#FFFFFF")
    c.multiline(450, 164, ["Heads: H = d_inner / headdim = 16", "A_h ∈ R   ← ONE scalar per head",
                          "B_t, C_t shared across all heads", "Δ_t, B_t, C_t from one in_proj"], 12, C["ink"])
    c.multiline(450, 250, ["h_t = exp(Δ_t·A_h)·h_(t-1)", "        + (Δ_t·x_t) ⊗ B_t",
                          "y_t = h_t · C_t + D_h · x_t"], 12, C["m2"], "700", lh=20)
    c.multiline(450, 330, ["Train: 4 einsums / chunk (dual form)", "Decode: plain O(1) recurrence"], 11, C["muted"])

    c.arrow(788, 250, 826, 250, C["muted"])

    c.box(832, 88, 320, 324, "", C["m3_bg"], C["m3"], radius=12)
    c.pill(852, 104, 250, 26, "MAMBA3 · EXTERNAL BLOCK", C["m3"], "#FFFFFF")
    c.multiline(852, 164, ["Imported from Mamba-3 repo", "d_model=128 · d_state=16",
                          "headdim=32 · ngroups=1 · is_mimo=False", "Wrapped in PE + FFN encoder/decoder"], 12, C["ink"])
    c.multiline(852, 256, ["✓ PositionalEncoding added", "✓ GELU FFN (4×d_model) added", "✗ No recurrent step() cache", "✗ Per-row Python flip loop"], 12, C["m3"], "700", lh=22)
    c.multiline(852, 350, ["Full-sequence forward per beam"], 11, C["muted"])

    c.footer("All three remain selective state-space models; M2's SSD reformulation is what unlocks tensor-core friendly training.")
    c.save("ssm-vs-ssd.svg")


def padding_reversal():
    c = Canvas(1120, 390, "Padding-safe bidirectional reversal",
               "make_rev_idx() in M1 and M2 - why padding must never reach the front of the backward scan")
    c.text(40, 104, "Batch row (real length n = 4, padded length L = 8):", 12, C["ink"], "700")
    tokens = ["x₁", "x₂", "x₃", "x₄", "PAD", "PAD", "PAD", "PAD"]
    idxs = ["3", "2", "1", "0", "4", "5", "6", "7"]
    for i in range(8):
        x = 40 + i * 128
        c.box(x, 122, 112, 54, tokens[i], C["blue_bg"] if i < 4 else C["bg"],
              C["blue"] if i < 4 else C["line"], size=15)
        c.text(x + 56, 196, f"idx = {idxs[i]}", 11, C["muted"], "600", "middle", MONO)
        c.arrow(x + 56, 204, x + 56, 236, C["m1"])
        c.box(x, 240, 112, 54, tokens[int(idxs[i])], C["m1_bg"] if i < 4 else C["bg"],
              C["m1"] if i < 4 else C["line"], size=15)
    c.text(40, 326, "reversed real tokens", 12, C["m1"], "700")
    c.text(584, 326, "padding stays at the end → backward S6/SSD never sees PAD before real tokens", 12, C["muted"])
    c.box(40, 340, 1040, 30, "torch.where(t < n, n - 1 - t, t)   then   reverse_padded(...) is applied again to align both directions",
          C["m1_bg"], C["m1"], C["ink"], 11, "600", 7, mono=True)
    c.footer("M3 achieves the same effect with an explicit Python loop over batch rows calling torch.flip on [:valid_length].")
    c.save("padding-reversal.svg")


def beam_search():
    c = Canvas(1140, 400, "Batched beam search with cached SSM states (M1 / M2)",
               "beam = 4 · max_len = 64 · length normalisation α = 0.6")
    c.box(28, 92, 210, 62, "Encode source once", C["blue_bg"], C["blue"], sub="mem (B,L,d)", shadow=True)
    c.arrow(242, 123, 276, 123, C["blue"])
    c.box(280, 92, 220, 62, "repeat_interleave(beam)", C["blue_bg"], C["blue"],
          sub="B·4 beams in parallel", shadow=True)
    c.arrow(504, 123, 538, 123, C["blue"])
    c.box(542, 92, 240, 62, "model.step(tok, states)", C["m1_bg"], C["m1"],
          sub="O(1) SSM + cross-attn", shadow=True)
    c.arrow(786, 123, 820, 123, C["m1"])
    c.box(824, 92, 286, 62, "topk(beam) over B × (4·V)", C["card"], C["m1"],
          sub="select best next tokens", shadow=True)

    c.parts.append(f'<path d="M 967 158 L 967 208 L 662 208 L 662 158" fill="none" '
                   f'stroke="{C["m1"]}" stroke-width="2" marker-end="url(#arr)"/>')
    c.text(700, 202, "re-order states / seqs / lens by flat index", 10, C["m1"], "600")

    c.box(28, 232, 1082, 128,
          "Every step:\n"
          "1. finished beams emit only PAD (logp[finished] = -1e9; logp[finished, PAD] = 0)\n"
          "2. cand = scores + logp → topk(4) gives new scores and flat = base + idx // V\n"
          "3. reorder seqs, finished, lengths and every cached (conv_state, ssm_state) with flat\n"
          "4. stop when all beams finished; pick argmax score / (length ** 0.6)",
          C["m1_bg"], C["m1"], C["ink"], 11, "500", 10)
    c.footer("T0 and M3 use a simpler unbatched beam loop that re-runs the whole forward pass for each candidate.")
    c.save("beam-search.svg")


def lr_schedules():
    c = Canvas(1140, 440, "Learning-rate schedules used in the four scripts",
               "Plotted exactly from the formulas in train_seed() / lr_at() - no measured results")
    x0, y0, w, h = 90, 90, 960, 270
    c.box(x0, y0, w, h, "", C["card"], C["line"], radius=6)
    # axes
    c.line(x0, y0 + h, x0 + w, y0 + h, C["ink"], 1.5)
    c.line(x0, y0, x0, y0 + h, C["ink"], 1.5)
    c.text(x0 + w / 2, y0 + h + 34, "Optimizer step (illustrative, 0 → 2000)", 12, C["muted"], "600", "middle")
    c.text(28, y0 + h / 2, "learning rate", 12, C["muted"], "600")
    for frac, lab in [(1.0, "5e-4"), (0.5, "2.5e-4"), (0.1, "5e-5"), (0.0, "0")]:
        y = y0 + h - frac * h
        c.line(x0, y, x0 + w, y, C["line"], 1, "3,4")
        c.text(x0 - 10, y + 4, lab, 10, C["muted"], "400", "end", MONO)
    for s in [0, 400, 800, 1200, 1600, 2000]:
        x = x0 + (s / 2000) * w
        c.text(x, y0 + h + 18, str(s), 10, C["muted"], "400", "middle", MONO)

    def lr_schedule(kind, step, total=2000, lr=5e-4, warmup=400):
        if kind == "t0":
            return lr
        if step < warmup:
            return lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    for kind, col, label, warmup in [("t0", C["t0"], "T0: constant 5e-4", 400),
                                     ("cos", C["m1"], "M1 / M2: warmup 400 + cosine", 400),
                                     ("cos", C["m3"], "M3: warmup 20 + cosine", 20)]:
        pts = []
        for s in range(0, 2001, 10):
            v = lr_schedule(kind, s, warmup=warmup)
            pts.append((x0 + (s / 2000) * w, y0 + h - (v / 5e-4) * h))
        c.polyline(pts, col, 2.8)
    # legend
    for i, (col, lab) in enumerate([(C["t0"], "T0 · constant AdamW"),
                                    (C["m1"], "M1/M2 · warmup 400 + cosine → 10%"),
                                    (C["m3"], "M3 · warmup 20 + cosine → 10%")]):
        c.line(90 + i * 340, 386, 118 + i * 340, 386, col, 3)
        c.text(126 + i * 340, 390, lab, 11, C["ink"], "600")
    c.footer("All four use AdamW(lr=5e-4, weight_decay=0.01) + gradient clipping 1.0; M1/M2 add per-parameter weight-decay groups.")
    c.save("lr-schedules.svg")


def complexity():
    c = Canvas(1120, 420, "Computational pattern: attention vs SSM (conceptual)",
               "Qualitative scaling with sequence length L - not benchmark measurements")
    x0, y0, w, h = 90, 90, 920, 250
    c.box(x0, y0, w, h, "", C["card"], C["line"], radius=6)
    c.line(x0, y0 + h, x0 + w, y0 + h, C["ink"], 1.5)
    c.line(x0, y0, x0, y0 + h, C["ink"], 1.5)
    c.text(x0 + w / 2, y0 + h + 34, "Sequence length L  (max_len = 64 in all four scripts)", 12, C["muted"], "600", "middle")
    c.text(22, y0 + h / 2, "cost", 12, C["muted"], "600")
    # quadratic curve
    quad = [(x0 + (t / 64) * w, y0 + h - (t / 64) ** 2 * (h - 20) - 10) for t in range(1, 65, 2)]
    lin = [(x0 + (t / 64) * w, y0 + h - (t / 64) * (h * 0.58) - 10) for t in range(1, 65, 2)]
    c.polyline(quad, C["t0"], 3)
    c.polyline(lin, C["m1"], 3)
    c.text(x0 + w - 150, y0 + 46, "Self-attention: O(L²)", 12, C["t0"], "700")
    c.text(x0 + w - 190, y0 + h - 118, "SSM / SSD: O(L)", 12, C["m1"], "700")
    c.box(28, 362, 1064, 36,
          "Decoding one token: attention recomputes over the whole prefix (growing cost), while Mamba's cached step() is O(1) per token.",
          C["m1_bg"], C["m1"], C["ink"], 11, "600", 8)
    c.footer("At L = 64 the asymptotic advantage is modest; real speed depends on chunk size, d_model and GPU kernels.")
    c.save("complexity.svg")


def eval_metrics():
    c = Canvas(1160, 400, "Evaluation toolkit shared across M1 / M2 / M3",
               "Section 10 (Extended evaluation) + Section 11 (Plots) are the same code pasted into all three Mamba scripts")
    c.box(28, 92, 520, 230, "", C["blue_bg"], C["blue"], radius=12)
    c.pill(48, 108, 270, 26, "GENERATION-BASED (beam search)", C["blue"], "#FFFFFF")
    c.multiline(48, 162, [
        "BLEU (sacreBLEU 1-4 grams + brevity penalty)   ↑",
        "95% CI of BLEU (200 bootstrap resamples)",
        "chrF (character n-gram F-score)   ↑",
        "TER (edit distance: ins/del/sub/shift)   ↓",
        "Exact-match sentence rate   ↑",
        "Mean sentence-level BLEU   ↑",
        "Length R² (hyp word count vs ref word count) → 1",
    ], 12, C["ink"], lh=24)

    c.box(580, 92, 550, 230, "", C["green_bg"], C["green"], radius=12)
    c.pill(600, 108, 290, 26, "TEACHER-FORCED (reference tokens)", C["green"], "#FFFFFF")
    c.multiline(600, 162, [
        "Perplexity = exp(mean NLL on test tokens)   ↓",
        "Token accuracy = % top-1 correct   ↑",
        "Dev loss per token → best checkpoint",
        "Train / dev loss curves (overfitting check)",
    ], 12, C["ink"], lh=24)
    c.multiline(600, 268, ["NOTE: R² is valid only on the numeric", "property 'sentence length', never on words."],
                11, C["red"], "700", lh=18)

    c.box(28, 340, 1102, 38,
          "Plots: 2×2 dashboard (loss curves · BLEU by length bucket · length scatter + R² · sentence-BLEU histogram) + per-seed metric bars",
          C["card"], C["line"], C["ink"], 11, "600", 8)
    c.footer("T0 only reports corpus BLEU per seed (mean + std); it does not include the extended evaluation core.")
    c.save("eval-metrics.svg")


if __name__ == "__main__":
    pipeline()
    arch_comparison()
    t0_diagram()
    m1_diagram()
    m2_diagram()
    m3_diagram()
    ssm_vs_ssd()
    padding_reversal()
    beam_search()
    lr_schedules()
    complexity()
    eval_metrics()
