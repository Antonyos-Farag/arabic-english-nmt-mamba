# -*- coding: utf-8 -*-
# Converted from M2_BiMamba2_NMT_with_eval.ipynb

# %% [markdown] Cell 1
# # ROB 301 – Arabic → English NMT: **Model M2**
# ### Bidirectional **Mamba2 (SSD)** encoder  +  Unidirectional **Mamba2** decoder (with cross-attention)
#
# This notebook runs start to finish: preprocessing → tokenizer → model → training (2 seeds) → beam-search
# decoding → sacreBLEU → analysis → inference function.  It is the **Mamba2 version of M1**: everything except the
# Mamba block is identical to M1 (same data, split, tokenizer, optimizer, beam search), so the BLEU difference is
# attributable to Mamba1 → Mamba2.
#
# **Design choices (state these in your report):**
# * Mamba2 is written in **pure PyTorch** (the chunked *State-Space-Duality* algorithm), so it runs on CPU or GPU with no CUDA compilation.
# * **What changes from Mamba1 to Mamba2:** (1) `A` is a *scalar per head* instead of a full `[d_inner × d_state]` matrix;
#   (2) the channels are split into **heads** (`headdim` channels share the same `Δ`, `A`); (3) `B, C` are shared by all heads
#   (a single group); (4) `Δ, B, C` come from **one parallel input projection** (no sequential `x_proj → dt_proj`); (5) a **gated RMSNorm** before the output projection;
#   (6) training uses the **chunked SSD** algorithm (matrix multiplications) instead of a step-by-step scan, and `d_state` can be larger (64 here instead of 16).
# * The decoder is a **hybrid**: each block = causal Mamba2 + cross-attention (Mamba has no built-in cross-attention).
# * Padding is handled explicitly: the reversed pass only reverses the *real* tokens, so padding never reaches the front.
# * Decoding uses a recurrent `step()` (the real Mamba advantage: O(1) per generated token).

# %% [markdown] Cell 2
# ## 0. Setup and configuration
# Everything that must be **identical across all team models** is in `CFG`
# (split seed, vocab size, optimizer, label smoothing, dropout, batch size, epochs, beam width, max length).

# %% Cell 3
import os, re, math, time, random, json, sys, unicodedata, urllib.request
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import sentencepiece as spm
    import sacrebleu
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "sacrebleu"])
    import sentencepiece as spm
    import sacrebleu

SMOKE = os.environ.get("SMOKE", "0") == "1"      # tiny quick run to check that the code works
if not torch.cuda.is_available():
    raise RuntimeError(
        f"This notebook kernel cannot access CUDA. Python: {sys.executable}; "
        f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}. "
        "In VS Code, choose the 'Python (CUDA - RTX 3060)' notebook kernel and restart it."
    )
DEVICE = torch.device("cuda:0")
torch.cuda.set_device(0)
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
print("Python:", sys.executable)
print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GB")

CFG = dict(
    # ---- shared by ALL models (agree on these with your teammates) ----
    data_url   = "https://raw.githubusercontent.com/SamirMoustafa/nmt-with-attention-for-ar-to-en/master/ara_.txt",
    split_seed = 42,            # one fixed split for everybody
    split      = (0.8, 0.1, 0.1),
    vocab_size = 4000,          # shared BPE vocabulary
    max_len    = 64,            # max tokens per sentence (train filter / decode limit)
    batch_size = 64,
    epochs     = 25,
    lr         = 5e-4,
    warmup     = 400,           # warm-up steps, then cosine decay
    weight_decay = 0.01,
    label_smoothing = 0.1,
    dropout    = 0.3,
    beam       = 4,
    len_alpha  = 0.6,           # length-normalisation exponent used when choosing the final beam
    seeds      = [1, 2],        # >= 2 random seeds (mean and spread are reported)
    # ---- Mamba2-specific (M2) ----
    d_model = 512, n_enc = 3, n_dec = 3,
    d_state = 64, d_conv = 4, expand = 2, n_heads = 8,   # n_heads = cross-attention heads
    headdim = 64,               # channels per SSM head  ->  n_ssm_heads = expand*d_model/headdim = 16
    chunk   = 16,               # chunk length of the SSD algorithm (sequences are padded to a multiple of it)
)
WORK = "m2_outputs"

if SMOKE:   # tiny configuration so the whole pipeline finishes in about a minute on CPU
    CFG.update(vocab_size=800, epochs=3, d_model=64, n_enc=1, n_dec=1, n_heads=4,
               d_state=16, headdim=32, chunk=8, batch_size=32, warmup=20, seeds=[1])
CFG.update(json.loads(os.environ.get("CFG_OVERRIDE", "{}")))   # optional: quick experiments without editing the file
SUBSET = int(os.environ.get("SUBSET", 2500 if SMOKE else 0)) or None
N_TEST_EVAL = int(os.environ.get("N_TEST_EVAL", 100 if SMOKE else 0)) or None
os.makedirs(WORK, exist_ok=True)
print("device:", DEVICE, "| smoke:", SMOKE)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# %% [markdown] Cell 4
# ## 1. Load the shared preprocessed data
# Run `Machine_translation.ipynb` first. This notebook only loads its deterministic train/validation/test splits and shared SentencePiece tokenizer.

# %% Cell 5
from pathlib import Path
import json
import os

import sentencepiece as spm

DATA_DIR = Path("shared_outputs")
required = [
    DATA_DIR / "train.tsv",
    DATA_DIR / "validation.tsv",
    DATA_DIR / "test.tsv",
    DATA_DIR / "train_ids.jsonl",
    DATA_DIR / "validation_ids.jsonl",
    DATA_DIR / "test_ids.jsonl",
    DATA_DIR / "shared.model",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError(
        "Run Machine_translation.ipynb first. Missing: " + ", ".join(missing)
    )

def read_tsv(name):
    pairs = []
    with (DATA_DIR / name).open("r", encoding="utf-8") as source:
        for line in source:
            fields = line.rstrip("\r\n").split("\t", 1)
            if len(fields) == 2:
                pairs.append((fields[0], fields[1]))
    return pairs

def read_pairs(filename):
    pairs = []
    with (DATA_DIR / filename).open("r", encoding="utf-8") as source:
        for line in source:
            fields = line.rstrip("\r\n").split("\t", 1)
            if len(fields) == 2:
                pairs.append((fields[0], fields[1]))
    return pairs

train_pairs = read_pairs("train.tsv")
dev_pairs = read_pairs("validation.tsv")
test_pairs = read_pairs("test.tsv")

def read_records(filename):
    records = []
    with (DATA_DIR / filename).open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                records.append(json.loads(line))
    return records

train_records = read_records("train_ids.jsonl")
dev_records = read_records("validation_ids.jsonl")
test_records = read_records("test_ids.jsonl")

sp = spm.SentencePieceProcessor(model_file=str(DATA_DIR / "shared.model"))
PAD, UNK, BOS, EOS = sp.pad_id(), sp.unk_id(), sp.bos_id(), sp.eos_id()
V = sp.get_piece_size()

SMOKE = os.environ.get("SMOKE", "0") == "1"
SUBSET = int(os.environ.get("SUBSET", "0")) or None
if SUBSET:
    train_count = max(1, int(0.8 * SUBSET))
    dev_count = max(1, int(0.1 * SUBSET))
    test_count = max(1, SUBSET - train_count - dev_count)
    train_pairs = train_pairs[:train_count]
    dev_pairs = dev_pairs[:dev_count]
    test_pairs = test_pairs[:test_count]
    train_records = train_records[:train_count]
    dev_records = dev_records[:dev_count]
    test_records = test_records[:test_count]

print("Loaded shared preprocessing:")
print("train =", len(train_pairs), "| validation =", len(dev_pairs), "| test =", len(test_pairs))
print("vocabulary =", V, "| tokenizer =", DATA_DIR / "shared.model")

# %% [markdown] Cell 6
# ### Datasets and padded batches
# * source  = `[tokens] + EOS`
# * decoder input  = `BOS + [tokens]`  and decoder target = `[tokens] + EOS`  (teacher forcing, shifted by one)

# %% Cell 7
def encode_pair(ar, en, L=CFG["max_len"]):
    src = sp.encode(ar)[:L - 1] + [EOS]
    tgt = sp.encode(en)[:L - 1]
    return src, [BOS] + tgt, tgt + [EOS]

class PairDS(Dataset):
    def __init__(self, pairs, drop_long=False):
        self.items = []
        for ar, en in pairs:
            s, ti, to = encode_pair(ar, en)
            if drop_long and (len(sp.encode(ar)) >= CFG["max_len"] or len(sp.encode(en)) >= CFG["max_len"]): continue
            self.items.append((s, ti, to))
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def pad_to(seqs):
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (m - len(s)) for s in seqs], dtype=torch.long)

def collate(batch):
    s, ti, to = zip(*batch)
    return pad_to(s), pad_to(ti), pad_to(to)

train_ds, dev_ds = PairDS(train_pairs, drop_long=True), PairDS(dev_pairs)
print("train sentences after length filter:", len(train_ds))

# %% [markdown] Cell 8
# ## 2. The Mamba2 (SSD) block – written from scratch
# Mamba2 keeps the selective state-space idea of Mamba1 but simplifies the recurrence so it can be computed with matrix multiplications.
# The `d_inner` channels are split into `H = d_inner / headdim` **heads**; all channels of one head share the same `Δ_t` and the same scalar `A`:
#
# ```
# h_t = exp(Δ_t · A_h) · h_{t-1}  +  (Δ_t · x_t) ⊗ B_t        (state update, h is [headdim × d_state] per head, A_h is a SCALAR)
# y_t = h_t · C_t  +  D_h · x_t                                (read-out)
# ```
# `Δ_t, B_t, C_t` are still **computed from the input** (selective), but now they come from a single input projection
# `[z | x | B | C | Δ]`.  A causal depth-wise convolution is applied to `[x | B | C]`, and the output goes through a
# **gated RMSNorm** (`RMSNorm(y ⊙ SiLU(z))`) before the output projection.
#
# **Training (`forward`) uses chunked SSD:** the sequence is cut into chunks of `chunk` tokens; inside a chunk the output is one
# masked matrix product (the "attention-like" dual form), and a small recurrence passes the state from chunk to chunk.
# **Decoding (`step`) uses the plain recurrence** with cached states.  Both compute exactly the same function (checked in section 5).

# %% Cell 9
def segsum(x):
    """Stable segment-sum: out[..., i, j] = sum_{k=j+1..i} x[..., k] for i >= j, -inf otherwise."""
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)                                      # (..., T, T)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~keep, 0)
    xs = torch.cumsum(x, dim=-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~keep, float("-inf"))

def ssd_chunked(X, A, B, C, chunk):
    """Chunked state-space-duality scan (pure PyTorch).
    X: (b,l,h,p) = x*dt   A: (b,l,h) = A_h*dt (<=0)   B, C: (b,l,h,n)   ->   Y: (b,l,h,p).   l must be a multiple of `chunk`."""
    b, l, h, p = X.shape; n = B.size(-1); c = l // chunk
    X = X.reshape(b, c, chunk, h, p); B = B.reshape(b, c, chunk, h, n); C = C.reshape(b, c, chunk, h, n)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)                           # (b,h,c,l)
    A_cum = torch.cumsum(A, dim=-1)
    # 1) inside each chunk (quadratic / "attention-like" form)
    Lmat = torch.exp(segsum(A))                                                  # (b,h,c,l,l)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lmat, X)
    # 2) state produced by each chunk
    decay_states = torch.exp(A_cum[..., -1:] - A_cum)                            # (b,h,c,l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)         # (b,c,h,p,n)
    # 3) pass the state from chunk to chunk (small recurrence over c chunks)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cum[..., -1], (1, 0))))               # (b,h,c+1,c+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    # 4) contribution of the previous chunks' state to every position
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(A_cum))
    return (Y_diag + Y_off).reshape(b, l, h, p)

class RMSNormGated(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))
    def forward(self, y, z):
        y = y * F.silu(z)                                                        # gate first, then normalise
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class Mamba2Block(nn.Module):
    def __init__(self, d_model, d_state=64, d_conv=4, expand=2, headdim=64, chunk=16, dt_min=1e-3, dt_max=0.1):
        super().__init__()
        self.d_inner, self.d_state, self.d_conv = expand * d_model, d_state, d_conv
        assert self.d_inner % headdim == 0, "expand*d_model must be divisible by headdim"
        self.headdim, self.nheads, self.chunk = headdim, self.d_inner // headdim, chunk
        self.conv_dim = self.d_inner + 2 * d_state                               # conv runs over [x | B | C]
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)   # -> [z | x | B | C | dt]
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim,
                                padding=d_conv - 1, bias=True)                  # causal depth-wise conv
        dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))           # softplus^-1(dt)
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1, 16)))   # ONE scalar A per head
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNormGated(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _split(self, zxbcdt):
        return zxbcdt.split([self.d_inner, self.conv_dim, self.nheads], dim=-1)  # z, xBC, dt

    def forward(self, x):                       # x: (B, L, d_model)
        Bsz, L, _ = x.shape
        z, xBC, dt = self._split(self.in_proj(x))
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :L].transpose(1, 2))  # causal conv + SiLU
        xs, Bm, Cm = xBC.split([self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt + self.dt_bias)                                       # (B,L,H) positive step size
        A = -torch.exp(self.A_log.float())                                       # (H,) always negative
        xh = xs.reshape(Bsz, L, self.nheads, self.headdim)
        X, Adt = xh * dt.unsqueeze(-1), A * dt                                   # discretised input and decay
        Bh = Bm.unsqueeze(2).expand(Bsz, L, self.nheads, self.d_state)           # B, C shared by all heads (1 group)
        Ch = Cm.unsqueeze(2).expand(Bsz, L, self.nheads, self.d_state)
        pad = (-L) % self.chunk                                                  # pad (at the END, so causality is kept) to a chunk multiple
        if pad:
            X, Adt, Bh, Ch = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (X, Adt, Bh, Ch))
        y = ssd_chunked(X, Adt, Bh, Ch, self.chunk)[:, :L]
        y = (y + xh * self.D.view(1, 1, -1, 1)).reshape(Bsz, L, self.d_inner)
        return self.out_proj(self.norm(y, z))

    def init_state(self, B, device):
        return (torch.zeros(B, self.conv_dim, self.d_conv, device=device),
                torch.zeros(B, self.nheads, self.headdim, self.d_state, device=device))

    def step(self, x, state):                   # x: (B, d_model) – ONE token
        conv_state, h = state
        z, xBC, dt = self._split(self.in_proj(x))
        conv_state = torch.cat([conv_state[:, :, 1:], xBC.unsqueeze(-1)], dim=-1)   # slide the window
        xBC = F.silu((conv_state * self.conv1d.weight.squeeze(1)).sum(-1) + self.conv1d.bias)
        xs, Bm, Cm = xBC.split([self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt + self.dt_bias)                                       # (B,H)
        A = -torch.exp(self.A_log.float())
        xh = xs.reshape(-1, self.nheads, self.headdim)
        h = h * torch.exp(dt * A).unsqueeze(-1).unsqueeze(-1) \
            + (dt.unsqueeze(-1) * xh).unsqueeze(-1) * Bm.unsqueeze(1).unsqueeze(1)      # (B,H,P,N)
        y = (h * Cm.unsqueeze(1).unsqueeze(1)).sum(-1) + xh * self.D.view(1, -1, 1)
        y = y.reshape(-1, self.d_inner)
        return self.out_proj(self.norm(y, z)), (conv_state, h)

# %% [markdown] Cell 10
# ## 3. Bidirectional encoder layer and hybrid decoder layer
# **Padding-safe reversal.** For a batch row with real length `n` and padded length `L`, we reverse only the first
# `n` positions (`idx[t] = n-1-t` for `t<n`, and `idx[t]=t` for padding).  Reversal is its own inverse, so
# applying it again after the backward Mamba "flips back" the output so both directions line up.

# %% Cell 11
def make_rev_idx(lengths, L):
    t = torch.arange(L, device=lengths.device).unsqueeze(0)                      # (1,L)
    n = lengths.unsqueeze(1)                                                     # (B,1)
    return torch.where(t < n, n - 1 - t, t)                                      # (B,L)

def reverse_padded(x, rev_idx):                                                  # x: (B,L,d)
    return torch.gather(x, 1, rev_idx.unsqueeze(-1).expand_as(x))

class BiMambaEncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c["d_model"])
        self.fwd = Mamba2Block(c["d_model"], c["d_state"], c["d_conv"], c["expand"], c["headdim"], c["chunk"])   # left -> right
        self.bwd = Mamba2Block(c["d_model"], c["d_state"], c["d_conv"], c["expand"], c["headdim"], c["chunk"])   # right -> left
        self.merge = nn.Linear(2 * c["d_model"], c["d_model"])                        # concat + linear
        self.drop = nn.Dropout(c["dropout"])
    def forward(self, x, rev_idx):
        h = self.norm(x)
        f = self.fwd(h)
        b = reverse_padded(self.bwd(reverse_padded(h, rev_idx)), rev_idx)             # reverse, scan, flip back
        return x + self.drop(self.merge(torch.cat([f, b], dim=-1)))

class HybridDecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["d_model"]
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mamba = Mamba2Block(d, c["d_state"], c["d_conv"], c["expand"], c["headdim"], c["chunk"])            # causal by construction
        self.cross = nn.MultiheadAttention(d, c["n_heads"], dropout=c["dropout"], batch_first=True)
        self.drop = nn.Dropout(c["dropout"])
    def forward(self, x, mem, mem_pad):
        x = x + self.drop(self.mamba(self.norm1(x)))                                  # no attention mask needed
        a, _ = self.cross(self.norm2(x), mem, mem, key_padding_mask=mem_pad, need_weights=False)
        return x + self.drop(a)
    def step(self, x, state, mem, mem_pad):                                           # x: (B,d)
        m, state = self.mamba.step(self.norm1(x), state)
        x = x + m
        a, _ = self.cross(self.norm2(x).unsqueeze(1), mem, mem, key_padding_mask=mem_pad, need_weights=False)
        return x + a.squeeze(1), state

# %% [markdown] Cell 12
# ## 4. The full M2 model
# Shared embedding (source, target and the output projection are tied because the BPE vocabulary is shared).
# Mamba has no positional encoding because the recurrence itself carries order information.

# %% Cell 13
class Mamba2NMT(nn.Module):
    def __init__(self, vocab, c):
        super().__init__()
        self.c, self.d = c, c["d_model"]
        self.emb = nn.Embedding(vocab, self.d, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, 0, self.d ** -0.5)
        self.enc = nn.ModuleList([BiMambaEncoderLayer(c) for _ in range(c["n_enc"])])
        self.dec = nn.ModuleList([HybridDecoderLayer(c) for _ in range(c["n_dec"])])
        self.enc_norm, self.dec_norm = nn.LayerNorm(self.d), nn.LayerNorm(self.d)
        self.drop = nn.Dropout(c["dropout"])

    def encode(self, src):
        pad = src.eq(PAD)                                                             # True at padding
        lengths = (~pad).sum(1)
        rev = make_rev_idx(lengths, src.size(1))
        x = self.drop(self.emb(src) * math.sqrt(self.d))
        for layer in self.enc: x = layer(x, rev)
        return self.enc_norm(x), pad

    def decode(self, tgt_in, mem, mem_pad):                                           # teacher forcing
        x = self.drop(self.emb(tgt_in) * math.sqrt(self.d))
        for layer in self.dec: x = layer(x, mem, mem_pad)
        return self.dec_norm(x) @ self.emb.weight.t()                                 # (B,L,V) logits

    def forward(self, src, tgt_in):
        mem, pad = self.encode(src)
        return self.decode(tgt_in, mem, pad)

    # ---- incremental decoding (one token at a time) ----
    def init_states(self, B, device):
        return [l.mamba.init_state(B, device) for l in self.dec]
    def step(self, tok, states, mem, mem_pad):
        x = self.emb(tok) * math.sqrt(self.d)
        new = []
        for layer, st in zip(self.dec, states):
            x, st = layer.step(x, st, mem, mem_pad); new.append(st)
        return self.dec_norm(x) @ self.emb.weight.t(), new

def count_params(m):
    total = sum(p.numel() for p in m.parameters())
    enc = sum(p.numel() for p in m.enc.parameters()); dec = sum(p.numel() for p in m.dec.parameters())
    return dict(total=total, embedding=m.emb.weight.numel(), encoder=enc, decoder=dec)

_tmp = Mamba2NMT(V, CFG)
print("M2 parameter count:", {k: f"{v/1e6:.2f}M" for k, v in count_params(_tmp).items()})
del _tmp

# %% [markdown] Cell 14
# ## 5. Sanity checks (proof that the tricky parts are correct)
# 1. **Padding test** – a sentence encoded alone must give the same vectors as when padded inside a batch.
# 2. **Step test** – one-token-at-a-time decoding (plain recurrence) must equal full-sequence (teacher-forced, **chunked SSD**) decoding.
#    This is the proof that the chunked algorithm is implemented correctly; a small `chunk` is used so that several chunks and the padding-to-a-multiple path are exercised.

# %% Cell 15
@torch.no_grad()
def run_sanity_checks():
    set_seed(0)
    c = dict(CFG); c.update(d_model=64, n_enc=2, n_dec=2, n_heads=4, dropout=0.0, d_state=16, headdim=32, chunk=4)
    m = Mamba2NMT(V, c).eval()
    a = torch.tensor([[5, 9, 12, 7, EOS]]); b = torch.tensor([[5, 9, 12, 7, 30, 31, 32, 33, EOS]])
    ab = pad_to([a[0].tolist(), b[0].tolist()])
    e_alone, _ = m.encode(a); e_batch, _ = m.encode(ab)
    d1 = (e_alone[0] - e_batch[0, :5]).abs().max().item()
    print(f"[padding test] max |alone - padded| over real tokens = {d1:.2e}  ->", "OK" if d1 < 1e-4 else "FAIL")
    tgt = torch.tensor([[BOS, 10, 11, 12, 13, 14]])
    mem, pad = m.encode(a)
    full = m.decode(tgt, mem, pad)
    states, outs = m.init_states(1, a.device), []
    for t in range(tgt.size(1)):
        lg, states = m.step(tgt[:, t], states, mem, pad); outs.append(lg)
    d2 = (full - torch.stack(outs, 1)).abs().max().item()
    print(f"[step test]    max |parallel - recurrent| = {d2:.2e}  ->", "OK" if d2 < 1e-3 else "FAIL")
    assert d1 < 1e-4 and d2 < 1e-3
run_sanity_checks()

# %% [markdown] Cell 16
# ## 6. Beam search, translation and evaluation
# Batched beam search over (sentences × beams) using the recurrent `step()` – states are re-ordered after every step.
# The same beam width and maximum length must be used for all team models.

# %% Cell 17
def normalize_ar(text):
    return text.strip()

@torch.no_grad()
def beam_search(model, src, beam=4, max_len=64, alpha=0.6):
    model.eval(); B, dev = src.size(0), src.device
    mem, mem_pad = model.encode(src)
    mem, mem_pad = mem.repeat_interleave(beam, 0), mem_pad.repeat_interleave(beam, 0)
    states = model.init_states(B * beam, dev)
    tok = torch.full((B * beam,), BOS, device=dev)
    scores = torch.zeros(B, beam, device=dev); scores[:, 1:] = -1e9                # only beam 0 is alive at t=0
    seqs = torch.zeros(B * beam, 0, dtype=torch.long, device=dev)
    finished = torch.zeros(B * beam, dtype=torch.bool, device=dev)
    lens = torch.zeros(B * beam, device=dev)
    base = (torch.arange(B, device=dev) * beam).unsqueeze(1)
    for _ in range(max_len):
        logits, states = model.step(tok, states, mem, mem_pad)
        logp = F.log_softmax(logits.float(), -1)
        Vv = logp.size(-1)
        logp[finished] = -1e9; logp[finished, PAD] = 0.0                            # finished beams only emit PAD
        cand = (scores.reshape(-1, 1) + logp).view(B, beam * Vv)
        scores, idx = cand.topk(beam, dim=-1)
        flat = (base + idx // Vv).reshape(-1)                                        # which old beam each new beam extends
        tok = (idx % Vv).reshape(-1)
        seqs = torch.cat([seqs[flat], tok.unsqueeze(1)], 1)
        finished, lens = finished[flat], lens[flat]
        states = [(c[flat], s[flat]) for c, s in states]
        lens = lens + (~finished).float()
        finished = finished | tok.eq(EOS)
        if finished.all(): break
    best = (scores / lens.clamp(min=1).view(B, beam) ** alpha).argmax(1)
    out = seqs.view(B, beam, -1)[torch.arange(B, device=dev), best].tolist()
    return [s[:s.index(EOS)] if EOS in s else [t for t in s if t != PAD] for s in out]

def translate_texts(model, texts_ar, bs=64):
    ids = [sp.encode(normalize_ar(t))[:CFG["max_len"] - 1] + [EOS] for t in texts_ar]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = [None] * len(ids)
    for i in range(0, len(order), bs):
        chunk = order[i:i + bs]
        src = pad_to([ids[j] for j in chunk]).to(DEVICE)
        for j, s in zip(chunk, beam_search(model, src, CFG["beam"], CFG["max_len"], CFG["len_alpha"])):
            out[j] = sp.decode(s)
    return out

def evaluate_bleu(model, pairs):
    if DEVICE.type == "cuda": torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time()
    hyps = translate_texts(model, [p[0] for p in pairs])
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    dt = time.time() - t0
    refs = [p[1] for p in pairs]
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    mem = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else float("nan")
    return dict(bleu=bleu, hyps=hyps, refs=refs, sec_per_sent=dt / len(pairs), peak_mem_mb=mem)

# %% [markdown] Cell 18
# ## 7. Training (teacher forcing, cross-entropy + label smoothing, AdamW, warm-up + cosine)
# The best epoch by **dev loss** is saved as the checkpoint.  Each seed trains a fresh model.

# %% Cell 19
def make_optimizer(model):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or n.endswith("A_log") or n.endswith(".D") or n.endswith("dt_bias") else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": CFG["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}], lr=CFG["lr"], betas=(0.9, 0.98))

def lr_at(step, total):
    if step < CFG["warmup"]: return CFG["lr"] * (step + 1) / CFG["warmup"]
    p = (step - CFG["warmup"]) / max(1, total - CFG["warmup"])
    return CFG["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

@torch.no_grad()
def dev_loss(model):
    model.eval(); tot, n = 0.0, 0
    for src, ti, to in DataLoader(dev_ds, batch_size=128, collate_fn=collate, pin_memory=True):
        src, ti, to = src.to(DEVICE), ti.to(DEVICE), to.to(DEVICE)
        lg = model(src, ti)
        tot += F.cross_entropy(lg.view(-1, lg.size(-1)), to.view(-1), ignore_index=PAD, reduction="sum").item()
        n += (to != PAD).sum().item()
    return tot / n

def train_model(seed):
    set_seed(seed)
    if len(train_ds) == 0:
        raise RuntimeError("Training dataset is empty. Check TSV parsing and length filtering.")
    model = Mamba2NMT(V, CFG).to(DEVICE)
    opt = make_optimizer(model)
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, collate_fn=collate, generator=g, pin_memory=True)
    total = CFG["epochs"] * len(loader); step, best, ckpt = 0, 1e9, f"{WORK}/m2_seed{seed}.pt"
    t_start = time.time()
    for ep in range(1, CFG["epochs"] + 1):
        model.train(); run, cnt = 0.0, 0
        for src, ti, to in loader:
            src, ti, to = src.to(DEVICE), ti.to(DEVICE), to.to(DEVICE)
            for gp in opt.param_groups: gp["lr"] = lr_at(step, total)
            lg = model(src, ti)
            loss = F.cross_entropy(lg.view(-1, lg.size(-1)), to.view(-1), ignore_index=PAD,
                                   label_smoothing=CFG["label_smoothing"])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            run += loss.item(); cnt += 1; step += 1
        dl = dev_loss(model)
        HISTORY.setdefault(seed, []).append((ep, run / cnt, dl))
        flag = ""
        if dl < best:
            best = dl; flag = " *saved*"
            torch.save(dict(cfg=CFG, vocab=V, state=model.state_dict(), dev_loss=dl, epoch=ep), ckpt)
        print(f"seed {seed} | epoch {ep:02d}/{CFG['epochs']} | train {run/cnt:.3f} | dev {dl:.3f} | "
              f"{time.time()-t_start:5.0f}s{flag}")
    model = Mamba2NMT(V, CFG).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)["state"])     # best-dev checkpoint
    return model.eval(), time.time() - t_start

HISTORY = {}   # per-seed list of (epoch, train_loss, dev_loss) for the graphs
results = {}
for seed in CFG["seeds"]:
    model, train_time = train_model(seed)
    test_set = test_pairs[:N_TEST_EVAL] if N_TEST_EVAL else test_pairs         # TEST SET: used for final evaluation only
    r = evaluate_bleu(model, test_set); r["train_time_s"] = train_time; r["model"] = model
    results[seed] = r
    print(f"==> seed {seed}: test BLEU = {r['bleu']:.2f} | {r['sec_per_sent']*1000:.1f} ms/sentence")

# %% [markdown] Cell 20
# ## 8. Results table, BLEU by sentence length and error analysis

# %% Cell 21
bl = np.array([results[s]["bleu"] for s in CFG["seeds"]])
params = count_params(results[CFG["seeds"][0]]["model"])["total"]
print("| Model | Params | BLEU mean | BLEU std | ms / sentence | peak GPU MB | train time (s) |")
print("|---|---|---|---|---|---|---|")
print(f"| M2 (BiMamba2 enc + Mamba2 dec) | {params/1e6:.2f}M | {bl.mean():.2f} | "
      f"{bl.std(ddof=1) if len(bl) > 1 else float('nan'):.2f} | "
      f"{np.mean([results[s]['sec_per_sent'] for s in CFG['seeds']])*1000:.1f} | "
      f"{(np.mean([results[s]['peak_mem_mb'] for s in CFG['seeds']]) if DEVICE.type == 'cuda' else float('nan')):.0f} | "
      f"{np.mean([results[s]['train_time_s'] for s in CFG['seeds']]):.0f} |")

# BLEU by reference length (words) for the first seed
r = results[CFG["seeds"][0]]
buckets = [(1, 4), (5, 8), (9, 12), (13, 999)]
print("\nBLEU by reference length (words):")
for lo, hi in buckets:
    idx = [i for i, ref in enumerate(r["refs"]) if lo <= len(ref.split()) <= hi]
    if idx:
        b = sacrebleu.corpus_bleu([r["hyps"][i] for i in idx], [[r["refs"][i] for i in idx]]).score
        print(f"  {lo:>2}-{hi if hi<999 else '+':<3} words | n={len(idx):4d} | BLEU {b:5.1f}")

# error analysis: 8 sentences with the lowest sentence-level BLEU
test_set = test_pairs[:N_TEST_EVAL] if N_TEST_EVAL else test_pairs
sent_bleu = [sacrebleu.sentence_bleu(h, [rf]).score for h, rf in zip(r["hyps"], r["refs"])]
print("\nWorst translations (for the error analysis):")
for i in np.argsort(sent_bleu)[:8]:
    print(f"  AR : {test_set[i][0]}\n  REF: {r['refs'][i]}\n  HYP: {r['hyps'][i]}\n")
print("Some good ones:")
for i in np.argsort(sent_bleu)[::-1][:4]:
    print(f"  AR : {test_set[i][0]}\n  REF: {r['refs'][i]}\n  HYP: {r['hyps'][i]}\n")

# %% [markdown] Cell 22
# ## 9. Inference with the saved checkpoint + tokenizer
# Files produced in `m2_outputs/`:  `m2_seed*.pt` (checkpoints), `spm.model` / `spm.vocab` (tokenizer).

# %% Cell 23
def load_m2(ckpt_path=None, spm_path=str(DATA_DIR / "shared.model")):
    global sp
    ckpt_path = ckpt_path or f"{WORK}/m2_seed{CFG['seeds'][0]}.pt"
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    ck = torch.load(ckpt_path, map_location=DEVICE)
    m = Mamba2NMT(ck["vocab"], ck["cfg"]).to(DEVICE); m.load_state_dict(ck["state"])
    return m.eval()

def translate(text_ar, model):
    t0 = time.time()
    out = translate_texts(model, [text_ar])[0]
    return out, time.time() - t0

m2 = load_m2()
for s in ["كيف حالك؟", "أنا أحب القراءة.", "أين المكتبة؟"]:
    out, sec = translate(s, m2)
    print(f"{s}  ->  {out}   ({sec*1000:.0f} ms)")

# %% [markdown] Cell 24
# ## 10. Extended evaluation (BLEU + chrF + TER + R² + perplexity + token accuracy)
# Run **after** the training cell. Uses the saved test-set translations, so it does not re-train anything.
#
# | Metric | What it measures | Better |
# |---|---|---|
# | **BLEU** (sacreBLEU) | n-gram overlap (1-4 grams) between output and reference, times a brevity penalty | higher |
# | **95% CI of BLEU** | bootstrap over test sentences: how stable the BLEU is | narrower |
# | **chrF** | character n-gram F-score, more forgiving to small word-form differences | higher |
# | **TER** | edits (insert/delete/replace/shift) needed to turn output into reference | lower |
# | **R² (length)** | coefficient of determination between *hypothesis length* and *reference length* (words) | closer to 1 |
# | **Perplexity** | `exp(mean NLL)` of the reference tokens under teacher forcing | lower |
# | **Token accuracy** | % of reference tokens that are the model's top-1 guess (teacher forcing) | higher |
#
# **About R²:** R² is a *regression* metric. A translation is text, not a number, so R² cannot be applied to the words directly. The honest, defensible use is on a numeric property of the translation (here: sentence length). Report it as *length R²*, never as "translation R²".

# %% Cell 25
# ======== SHARED EVALUATION CORE (same code pasted in M1, M2, M3) ========
import numpy as np, sacrebleu
from sacrebleu.metrics import BLEU, CHRF, TER

def r2_score_np(y_true, y_pred):
    """R^2 = 1 - SS_res / SS_tot  (coefficient of determination)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

def bootstrap_bleu_ci(hyps, refs, n_boot=200, seed=0):
    """95% confidence interval for corpus BLEU by resampling test sentences."""
    rng = np.random.RandomState(seed); n = len(hyps); scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        scores.append(sacrebleu.corpus_bleu([hyps[i] for i in idx], [[refs[i] for i in idx]]).score)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))

def full_evaluation(hyps, refs, name="model"):
    bleu_metric = BLEU(); bleu = bleu_metric.corpus_score(hyps, [refs])
    chrf = CHRF().corpus_score(hyps, [refs])
    ter  = TER().corpus_score(hyps, [refs])
    ref_len = [len(r.split()) for r in refs]; hyp_len = [len(h.split()) for h in hyps]
    r2_len  = r2_score_np(ref_len, hyp_len)
    ci_lo, ci_hi = bootstrap_bleu_ci(hyps, refs)
    sent_bleu = np.array([sacrebleu.sentence_bleu(h, [r]).score for h, r in zip(hyps, refs)])
    exact = float(np.mean([h.strip().lower() == r.strip().lower() for h, r in zip(hyps, refs)]))
    out = dict(bleu=bleu.score, bleu_ci=(ci_lo, ci_hi), chrf=chrf.score, ter=ter.score,
               r2_length=r2_len, exact_match=exact, mean_sent_bleu=float(sent_bleu.mean()),
               bp=bleu.bp, len_ratio=bleu.sys_len / bleu.ref_len, signature=str(bleu_metric.get_signature()))
    print(f"\n================ EVALUATION: {name} ================")
    print(f"Test sentences        : {len(hyps)}")
    print(f"BLEU (sacreBLEU)      : {out['bleu']:.2f}   95% CI [{ci_lo:.2f}, {ci_hi:.2f}]")
    print(f"  n-gram precisions   : {'/'.join(f'{p:.1f}' for p in bleu.precisions)}  (1/2/3/4-gram)")
    print(f"  brevity penalty     : {bleu.bp:.3f}   length ratio (hyp/ref): {out['len_ratio']:.3f}")
    print(f"chrF                  : {out['chrf']:.2f}   (higher = better)")
    print(f"TER                   : {out['ter']:.2f}   (lower  = better)")
    print(f"R^2 (length)          : {out['r2_length']:.3f}   (hyp word-count vs ref word-count)")
    print(f"Exact-match sentences : {exact*100:.1f}%")
    print(f"Mean sentence BLEU    : {out['mean_sent_bleu']:.2f}")
    print(f"sacreBLEU signature   : {out['signature']}")
    return out

# %% Cell 26
# ---- teacher-forced metrics (perplexity + token accuracy) on the TEST set ----
test_set = test_pairs[:N_TEST_EVAL] if N_TEST_EVAL else test_pairs
test_ds_eval = PairDS(test_set)

@torch.no_grad()
def teacher_forced_metrics(model, ds):
    model.eval(); nll, correct, n = 0.0, 0, 0
    for src, ti, to in DataLoader(ds, batch_size=128, collate_fn=collate, pin_memory=True):
        src, ti, to = src.to(DEVICE), ti.to(DEVICE), to.to(DEVICE)
        lg = model(src, ti)
        mask = to.ne(PAD)
        nll += F.cross_entropy(lg.reshape(-1, lg.size(-1)), to.reshape(-1), ignore_index=PAD, reduction="sum").item()
        correct += ((lg.argmax(-1) == to) & mask).sum().item()
        n += mask.sum().item()
    return math.exp(nll / n), 100.0 * correct / n

all_eval = {}
for seed in CFG["seeds"]:
    r = results[seed]
    ev = full_evaluation(r["hyps"], r["refs"], name=f"M2 (BiMamba2 enc + Mamba2 dec) | seed {seed}")
    ppl, acc = teacher_forced_metrics(r["model"], test_ds_eval)
    ev["perplexity"], ev["token_acc"] = ppl, acc
    print(f"Perplexity (test)     : {ppl:.2f}")
    print(f"Token accuracy (test) : {acc:.1f}%")
    all_eval[seed] = ev

# ---- summary across seeds: mean +- std ----
keys = ["bleu", "chrf", "ter", "r2_length", "perplexity", "token_acc", "exact_match"]
print("\n| Metric | " + " | ".join(f"seed {s}" for s in CFG["seeds"]) + " | mean | std |")
print("|---|" + "---|" * (len(CFG["seeds"]) + 2))
for k in keys:
    v = np.array([all_eval[s][k] for s in CFG["seeds"]])
    std = v.std(ddof=1) if len(v) > 1 else float("nan")
    print(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {v.mean():.3f} | {std:.3f} |")

with open(f"{WORK}/m2_eval_results.json", "w") as f:
    json.dump({str(s): {k: (list(v) if isinstance(v, tuple) else v) for k, v in all_eval[s].items()} for s in all_eval}, f, indent=2)
print(f"\nSaved: {WORK}/m2_eval_results.json")

# %% [markdown] Cell 27
# ### Graphs (matplotlib, shown live in the notebook + saved as PNG)
# 1. **Loss curves** – shows overfitting (dev loss rises while train loss keeps falling)
# 2. **BLEU by sentence length** – where the model is good/bad
# 3. **Length scatter + R²** – hypothesis length vs reference length
# 4. **Per-sentence BLEU histogram** – how many sentences are perfect vs. completely wrong

# %% Cell 28
# ======== PLOTS (matplotlib, shown inline + saved as PNG) ========
import matplotlib.pyplot as plt
import numpy as np, sacrebleu
# [notebook only] %matplotlib inline

def make_plots(hyps, refs, name, history=None, save_to=None):
    """history = {label: [(epoch, train_loss, dev_loss), ...]}  (optional)"""
    ref_len = np.array([len(r.split()) for r in refs]); hyp_len = np.array([len(h.split()) for h in hyps])
    sent_bleu = np.array([sacrebleu.sentence_bleu(h, [r]).score for h, r in zip(hyps, refs)])
    fig, ax = plt.subplots(2, 2, figsize=(13, 9)); fig.suptitle(f"Evaluation – {name}", fontsize=15, fontweight="bold")

    # (1) training curves
    a = ax[0, 0]
    if history:
        for k, (lab, h) in enumerate(history.items()):
            ep, tr, dv = zip(*h); col = f"C{k}"
            a.plot(ep, tr, "--", color=col, label=f"train ({lab})"); a.plot(ep, dv, "-", color=col, label=f"dev ({lab})")
        best = min(((d, e) for h in history.values() for e, _, d in h)); a.axvline(best[1], color="gray", ls=":", lw=1)
        a.set_xlabel("epoch"); a.set_ylabel("loss"); a.legend(fontsize=8); a.set_title("Training / validation loss (dotted = best dev epoch)")
    else:
        a.text(0.5, 0.5, "no training history stored", ha="center"); a.set_title("Training curves")
    a.grid(alpha=.3)

    # (2) BLEU by reference length
    a = ax[0, 1]; buckets = [(1, 4), (5, 8), (9, 12), (13, 999)]; labs, vals, ns = [], [], []
    for lo, hi in buckets:
        idx = [i for i, r in enumerate(ref_len) if lo <= r <= hi]
        if idx:
            vals.append(sacrebleu.corpus_bleu([hyps[i] for i in idx], [[refs[i] for i in idx]]).score)
            labs.append(f"{lo}-{hi if hi < 999 else '+'}"); ns.append(len(idx))
    bars = a.bar(labs, vals, color="#4C78A8")
    for b, v, n in zip(bars, vals, ns): a.text(b.get_x() + b.get_width()/2, v + .5, f"{v:.1f}\n(n={n})", ha="center", fontsize=9)
    a.set_xlabel("reference length (words)"); a.set_ylabel("BLEU"); a.set_title("BLEU by sentence length"); a.set_ylim(0, max(vals + [1]) * 1.25)

    # (3) length scatter + R^2
    a = ax[1, 0]; jitter = np.random.RandomState(0).uniform(-.15, .15, len(ref_len))
    a.scatter(ref_len + jitter, hyp_len + jitter, s=10, alpha=.4, color="#F58518")
    m = max(ref_len.max(), hyp_len.max()) + 1; a.plot([0, m], [0, m], "k--", lw=1, label="perfect (y = x)")
    a.set_xlabel("reference length (words)"); a.set_ylabel("hypothesis length (words)")
    a.set_title(f"Length agreement   R² = {r2_score_np(ref_len, hyp_len):.3f}"); a.legend(); a.grid(alpha=.3)

    # (4) sentence-BLEU histogram
    a = ax[1, 1]; a.hist(sent_bleu, bins=20, color="#54A24B", edgecolor="white")
    a.axvline(sent_bleu.mean(), color="red", ls="--", label=f"mean = {sent_bleu.mean():.1f}")
    a.set_xlabel("sentence-level BLEU"); a.set_ylabel("# sentences"); a.set_title("Distribution of per-sentence quality"); a.legend()

    plt.tight_layout(rect=[0, 0, 1, .96])
    if save_to: plt.savefig(save_to, dpi=150, bbox_inches="tight"); print("saved:", save_to)
    plt.show()

def plot_metric_bars(all_eval, name, save_to=None):
    """BLEU / chrF / TER per seed (side-by-side bars) + mean line."""
    seeds = list(all_eval); fig, ax = plt.subplots(1, 3, figsize=(13, 4)); fig.suptitle(f"Metrics per seed – {name}", fontweight="bold")
    for a, k, t in zip(ax, ["bleu", "chrf", "ter"], ["BLEU (higher=better)", "chrF (higher=better)", "TER (lower=better)"]):
        v = [all_eval[s][k] for s in seeds]; bars = a.bar([f"seed {s}" for s in seeds], v, color="#4C78A8")
        a.axhline(np.mean(v), color="red", ls="--", label=f"mean {np.mean(v):.2f}")
        for b, x in zip(bars, v): a.text(b.get_x() + b.get_width()/2, x, f"{x:.2f}", ha="center", va="bottom")
        a.set_title(t); a.legend()
    plt.tight_layout(rect=[0, 0, 1, .93])
    if save_to: plt.savefig(save_to, dpi=150, bbox_inches="tight")
    plt.show()

# %% Cell 29
# ---- draw the graphs for M2 (BiMamba2 enc + Mamba2 dec) ----
hist = {f"seed {s}": HISTORY[s] for s in CFG["seeds"]} if "HISTORY" in globals() else None
s0 = CFG["seeds"][0]
make_plots(results[s0]["hyps"], results[s0]["refs"], "M2 (BiMamba2 enc + Mamba2 dec) (seed {})".format(s0), hist, f"{WORK}/m2_plots.png")
plot_metric_bars(all_eval, "M2 (BiMamba2 enc + Mamba2 dec)", f"{WORK}/m2_metric_bars.png")
