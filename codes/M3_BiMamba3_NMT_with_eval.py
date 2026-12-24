# -*- coding: utf-8 -*-
# Converted from M3_BiMamba3_NMT_with_eval.ipynb

# %% Cell 1
# [notebook only] %pip install --no-build-isolation git+https://github.com/state-spaces/mamba.git
# [notebook only] %pip install sentencepiece sacrebleu

# %% Cell 2
# [notebook only] %pip install einops

# %% Cell 3
import urllib.request
import os

url = "https://raw.githubusercontent.com/BarryWangQwQ/Mamba-3/main/mamba3.py"

os.makedirs("mamba3_cpu", exist_ok=True)

urllib.request.urlretrieve(
    url,
    "mamba3_cpu/mamba3.py"
)

print("Mamba3 CPU implementation downloaded")

# %% Cell 4
import sys
import torch

sys.path.insert(0, os.path.abspath("mamba3_cpu"))

from mamba3 import Mamba3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Mamba3(
    d_model=64,
    d_state=16,
    expand=2,
    headdim=32,
    ngroups=1,
    is_mimo=False
).to(device)

x = torch.randn(2, 20, 64, device=device)

y = model(x)

print("Device:", device)
print("Input shape:", x.shape)
print("Output shape:", y.shape)
print("Mamba3 CPU test passed:", y.shape == x.shape)

# %% Cell 5
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Mamba3(
    d_model=64,
    d_state=16,
    expand=2,
    headdim=32,
    ngroups=1,
    is_mimo=False
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

x = torch.randn(2, 20, 64, device=device)
target = torch.randn(2, 20, 64, device=device)

model.train()

optimizer.zero_grad()

output = model(x)
loss = nn.MSELoss()(output, target)

loss.backward()

grad_count = sum(
    p.grad is not None
    for p in model.parameters()
)

optimizer.step()

print("Loss:", loss.item())
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Parameters with gradients:", grad_count)
print("Device:", next(model.parameters()).device)
print("Backward test passed:", grad_count > 0)

# %% Cell 6
# [notebook only] %pip install sentencepiece sacrebleu

# %% Cell 7
import os
import re
import math
import random
import unicodedata
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm
import sacrebleu

from torch.utils.data import Dataset, DataLoader

SEEDS = [1, 2]
SEED = SEEDS[0]

if not torch.cuda.is_available():
    raise RuntimeError("GPU training requires CUDA-enabled PyTorch and an available NVIDIA GPU.")
DEVICE = torch.device("cuda")
torch.backends.cudnn.benchmark = True

CFG = {
    "seed": SEED,
    "vocab_size": 4000,
    "max_len": 64,
    "batch_size": 16,
    "epochs": 3 if os.environ.get("SMOKE", "0") == "1" else 25,
    "warmup": 20,
    "learning_rate": 5e-4,
    "weight_decay": 0.01,
    "dropout": 0.3,
    "d_model": 128,
    "n_encoder_layers": 3,
    "n_decoder_layers": 3,
    "d_state": 16,
    "expand": 2,
    "headdim": 32,
    "ngroups": 1,
    "is_mimo": False,
    "label_smoothing": 0.1,
    "beam_size": 4
}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

os.makedirs("m3_cpu_outputs", exist_ok=True)

print("Device:", DEVICE)
print("Configuration loaded successfully")

# %% Cell 8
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
tokenizer = sp
PAD_ID, UNK_ID, BOS_ID, EOS_ID = PAD, UNK, BOS, EOS
VOCAB_SIZE = V

SMOKE = os.environ.get("SMOKE", "0") == "1"
SUBSET = int(os.environ.get("SUBSET", 2500 if SMOKE else 0)) or None
N_TEST_EVAL = int(os.environ.get("N_TEST_EVAL", 100 if SMOKE else 0)) or None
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

# %% Cell 9
# Shared preprocessing is loaded above; this section is intentionally omitted.

# %% Cell 10
# This preprocessing step is intentionally omitted.
# The shared artifacts are loaded in the previous cell.

# %% Cell 11
# This preprocessing step is intentionally omitted.
# The shared artifacts are loaded in the previous cell.

# %% Cell 12

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

MAX_LEN = CFG["max_len"]
BATCH_SIZE = CFG["batch_size"]

class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_len=64):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def encode(self, text):
        ids = self.tokenizer.encode(text, out_type=int)
        ids = [BOS_ID] + ids[:self.max_len - 2] + [EOS_ID]
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, index):
        arabic, english = self.pairs[index]

        src = self.encode(arabic)
        tgt = self.encode(english)

        return src, tgt


def collate_fn(batch):
    sources, targets = zip(*batch)

    src = pad_sequence(
        sources,
        batch_first=True,
        padding_value=PAD_ID
    )

    tgt = pad_sequence(
        targets,
        batch_first=True,
        padding_value=PAD_ID
    )

    tgt_input = tgt[:, :-1]
    tgt_output = tgt[:, 1:]

    src_padding_mask = src.eq(PAD_ID)
    tgt_padding_mask = tgt_input.eq(PAD_ID)

    return {
        "src": src,
        "tgt_input": tgt_input,
        "tgt_output": tgt_output,
        "src_padding_mask": src_padding_mask,
        "tgt_padding_mask": tgt_padding_mask
    }


train_dataset = TranslationDataset(train_pairs, tokenizer, MAX_LEN)
val_dataset = TranslationDataset(dev_pairs, tokenizer, MAX_LEN)
test_dataset = TranslationDataset(test_pairs, tokenizer, MAX_LEN)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

print("Train batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))

batch = next(iter(train_loader))

for key, value in batch.items():
    print(key, value.shape)

print("\nSource example:")
print(tokenizer.decode(batch["src"][0].tolist()))

print("\nTarget input example:")
print(tokenizer.decode(batch["tgt_input"][0].tolist()))

print("\nTarget output example:")
print(tokenizer.decode(batch["tgt_output"][0].tolist()))

# %% Cell 13

import sys
import os
import math
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath("mamba3_cpu"))
from mamba3 import Mamba3

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(
            position * div_term[:d_model // 2]
        )

        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class Mamba3EncoderBlock(nn.Module):
    def __init__(self, d_model, d_state, expand, headdim, dropout):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)

        self.forward_mamba = Mamba3(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            ngroups=1,
            is_mimo=False
        )

        self.backward_mamba = Mamba3(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            ngroups=1,
            is_mimo=False
        )

        self.projection = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x, padding_mask=None):
        residual = x
        x_norm = self.norm1(x)

        forward_output = self.forward_mamba(x_norm)

        if padding_mask is not None:
            lengths = (~padding_mask).sum(dim=1)
        else:
            lengths = torch.full(
                (x.size(0),),
                x.size(1),
                device=x.device,
                dtype=torch.long
            )

        backward_input = x_norm.clone()

        for i, length in enumerate(lengths.tolist()):
            valid_length = int(length)
            backward_input[i, :valid_length] = torch.flip(
                x_norm[i, :valid_length],
                dims=[0]
            )

        backward_output = self.backward_mamba(backward_input)

        backward_output = backward_output.clone()

        for i, length in enumerate(lengths.tolist()):
            valid_length = int(length)
            backward_output[i, :valid_length] = torch.flip(
                backward_output[i, :valid_length],
                dims=[0]
            )

        combined = torch.cat(
            [forward_output, backward_output],
            dim=-1
        )

        x = residual + self.dropout(self.projection(combined))
        x = x.masked_fill(
            padding_mask.unsqueeze(-1),
            0.0
        ) if padding_mask is not None else x

        x = x + self.dropout(
            self.feed_forward(self.norm2(x))
        )

        return x


class Mamba3Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers,
                 d_state, expand, headdim, dropout, pad_id):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_id
        )

        self.position = PositionalEncoding(d_model, dropout)

        self.layers = nn.ModuleList([
            Mamba3EncoderBlock(
                d_model, d_state, expand, headdim, dropout
            )
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, padding_mask):
        x = self.embedding(src) * math.sqrt(self.embedding.embedding_dim)
        x = self.position(x)

        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        for layer in self.layers:
            x = layer(x, padding_mask)

        return self.norm(x)


print("Mamba3 Encoder classes created successfully")

# %% Cell 14

class Mamba3DecoderBlock(nn.Module):
    def __init__(self, d_model, d_state, expand, headdim,
                 n_heads, dropout):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)

        self.mamba = Mamba3(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            ngroups=1,
            is_mimo=False
        )

        self.norm2 = nn.LayerNorm(d_model)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm3 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output,
                src_padding_mask=None):

        residual = x
        x = residual + self.dropout(
            self.mamba(self.norm1(x))
        )

        residual = x

        attention_output, _ = self.cross_attention(
            query=self.norm2(x),
            key=encoder_output,
            value=encoder_output,
            key_padding_mask=src_padding_mask,
            need_weights=False
        )

        x = residual + self.dropout(attention_output)

        x = x + self.dropout(
            self.feed_forward(self.norm3(x))
        )

        return x


class Mamba3Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers,
                 d_state, expand, headdim, n_heads,
                 dropout, pad_id):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_id
        )

        self.position = PositionalEncoding(d_model, dropout)

        self.layers = nn.ModuleList([
            Mamba3DecoderBlock(
                d_model, d_state, expand, headdim,
                n_heads, dropout
            )
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        self.output_projection = nn.Linear(
            d_model, vocab_size
        )

    def forward(self, tgt, encoder_output,
                src_padding_mask=None):

        x = self.embedding(tgt) * math.sqrt(
            self.embedding.embedding_dim
        )

        x = self.position(x)

        for layer in self.layers:
            x = layer(
                x,
                encoder_output,
                src_padding_mask
            )

        x = self.norm(x)

        return self.output_projection(x)


print("Mamba3 Decoder classes created successfully")

# %% Cell 15

class Mamba3NMT(nn.Module):
    def __init__(self, cfg, vocab_size, pad_id):
        super().__init__()

        self.encoder = Mamba3Encoder(
            vocab_size=vocab_size,
            d_model=cfg["d_model"],
            n_layers=cfg["n_encoder_layers"],
            d_state=cfg["d_state"],
            expand=cfg["expand"],
            headdim=cfg["headdim"],
            dropout=cfg["dropout"],
            pad_id=pad_id
        )

        self.decoder = Mamba3Decoder(
            vocab_size=vocab_size,
            d_model=cfg["d_model"],
            n_layers=cfg["n_decoder_layers"],
            d_state=cfg["d_state"],
            expand=cfg["expand"],
            headdim=cfg["headdim"],
            n_heads=4,
            dropout=cfg["dropout"],
            pad_id=pad_id
        )

    def forward(self, src, tgt_input,
                src_padding_mask=None):

        encoder_output = self.encoder(
            src,
            src_padding_mask
        )

        logits = self.decoder(
            tgt_input,
            encoder_output,
            src_padding_mask
        )

        return logits


model = Mamba3NMT(
    cfg=CFG,
    vocab_size=VOCAB_SIZE,
    pad_id=PAD_ID
).to(DEVICE)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Mamba3 NMT model created")
print("Device:", DEVICE)
print("Total parameters:", f"{total_params:,}")
print("Trainable parameters:", f"{trainable_params:,}")

# %% Cell 16

model.eval()

batch = next(iter(train_loader))

src = batch["src"].to(DEVICE)
tgt_input = batch["tgt_input"].to(DEVICE)
src_padding_mask = batch["src_padding_mask"].to(DEVICE)

with torch.no_grad():
    logits = model(
        src,
        tgt_input,
        src_padding_mask
    )

print("Input source:", src.shape)
print("Decoder input:", tgt_input.shape)
print("Model output:", logits.shape)

assert logits.shape == (
    src.size(0),
    tgt_input.size(1),
    VOCAB_SIZE
)

print("Forward pass test passed!")

# %% Cell 17

import torch
import torch.nn as nn
import torch.optim as optim
import os

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID,
    label_smoothing=CFG["label_smoothing"],
    reduction="sum"
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=CFG["learning_rate"],
    weight_decay=CFG["weight_decay"]
)

LR_STEP = 0
LR_TOTAL_STEPS = CFG["epochs"] * max(1, len(train_loader))

def lr_at(step):
    warmup = CFG["warmup"]
    if step < warmup:
        return CFG["learning_rate"] * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, LR_TOTAL_STEPS - warmup)
    progress = min(1.0, max(0.0, progress))
    return CFG["learning_rate"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

# %% Cell 18
import torch
import torch.nn as nn
import torch.optim as optim

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID,
    label_smoothing=CFG["label_smoothing"],
    reduction="sum"
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=CFG["learning_rate"],
    weight_decay=CFG["weight_decay"]
)

LR_STEP = 0
LR_TOTAL_STEPS = CFG["epochs"] * max(1, len(train_loader))

def lr_at(step):
    warmup = CFG["warmup"]
    if step < warmup:
        return CFG["learning_rate"] * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, LR_TOTAL_STEPS - warmup)
    progress = min(1.0, max(0.0, progress))
    return CFG["learning_rate"] * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

def run_epoch(model, loader, training=True):
    global LR_STEP
    model.train(training)
    total_loss = 0.0
    total_tokens = 0

    for step, batch in enumerate(loader):
        src = batch["src"].to(DEVICE)
        tgt_input = batch["tgt_input"].to(DEVICE)
        tgt_output = batch["tgt_output"].to(DEVICE)
        src_mask = batch["src_padding_mask"].to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(src, tgt_input, src_mask)
            loss_sum = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_output.reshape(-1))
            valid_tokens = tgt_output.ne(PAD_ID).sum()
            loss = loss_sum / valid_tokens.clamp(min=1)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr_at(LR_STEP)
                LR_STEP += 1
                optimizer.step()

        total_loss += loss_sum.item()
        total_tokens += valid_tokens.item()

        if training and (step + 1) % 100 == 0:
            print(f"Step {step + 1}/{len(loader)} Loss: {total_loss / max(total_tokens, 1):.4f}")

    return total_loss / max(total_tokens, 1)

BEST_MODEL_PATH = "m3_cpu_outputs/best_mamba3_nmt.pt"
EPOCHS = 1
best_val_loss = float("inf")

for epoch in range(EPOCHS):
    train_loss = run_epoch(model, train_loader, training=True)
    val_loss = run_epoch(model, val_loader, training=False)
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": CFG
        }, BEST_MODEL_PATH)
        print("Best model saved!")

print("\nTraining smoke test completed.")

# %% Cell 19

model.eval()

batch = next(iter(val_loader))

src = batch["src"].to(DEVICE)
tgt = batch["tgt_input"].to(DEVICE)
src_mask = batch["src_padding_mask"].to(DEVICE)

test_position = 3

modified_tgt = tgt.clone()

modified_tgt[:, test_position:] = torch.randint(
    low=4,
    high=VOCAB_SIZE,
    size=modified_tgt[:, test_position:].shape,
    device=DEVICE
)

with torch.no_grad():
    original_logits = model(src, tgt, src_mask)
    modified_logits = model(src, modified_tgt, src_mask)

difference = (
    original_logits[:, :test_position, :] -
    modified_logits[:, :test_position, :]
).abs().max().item()

print("Maximum difference in previous positions:", difference)

if difference < 1e-5:
    print("Causality test passed!")
else:
    print("Causality test failed!")

# %% Cell 20

EPOCHS = CFG["epochs"]
best_val_loss = float("inf")

history = {
    "train_loss": [],
    "val_loss": []
}

for epoch in range(EPOCHS):
    train_loss = run_epoch(
        model, train_loader, training=True
    )

    val_loss = run_epoch(
        model, val_loader, training=False
    )


    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"\nEpoch {epoch + 2}/{EPOCHS + 1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Learning Rate: {current_lr:.6f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save({
            "epoch": epoch + 2,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": CFG
        }, BEST_MODEL_PATH)

        print("Best model saved!")

print("\nFull training completed.")
print("Best validation loss:", best_val_loss)

# %% Cell 21

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["val_loss"])

test_loss = run_epoch(
    model,
    test_loader,
    training=False
)

print("\nTest Loss:", round(test_loss, 4))
print("Test evaluation completed!")

# %% Cell 22
import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.load("shared_outputs/shared.model")

print("Tokenizer loaded:", sp.get_piece_size())

# %% Cell 23
import torch
import torch.nn.functional as F

def beam_search(
    model,
    sentence,
    sp,
    beam_size=4,
    max_len=CFG["max_len"],
    alpha=0.6
):
    model.eval()

    src_ids = [BOS_ID] + sp.encode(sentence, out_type=int) + [EOS_ID]
    src = torch.tensor([src_ids], dtype=torch.long, device=DEVICE)

    src_padding_mask = src.eq(PAD_ID)

    beams = [([BOS_ID], 0.0, False)]

    with torch.no_grad():
        for _ in range(max_len - 1):
            candidates = []

            for tokens, score, finished in beams:
                if finished:
                    candidates.append((tokens, score, True))
                    continue

                tgt = torch.tensor(
                    [tokens],
                    dtype=torch.long,
                    device=DEVICE
                )

                logits = model(src, tgt, src_padding_mask)
                log_probs = F.log_softmax(logits[0, -1], dim=-1)

                top_scores, top_ids = torch.topk(log_probs, beam_size)

                for token_score, token_id in zip(top_scores.tolist(), top_ids.tolist()):
                    new_tokens = tokens + [token_id]
                    new_score = score + token_score

                    candidates.append((
                        new_tokens,
                        new_score,
                        token_id == EOS_ID
                    ))

            def normalized_score(beam):
                tokens, score, _ = beam
                length = max(1, len(tokens) - 1)
                return score / (length ** alpha)

            beams = sorted(
                candidates,
                key=normalized_score,
                reverse=True
            )[:beam_size]

            if all(beam[2] for beam in beams):
                break

    best_tokens = beams[0][0]

    output_ids = [
        token for token in best_tokens
        if token not in (PAD_ID, BOS_ID, EOS_ID)
    ]

    return sp.decode(output_ids)

# %% Cell 24
test_sentence = "ماذا تريد بعد ذلك؟"

translation = beam_search(
    model=model,
    sentence=test_sentence,
    sp=sp,
    beam_size=CFG["beam_size"]
)

print("Arabic:", test_sentence)
print("Mamba3 Translation:", translation)

# %% Cell 25

import sacrebleu
from tqdm.auto import tqdm

model.eval()

hypotheses = []
references = []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Evaluating Test Set"):

        src = batch["src"].to(DEVICE)
        tgt_output = batch["tgt_output"]

        for i in range(src.size(0)):

            src_tokens = src[i].tolist()
            ref_tokens = tgt_output[i].tolist()

            src_tokens = [
                token for token in src_tokens
                if token not in (PAD_ID, BOS_ID, EOS_ID)
            ]

            ref_tokens = [
                token for token in ref_tokens
                if token not in (PAD_ID, BOS_ID, EOS_ID)
            ]

            src_sentence = sp.decode(src_tokens)
            reference = sp.decode(ref_tokens)

            prediction = beam_search(
                model=model,
                sentence=src_sentence,
                sp=sp,
                beam_size=CFG["beam_size"]
            )

            hypotheses.append(prediction)
            references.append(reference)

bleu = sacrebleu.corpus_bleu(
    hypotheses,
    [references]
)

print("Test Samples:", len(hypotheses))
print("SacreBLEU Score:", round(bleu.score, 2))
print("\nBLEU Details:")
print(bleu)

# %% [markdown] Cell 26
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
#
# > M3 was trained once (single seed), so the table has one column and no std. Run it after the cell that builds `hypotheses` / `references`.

# %% Cell 27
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

# %% Cell 28
# ---- teacher-forced metrics (perplexity + token accuracy) on the TEST set ----
@torch.no_grad()
def teacher_forced_metrics(model, loader):
    model.eval(); nll, correct, n = 0.0, 0, 0
    for batch in loader:
        src = batch["src"].to(DEVICE); ti = batch["tgt_input"].to(DEVICE)
        to = batch["tgt_output"].to(DEVICE); sm = batch["src_padding_mask"].to(DEVICE)
        lg = model(src, ti, sm)
        mask = to.ne(PAD_ID)
        nll += F.cross_entropy(lg.reshape(-1, lg.size(-1)), to.reshape(-1), ignore_index=PAD_ID, reduction="sum").item()
        correct += ((lg.argmax(-1) == to) & mask).sum().item()
        n += mask.sum().item()
    return math.exp(nll / n), 100.0 * correct / n

# `hypotheses` and `references` come from the previous cell (beam-search output on the whole test set)
ev = full_evaluation(hypotheses, references, name="M3 (BiMamba3 enc + Mamba3 dec)")
ppl, acc = teacher_forced_metrics(model, test_loader)
ev["perplexity"], ev["token_acc"] = ppl, acc
print(f"Perplexity (test)     : {ppl:.2f}")
print(f"Token accuracy (test) : {acc:.1f}%")

import json
os.makedirs("m3_cpu_outputs", exist_ok=True)
with open("m3_cpu_outputs/m3_eval_results.json", "w") as f:
    json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in ev.items()}, f, indent=2)
print("\nSaved: m3_cpu_outputs/m3_eval_results.json")

# %% [markdown] Cell 29
# ### Graphs (matplotlib, shown live in the notebook + saved as PNG)
# 1. **Loss curves** – shows overfitting (dev loss rises while train loss keeps falling)
# 2. **BLEU by sentence length** – where the model is good/bad
# 3. **Length scatter + R²** – hypothesis length vs reference length
# 4. **Per-sentence BLEU histogram** – how many sentences are perfect vs. completely wrong

# %% Cell 30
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

# %% Cell 31
# ---- draw the graphs for M3 ----
hist = {"M3": [(i + 2, t, v) for i, (t, v) in enumerate(zip(history["train_loss"], history["val_loss"]))]} if "history" in globals() else None
make_plots(hypotheses, references, "M3 (BiMamba3 enc + Mamba3 dec)", hist, "m3_cpu_outputs/m3_plots.png")

# %% [markdown] Cell 32
# ## 12. Fair-comparison checklist
# This notebook uses the shared `shared_outputs/` split and tokenizer. For final reporting, retain both seed runs, the exact parameter count, test-only sacreBLEU, beam width, maximum length, and runtime/memory measurements.

# %% Cell 33
SEEDS = [1, 2]
print("Required fair-comparison seeds:", SEEDS)
print("Shared tokenizer:", DATA_DIR / "shared.model")
print("Test set size:", len(test_pairs))
