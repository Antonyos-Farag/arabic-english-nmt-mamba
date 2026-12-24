# -*- coding: utf-8 -*-
# Converted from Machine_translation_gpu_full_run.ipynb

# %% [markdown] Cell 1
# # T0: Transformer Baseline for Arabic-to-English NMT
# This notebook performs data preprocessing once, creates the shared artifacts, trains the required Transformer encoder-decoder, and evaluates it with sacreBLEU.

# %% [markdown] Cell 2
# ## 1. Setup and imports

# %% Cell 3
import os, json, re, random, sys, subprocess, urllib.request, unicodedata
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import Dataset, DataLoader
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cu130"])
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import Dataset, DataLoader

try:
    import sentencepiece as spm
    import sacrebleu
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "sacrebleu"])
    import sentencepiece as spm
    import sacrebleu

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
print("Using device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
SMOKE = os.environ.get("SMOKE", "0") == "1"
SEEDS = [1] if SMOKE else [1, 2]

CFG = {
    "split_seed": 42,
    "vocab_size": 4000,
    "max_len": 64,
    "batch_size": 64,
    "epochs": 25,
    "learning_rate": 5e-4,
    "weight_decay": 0.01,
    "dropout": 0.1,
    "label_smoothing": 0.1,
    "beam_size": 4,
    "d_model": 256,
    "n_heads": 8,
    "n_encoder_layers": 3,
    "n_decoder_layers": 3,
    "d_ff": 1024,
}
if SMOKE:
    CFG.update({"vocab_size": 800, "max_len": 32, "batch_size": 32,
                "epochs": 2, "d_model": 64, "n_heads": 4,
                "n_encoder_layers": 1, "n_decoder_layers": 1, "d_ff": 128})

DATA_PATH = Path("ara_.txt")
DATA_URL = "https://raw.githubusercontent.com/SamirMoustafa/nmt-with-attention-for-ar-to-en/master/ara_.txt"
OUTPUT_DIR = Path("shared_outputs")
WORK = Path("t0_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
print("Device:", DEVICE)

# %% [markdown] Cell 4
# ## 2. Cleaning, fixed 80/10/10 split, and shared SentencePiece tokenizer

# %% Cell 5
AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_LETTER = re.compile(r"[\u0600-\u06FF]")

def normalize_ar(text):
    text = unicodedata.normalize("NFKC", text)
    text = AR_DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")
    text = re.sub("[إأآٱ]", "ا", text).replace("ى", "ي")
    text = text.replace("؟", "?").replace("،", ",").replace("؛", ";")
    return re.sub(r"\s+", " ", text).strip()

def normalize_en(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()

if not DATA_PATH.exists():
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)

pairs = []
with DATA_PATH.open("r", encoding="utf-8") as source:
    for line in source:
        fields = line.rstrip("\r\n").split("\t")
        if len(fields) < 2:
            continue
        first, second = fields[0], fields[1]
        if AR_LETTER.search(second) and not AR_LETTER.search(first):
            arabic, english = second, first
        else:
            arabic, english = first, second
            if not AR_LETTER.search(arabic):
                arabic, english = english, arabic
        arabic, english = normalize_ar(arabic), normalize_en(english)
        if arabic and english:
            pairs.append((arabic, english))
pairs = list(dict.fromkeys(pairs))

indices = np.random.RandomState(CFG["split_seed"]).permutation(len(pairs))
train_end = int(0.8 * len(pairs))
validation_end = train_end + int(0.1 * len(pairs))
train_pairs = [pairs[i] for i in indices[:train_end]]
validation_pairs = [pairs[i] for i in indices[train_end:validation_end]]
test_pairs = [pairs[i] for i in indices[validation_end:]]

for name, split_pairs in (
    ("train", train_pairs),
    ("validation", validation_pairs),
    ("test", test_pairs),
):
    with (OUTPUT_DIR / f"{name}.tsv").open("w", encoding="utf-8", newline="") as output:
        for arabic, english in split_pairs:
            output.write(f"{arabic}\t{english}\n")

corpus_path = OUTPUT_DIR / "tokenizer_train.txt"
with corpus_path.open("w", encoding="utf-8") as output:
    for arabic, english in train_pairs:
        output.write(arabic + "\n" + english + "\n")

spm.SentencePieceTrainer.train(
    input=str(corpus_path),
    model_prefix=str(OUTPUT_DIR / "shared"),
    vocab_size=CFG["vocab_size"],
    model_type="bpe",
    character_coverage=1.0,
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
    minloglevel=2,
)
tokenizer = spm.SentencePieceProcessor(model_file=str(OUTPUT_DIR / "shared.model"))
PAD, UNK, BOS, EOS = tokenizer.pad_id(), tokenizer.unk_id(), tokenizer.bos_id(), tokenizer.eos_id()
V = tokenizer.get_piece_size()

for name, split_pairs in (
    ("train", train_pairs),
    ("validation", validation_pairs),
    ("test", test_pairs),
):
    with (OUTPUT_DIR / f"{name}_ids.jsonl").open("w", encoding="utf-8") as output:
        for arabic, english in split_pairs:
            record = {
                "arabic": arabic,
                "english": english,
                "src_ids": tokenizer.encode(arabic, out_type=int),
                "tgt_ids": tokenizer.encode(english, out_type=int),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Train / validation / test:",
      len(train_pairs), len(validation_pairs), len(test_pairs))
print("Shared vocabulary:", V)

# %% [markdown] Cell 6
# ## 3. Padded batches and Transformer architecture

# %% Cell 7
def read_jsonl(name):
    records = []
    with (OUTPUT_DIR / f"{name}_ids.jsonl").open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                records.append(json.loads(line))
    return records

train_records = read_jsonl("train")
validation_records = read_jsonl("validation")
test_records = read_jsonl("test")
if SMOKE:
    test_records = test_records[:16]

class TranslationDataset(Dataset):
    def __init__(self, records):
        self.records = records
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        record = self.records[index]
        src = record["src_ids"][:CFG["max_len"] - 1] + [EOS]
        tgt = record["tgt_ids"][:CFG["max_len"] - 1] + [EOS]
        return torch.tensor(src), torch.tensor([BOS] + tgt[:-1]), torch.tensor(tgt)

def collate(batch):
    src, dec_in, dec_target = zip(*batch)
    src = pad_sequence(src, batch_first=True, padding_value=PAD)
    dec_in = pad_sequence(dec_in, batch_first=True, padding_value=PAD)
    dec_target = pad_sequence(dec_target, batch_first=True, padding_value=PAD)
    src_mask = (src != PAD).unsqueeze(1).unsqueeze(2)
    tgt_mask = torch.triu(torch.ones(dec_in.size(1), dec_in.size(1), dtype=torch.bool), diagonal=1)
    return src, dec_in, dec_target, src_mask, tgt_mask

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe)
    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
    def forward(self, x, mask):
        attn, _ = self.self_attn(x, x, x, key_padding_mask=~mask.squeeze(1).squeeze(1))
        x = self.norm1(x + self.drop(attn))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x

class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
    def forward(self, x, memory, tgt_mask, src_mask, tgt_key_padding_mask):
        attn, _ = self.self_attn(
            x, x, x, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )
        x = self.norm1(x + self.drop(attn))
        attn, _ = self.cross_attn(
            x, memory, memory,
            key_padding_mask=~src_mask.squeeze(1).squeeze(1),
        )
        x = self.norm2(x + self.drop(attn))
        x = self.norm3(x + self.drop(self.ff(x)))
        return x

class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = cfg["d_model"]
        self.embedding = nn.Embedding(V, d_model, padding_idx=PAD)
        self.pos = PositionalEncoding(d_model)
        self.encoder = nn.ModuleList([
            TransformerEncoderLayer(d_model, cfg["n_heads"], cfg["d_ff"], cfg["dropout"])
            for _ in range(cfg["n_encoder_layers"])
        ])
        self.decoder = nn.ModuleList([
            TransformerDecoderLayer(d_model, cfg["n_heads"], cfg["d_ff"], cfg["dropout"])
            for _ in range(cfg["n_decoder_layers"])
        ])
        self.output = nn.Linear(d_model, V)
    def forward(self, src, tgt, src_mask, tgt_mask):
        x = self.pos(self.embedding(src) * np.sqrt(self.embedding.embedding_dim))
        for layer in self.encoder:
            x = layer(x, src_mask)
        y = self.pos(self.embedding(tgt) * np.sqrt(self.embedding.embedding_dim))
        tgt_key_padding_mask = tgt.eq(PAD)
        for layer in self.decoder:
            y = layer(y, x, tgt_mask, src_mask, tgt_key_padding_mask)
        return self.output(y)

print("T0 trainable parameters:",
      sum(p.numel() for p in Transformer(CFG).parameters()))

# %% [markdown] Cell 8
# ## 4. Training with teacher forcing and label smoothing

# %% Cell 9
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_seed(seed):
    set_seed(seed)
    model = Transformer(CFG).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                                  weight_decay=CFG["weight_decay"])
    train_loader = DataLoader(
        TranslationDataset(train_records),
        batch_size=CFG["batch_size"], shuffle=True, collate_fn=collate, pin_memory=True,
    )
    validation_loader = DataLoader(
        TranslationDataset(validation_records),
        batch_size=CFG["batch_size"], shuffle=False, collate_fn=collate, pin_memory=True,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=CFG["label_smoothing"])
    best_loss = float("inf")
    history = []
    checkpoint = WORK / f"t0_seed{seed}.pt"

    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        train_loss = 0.0
        for src, dec_in, target, src_mask, tgt_mask in train_loader:
            src, dec_in, target = src.to(DEVICE, non_blocking=True), dec_in.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
            src_mask, tgt_mask = src_mask.to(DEVICE, non_blocking=True), tgt_mask.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            logits = model(src, dec_in, src_mask, tgt_mask)
            loss = criterion(logits.reshape(-1, V), target.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for src, dec_in, target, src_mask, tgt_mask in validation_loader:
                src, dec_in, target = src.to(DEVICE, non_blocking=True), dec_in.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
                src_mask, tgt_mask = src_mask.to(DEVICE, non_blocking=True), tgt_mask.to(DEVICE, non_blocking=True)
                logits = model(src, dec_in, src_mask, tgt_mask)
                validation_loss += criterion(logits.reshape(-1, V), target.reshape(-1)).item()
        train_loss /= max(1, len(train_loader))
        validation_loss /= max(1, len(validation_loader))
        history.append((train_loss, validation_loss))
        print(f"seed {seed} | epoch {epoch}: train={train_loss:.4f} dev={validation_loss:.4f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), checkpoint)
    return model, history

trained = {}
for seed in SEEDS:
    model, history = train_seed(seed)
    trained[seed] = (model, history)

# %% [markdown] Cell 10
# ## 5. Beam-search decoding and final test-set BLEU

# %% Cell 11
def beam_search(model, source_ids, beam_size=4, max_len=64):
    model.eval()
    src = torch.tensor([source_ids[:max_len - 1] + [EOS]], device=DEVICE)
    src_mask = (src != PAD).unsqueeze(1).unsqueeze(2)
    beams = [(0.0, [BOS])]
    completed = []
    with torch.no_grad():
        for _ in range(max_len):
            candidates = []
            for score, seq in beams:
                if seq[-1] == EOS:
                    completed.append((score, seq))
                    continue
                dec = torch.tensor([seq], device=DEVICE)
                tgt_mask = torch.triu(
                    torch.ones(dec.size(1), dec.size(1), dtype=torch.bool, device=DEVICE),
                    diagonal=1,
                )
                logits = model(src, dec, src_mask, tgt_mask)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                top_scores, top_ids = torch.topk(log_probs[0], beam_size)
                for token_score, token_id in zip(top_scores.tolist(), top_ids.tolist()):
                    candidates.append((score + token_score, seq + [token_id]))
            if not candidates:
                break
            normalized = sorted(
                candidates,
                key=lambda item: item[0] / (len(item[1]) ** 0.6),
                reverse=True,
            )
            beams = normalized[:beam_size]
            if all(seq[-1] == EOS for _, seq in beams):
                completed.extend(beams)
                break
    completed.extend(beams)
    best = max(completed, key=lambda item: item[0] / (len(item[1]) ** 0.6))
    return [token for token in best[1] if token not in (PAD, BOS, EOS)]

def evaluate_seed(seed):
    model, _ = trained[seed]
    model.load_state_dict(torch.load(WORK / f"t0_seed{seed}.pt", map_location=DEVICE))
    hypotheses, references = [], []
    for record in test_records:
        ids = beam_search(model, record["src_ids"], CFG["beam_size"], CFG["max_len"])
        hypotheses.append(tokenizer.decode(ids))
        references.append(record["english"])
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return {"seed": seed, "bleu": bleu.score, "hypotheses": hypotheses, "references": references}

test_results = [evaluate_seed(seed) for seed in SEEDS]
bleu_values = [result["bleu"] for result in test_results]
print("BLEU per seed:", bleu_values)
print("Mean BLEU:", np.mean(bleu_values), "| spread:", np.std(bleu_values))

with (WORK / "t0_results.json").open("w", encoding="utf-8") as output:
    json.dump({
        "configuration": CFG,
        "parameter_count": sum(p.numel() for p in Transformer(CFG).parameters()),
        "bleu_per_seed": bleu_values,
        "mean_bleu": float(np.mean(bleu_values)),
        "spread": float(np.std(bleu_values)),
    }, output, ensure_ascii=False, indent=2)

# %% [markdown] Cell 12
# ## 6. Inference

# %% Cell 13
def translate(arabic_text):
    model, _ = trained[SEEDS[0]]
    ids = beam_search(model, tokenizer.encode(arabic_text, out_type=int),
                       CFG["beam_size"], CFG["max_len"])
    return tokenizer.decode(ids)

print(translate("مرحبا كيف حالك؟"))
