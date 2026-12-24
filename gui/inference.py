#!/usr/bin/env python3
"""
Optional real-inference bridge for the GUI.

Design goal: reuse the EXACT model definitions from ``codes/*.py`` without
duplicating them and without executing the training loops at import time.

How it works
------------
Each training script is a top-level notebook export: importing it would start
training. Instead we parse the source with ``ast`` and keep ONLY explicitly
allow-listed import statements, function definitions and class definitions.
Nothing else from the source is executed. Runtime globals (``PAD``, ``BOS``,
``EOS``, ``V``, ``DEVICE``, ``CFG``, ``Mamba3``) are injected into that
namespace afterwards.

This module is imported lazily by ``server.py``. If PyTorch / sentencepiece /
the checkpoints are missing, the GUI simply stays in its clearly labelled
offline demo mode.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODES = ROOT / "codes"
DEFAULT_SHARED = ROOT / "shared_outputs"
DEFAULT_CKPT = ROOT / "checkpoints"

# T0 saves a raw state_dict; its CFG is not stored in the checkpoint.
T0_FALLBACK_CFG = {
    "d_model": 256, "n_heads": 8, "n_encoder_layers": 3,
    "n_decoder_layers": 3, "d_ff": 1024, "dropout": 0.1,
}
M3_FALLBACK_CFG = {
    "d_model": 128, "n_encoder_layers": 3, "n_decoder_layers": 3,
    "d_state": 16, "expand": 2, "headdim": 32, "ngroups": 1,
    "is_mimo": False, "dropout": 0.3,
}

SPECS = {
    "T0": {
        "file": "Machine_translation_gpu_full_run.py",
        "names": ["PositionalEncoding", "TransformerEncoderLayer",
                  "TransformerDecoderLayer", "Transformer", "beam_search"],
        "class_name": "Transformer",
        "ckpt_names": ["t0_seed1.pt", "t0_seed2.pt"],
        "cfg_fallback": T0_FALLBACK_CFG,
    },
    "M1": {
        "file": "M1_BiMamba1_NMT_with_eval_GPU_run.py",
        "names": ["make_rev_idx", "reverse_padded", "pad_to", "encode_pair",
                  "MambaBlock", "BiMambaEncoderLayer", "HybridDecoderLayer",
                  "MambaNMT", "beam_search"],
        "class_name": "MambaNMT",
        "ckpt_names": ["m1_seed1.pt", "m1_seed2.pt"],
        "cfg_fallback": None,
    },
    "M2": {
        "file": "M2_BiMamba2_NMT_with_eval.py",
        "names": ["segsum", "ssd_chunked", "RMSNormGated", "make_rev_idx",
                  "reverse_padded", "pad_to", "encode_pair", "Mamba2Block",
                  "BiMambaEncoderLayer", "HybridDecoderLayer", "Mamba2NMT",
                  "beam_search"],
        "class_name": "Mamba2NMT",
        "ckpt_names": ["m2_seed1.pt", "m2_seed2.pt"],
        "cfg_fallback": None,
    },
    "M3": {
        "file": "M3_BiMamba3_NMT_with_eval.py",
        "names": ["PositionalEncoding", "Mamba3EncoderBlock", "Mamba3Encoder",
                  "Mamba3DecoderBlock", "Mamba3Decoder", "Mamba3NMT",
                  "beam_search"],
        "class_name": "Mamba3NMT",
        "ckpt_names": ["best_mamba3_nmt.pt"],
        "cfg_fallback": M3_FALLBACK_CFG,
    },
}

# Modules allowed to be imported from the extracted source.
ALLOWED_IMPORTS = {"torch", "torch.nn", "torch.nn.functional", "numpy",
                   "math", "os", "sys", "einops", "mambapy", "mambapy.mamba"}


class InferenceUnavailable(Exception):
    pass


def _extract_defs(source_path: Path, names: list[str]) -> dict:
    """Safely execute only allow-listed import/class/function nodes."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    wanted = set(names)
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Only pure, known-safe imports; ignore try/except install blocks.
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                mods = [node.module or ""]
            if all(any(m == allowed or m.startswith(allowed + ".")
                       for allowed in ALLOWED_IMPORTS) for m in mods):
                keep.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in wanted:
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            keep.append(node)
    found = {n.name for n in keep if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    missing = wanted - found
    if missing:
        raise InferenceUnavailable(f"Missing definitions in {source_path.name}: {sorted(missing)}")
    ns = {"__name__": "gui_extracted", "__file__": str(source_path)}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(source_path), "exec"), ns)
    return ns


def _require_deps(model_id: str):
    try:
        import torch  # noqa: F401
        import sentencepiece  # noqa: F401
    except ImportError as exc:
        raise InferenceUnavailable(f"Missing dependency: {exc.name}. Install requirements.txt.") from exc
    if model_id == "M1":
        try:
            importlib.import_module("mambapy")
        except ImportError as exc:
            raise InferenceUnavailable("M1 needs mambapy: pip install mambapy") from exc
    if model_id == "M3":
        # M3 originally downloads mamba3.py at runtime. For safety the GUI only
        # accepts a local copy.
        candidates = [ROOT / "mamba3_cpu" / "mamba3.py", CODES / "mamba3.py"]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            raise InferenceUnavailable(
                "M3 needs a local mamba3.py (place it in mamba3_cpu/ or codes/). "
                "The GUI never downloads code at runtime."
            )
        sys.path.insert(0, str(found.parent))
        importlib.invalidate_caches()
        try:
            importlib.import_module("mamba3")
        except ImportError as exc:
            raise InferenceUnavailable(f"mamba3.py needs {exc.name}: pip install einops") from exc


def find_checkpoint(model_id: str, ckpt_dir: Path) -> Path | None:
    for name in SPECS[model_id]["ckpt_names"]:
        p = ckpt_dir / name
        if p.is_file():
            return p
    return None


class ModelRunner:
    """Loaded model + tokenizer for one of the four architectures."""

    def __init__(self, model_id: str, ckpt_dir: Path, shared_dir: Path):
        if model_id not in SPECS:
            raise InferenceUnavailable(f"Unknown model: {model_id}")
        self.model_id = model_id
        self.spec = SPECS[model_id]
        _require_deps(model_id)
        import torch
        import sentencepiece as spm

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        spm_path = shared_dir / "shared.model"
        if not spm_path.is_file():
            raise InferenceUnavailable(f"Tokenizer missing: {spm_path} (run T0 first)")
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        self.PAD, self.UNK, self.BOS, self.EOS = (
            self.sp.pad_id(), self.sp.unk_id(), self.sp.bos_id(), self.sp.eos_id()
        )
        self.V = self.sp.get_piece_size()

        ckpt_path = find_checkpoint(model_id, ckpt_dir)
        if ckpt_path is None:
            raise InferenceUnavailable(f"No checkpoint in {ckpt_dir}: {', '.join(self.spec['ckpt_names'])}")
        self.ckpt_path = ckpt_path
        ck = torch.load(ckpt_path, map_location=self.device)

        ns = _extract_defs(CODES / self.spec["file"], self.spec["names"])
        if model_id == "M3":
            from mamba3 import Mamba3
            ns["Mamba3"] = Mamba3

        cfg = None
        vocab = self.V
        if model_id == "T0":
            cfg = dict(T0_FALLBACK_CFG)
            state = ck
            cfg_path = ckpt_dir / "t0_config.json"
            if cfg_path.is_file():
                cfg.update(json.loads(cfg_path.read_text(encoding="utf-8")))
        elif model_id == "M3":
            cfg = dict(M3_FALLBACK_CFG)
            cfg.update(ck.get("config", {}))
            vocab = ck.get("vocab_size", self.V)
            state = ck["model_state_dict"]
        else:
            cfg = ck["cfg"]
            vocab = ck.get("vocab", self.V)
            state = ck["state"]

        ns.update({
            "CFG": cfg, "V": vocab, "VOCAB_SIZE": vocab,
            "PAD": self.PAD, "PAD_ID": self.PAD,
            "UNK": self.UNK, "UNK_ID": self.UNK,
            "BOS": self.BOS, "BOS_ID": self.BOS,
            "EOS": self.EOS, "EOS_ID": self.EOS,
            "DEVICE": self.device,
        })
        self.ns = ns
        self.cfg = cfg
        self.model = ns[self.spec["class_name"]](cfg, vocab, self.PAD) if model_id == "M3" else (
            ns[self.spec["class_name"]](vocab, cfg) if model_id in ("M1", "M2")
            else ns[self.spec["class_name"]](cfg)
        )
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.torch = torch


def _translate_impl(self, text: str, beam: int = 4, max_len: int = 64) -> dict:
    torch = self.torch
    F = torch.nn.functional
    t0 = time.perf_counter()
    with torch.no_grad():
        if self.model_id == "T0":
            ids = self.sp.encode(text, out_type=int)
            out_ids = self.ns["beam_search"](self.model, ids, beam, max_len)
            translation = self.sp.decode(out_ids)
        elif self.model_id in ("M1", "M2"):
            ids = self.sp.encode(text.strip(), out_type=int)[:max_len - 1] + [self.EOS]
            src = self.ns["pad_to"]([ids]).to(self.device)
            out_ids = self.ns["beam_search"](self.model, src, beam, max_len, 0.6)
            translation = self.sp.decode(out_ids)
        else:  # M3
            translation = self.ns["beam_search"](
                self.model, text.strip(), self.sp, beam, max_len, 0.6
            )
    return {
        "translation": translation,
        "mode": "live",
        "model": self.model_id,
        "device": str(self.device),
        "checkpoint": self.ckpt_path.name,
        "beam": beam,
        "max_len": max_len,
        "src_tokens": len(self.sp.encode(text, out_type=int)),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


ModelRunner.translate = _translate_impl


class Registry:
    """Loads each of the four models on demand and caches the instance."""

    def __init__(self):
        self.ckpt_dir = Path(os.environ.get("GUI_CHECKPOINT_DIR", DEFAULT_CKPT)).resolve()
        self.shared_dir = Path(os.environ.get("GUI_SHARED_DIR", DEFAULT_SHARED)).resolve()
        self._loaded: dict[str, ModelRunner] = {}
        self._failed: dict[str, str] = {}

    def status(self) -> dict:
        out = {}
        for mid in SPECS:
            runner = self._loaded.get(mid)
            if runner is not None:
                out[mid] = {"mode": "live", "checkpoint": runner.ckpt_path.name,
                            "device": str(runner.device), "reason": ""}
                continue
            ck = find_checkpoint(mid, self.ckpt_dir)
            if ck is None:
                names = ", ".join(SPECS[mid]["ckpt_names"])
                out[mid] = {"mode": "demo", "checkpoint": None, "device": None,
                            "reason": f"Place {names} in {self.ckpt_dir}"}
                continue
            try:
                self._loaded[mid] = ModelRunner(mid, self.ckpt_dir, self.shared_dir)
                self._failed.pop(mid, None)
                r = self._loaded[mid]
                out[mid] = {"mode": "live", "checkpoint": r.ckpt_path.name,
                            "device": str(r.device), "reason": ""}
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI
                self._failed[mid] = str(exc)
                out[mid] = {"mode": "demo", "checkpoint": ck.name, "device": None,
                            "reason": str(exc)}
        return {"models": out, "checkpoint_dir": str(self.ckpt_dir),
                "shared_dir": str(self.shared_dir),
                "backend": "python"}

    def translate(self, model_id: str, text: str, beam: int = 4, max_len: int = 64) -> dict:
        st = self.status()["models"].get(model_id, {})
        if st.get("mode") != "live":
            return {"mode": "demo", "model": model_id, "translation": None,
                    "reason": st.get("reason", "Checkpoint unavailable")}
        runner = self._loaded[model_id]
        return runner.translate(text, beam, max_len)
