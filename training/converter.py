#!/usr/bin/env python3
"""Convert user training data (JSONL/CSV/TSV) or SnarkHyperNet checkpoints into
chained TI-84+ CE LAIP v4/v5 AppVar packs (.8xg group + .8xv shards).

Usage examples:
  1) Convert user Q&A JSONL or CSV flashcards into an installable .8xg pack:
       python3 training/converter.py --input my_bio.jsonl --name BIO101 \
           --title "Biology 101" --desc "Cells, genetics & ecology" --out bin/packs

  2) Train & pack from a phrase_bank.json + training JSONL:
       python3 training/converter.py --bank phrase_bank.json --data train.jsonl \
           --name SNARK --title "Snark (11th Doc)" --desc "48MHz Time Lord" --math --out bin/packs

  3) Re-pack an existing snark_matrix_ckpt.pt directly (no retraining):
       python3 training/converter.py --ckpt snark_matrix_ckpt.pt \
           --name SNARK --title "Snark (11th Doc)" --desc "48MHz Time Lord" --math --out bin/packs
"""
import argparse
from collections import Counter
import unicodedata
import csv
import gzip
import json
import lzma
import math
from pathlib import Path
import random
import re
import struct
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_IN = 128
N_CUE = 16
HASH_SLOTS = D_IN - N_CUE  # 112

LINK_HDR_STRUCT = struct.Struct("<4sBBH9sIHB")  # 24 bytes
PACK_HDR_STRUCT = struct.Struct("<24s40sHBBHHHHHHHHHHi256s")  # 348 bytes

COMPLIMENT_WORDS = {
    "smart", "genius", "brilliant", "clever", "cool", "awesome", "funny",
    "hilarious", "good", "great", "best", "nice", "amazing", "love", "thank",
    "thanks", "thx", "ty", "rock", "impressive", "favorite", "sweet",
}
INSULT_WORDS = {
    "dumb", "stupid", "idiot", "moron", "suck", "sucks", "trash", "garbage",
    "useless", "shut", "hate", "bad", "worst", "terrible", "ugly", "annoying",
    "lag", "slow", "lame", "pathetic", "broken", "loser",
}
TRIVIA_WORDS = {
    "capital", "president", "invented", "born", "died", "won", "painted",
    "country", "city", "ocean", "mountain", "planet", "moon", "moons", "history",
    "war", "king", "queen", "movie", "song", "population", "tall", "deep",
    "distance", "year", "century", "author", "wrote", "discovered", "matter",
    "quantum", "photosynthesis", "pyramids", "eiffel", "breakfast", "dog",
    "recipe", "stock", "price", "boiling", "dolphins", "gravity", "explain",
    "define", "meaning",
}
DOC_WORDS = {
    "doctor", "tardis", "fez", "fezzes", "bowtie", "bow", "tie", "ties",
    "geronimo", "dalek", "daleks", "cyberman", "cybermen", "custard", "sonic",
    "screwdriver", "gallifrey", "angel", "angels", "pond", "rory", "river",
    "toaster", "ti84", "ti", "84", "ez80", "calculator", "ram", "flash",
    "battery", "batteries", "48", "mhz",
}
WH_WORDS = {"who", "what", "where", "when", "why", "how", "which", "whose"}
MATH_WORDS = {
    "math", "calculus", "algebra", "derivative", "integral", "equation", "solve",
    "homework", "essay", "test", "exam", "worksheet",
}
AI_WORDS = {"chatgpt", "gpt", "gpt4", "claude", "gemini", "siri", "alexa", "openai", "llm", "ai"}
TIME_WORDS = {"time", "weather", "rain", "raining", "day", "date", "hot", "cold", "outside", "clock"}

TOPIC_SKIP = (
    COMPLIMENT_WORDS | INSULT_WORDS | WH_WORDS | {
        "a", "an", "the", "is", "are", "was", "were", "be", "do", "does", "did",
        "can", "could", "would", "should", "will", "about", "of", "in", "on",
        "to", "for", "with", "tell", "me", "explain", "define", "give", "and",
        "calculator", "geronimo", "you", "your", "youre", "you're", "u", "ur",
        "please", "bro", "mate", "now", "this", "that", "it",
        "re", "ve", "ll", "im", "am", "have", "has", "had", "been",
        "dont", "cant", "whats", "whos", "isnt", "arent",
    }
)

OUT_OF_DOMAIN_PROBES = [
    "asdf qwerty pineapple", "zxcvbnm banana phone", "blorp fizzbuzz widget",
    "who won the 1998 world cup", "what is the capital of burkina faso",
    "how tall is mount kilimanjaro", "who invented the toaster",
    "what is the stock price of apple", "recipe for sourdough pancakes",
    "sing me a pop song", "what did napoleon eat for lunch",
    "when is the next solar eclipse in tokyo",
]


def valid_var_name(name: str) -> str:
    n = name.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]{0,7}", n):
        raise ValueError(f"Invalid TI AppVar name {name!r}: must be 1-8 A-Z/0-9 starting with A-Z")
    return n


def shard_name(head: str, seq_idx: int) -> str:
    if seq_idx == 0:
        return head
    suffix = str(seq_idx)
    stem = head[: 8 - len(suffix)]
    return f"{stem}{suffix}"


def extract_topic(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    kept = [w for w in words if w not in TOPIC_SKIP and len(w) >= 2]
    if not kept:
        return ""
    res = " ".join(kept[:3])
    return res if 3 <= len(res) <= 22 else ""


def djb2_bytes(b: bytes) -> int:
    h = 5381
    for ch in b:
        h = ((h * 33) + ch) & 0xFFFFFFFF
    return h


def featurize(text: str) -> np.ndarray:
    """Bit-exact replica of matrix_featurize() in lib/hypernet.c."""
    raw = text.lower()
    has_q = ("?" in raw)
    has_ex = ("!" in raw)
    has_dig = any("0" <= c <= "9" for c in raw)
    words = re.findall(r"[a-z0-9']+", raw)[:24]
    acc = np.zeros(D_IN, dtype=np.int32)
    has_comp = has_ins = has_triv = has_doc = False
    has_wh = has_you = has_me = has_math = has_ai = has_time = False

    for i, w in enumerate(words):
        if w in COMPLIMENT_WORDS: has_comp = True
        if w in INSULT_WORDS: has_ins = True
        if w in TRIVIA_WORDS: has_triv = True
        if w in DOC_WORDS: has_doc = True
        if w in WH_WORDS: has_wh = True
        if w in {"you", "your", "youre", "you're", "u", "ur"}: has_you = True
        if w in {"i", "me", "my", "im", "i'm"}: has_me = True
        if w in MATH_WORDS: has_math = True
        if w in AI_WORDS: has_ai = True
        if w in TIME_WORDS: has_time = True

        h = djb2_bytes(w.encode("ascii", errors="ignore"))
        acc[h % HASH_SLOTS] += 4 if ((h >> 8) & 1) == 0 else -4
        if len(w) >= 4:
            for k in range(len(w) - 2):
                hg = djb2_bytes(("#" + w[k:k + 3]).encode("ascii", errors="ignore"))
                acc[hg % HASH_SLOTS] += 1 if ((hg >> 8) & 1) == 0 else -1
        if i + 1 < len(words):
            hb = djb2_bytes((w + "_" + words[i + 1]).encode("ascii", errors="ignore"))
            acc[hb % HASH_SLOTS] += 6 if ((hb >> 8) & 1) == 0 else -6

    cues = [
        1 if (has_q or has_wh) else 0,
        1 if has_ex else 0,
        1 if has_dig else 0,
        1 if len(words) <= 2 else 0,
        1 if len(words) >= 6 else 0,
        1 if has_comp else 0,
        1 if has_ins else 0,
        1 if has_triv else 0,
        1 if has_doc else 0,
        1 if has_you else 0,
        1 if has_me else 0,
        1 if has_math else 0,
        1 if has_ai else 0,
        1 if has_time else 0,
        1 if has_wh else 0,
        1 if (has_comp and (has_q or has_wh or has_triv)) else (-1 if (has_ins and (has_q or has_wh or has_triv)) else 0),
    ]
    for k, c in enumerate(cues):
        acc[HASH_SLOTS + k] = 8 if c > 0 else (-8 if c < 0 else 0)

    acc = np.clip(acc, -16, 16)
    out = np.empty(D_IN, dtype=np.int8)
    for i, v in enumerate(acc):
        iv = int(v)
        out[i] = ((iv * 15 + 1) // 2) if iv >= 0 else -(((-iv) * 15 + 1) // 2)
    return out


class HyperNet(nn.Module):
    """Prompt-word multiplicative hypernetwork + autoregressive slot transforms."""
    def __init__(self, n_open: int, n_core: int, n_close: int,
                 m01_mask: np.ndarray, m12_mask: np.ndarray, h_dim: int = 24):
        super().__init__()
        self.h_dim = h_dim
        self.fc1 = nn.Linear(D_IN, h_dim)
        self.w_mod = nn.Linear(D_IN, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.unk_head = nn.Linear(h_dim, 1)
        self.e_open = nn.Linear(h_dim, n_open)
        self.e_core = nn.Linear(h_dim, n_core)
        self.e_close = nn.Linear(h_dim, n_close)
        self.t01 = nn.Parameter(torch.zeros(n_open, h_dim))
        self.t12 = nn.Parameter(torch.zeros(n_core, h_dim))
        self.m01 = nn.Parameter(torch.zeros(n_open, n_core))
        self.m12 = nn.Parameter(torch.zeros(n_core, n_close))
        self.register_buffer("mask01", torch.from_numpy(m01_mask))
        self.register_buffer("mask12", torch.from_numpy(m12_mask))

    def encode(self, x):
        h = F.relu(self.fc1(x)).clamp(max=1.0)
        g_mod = 1.0 + self.w_mod(x).clamp(-0.75, 0.75)
        h_mod = (h * g_mod).clamp(max=1.5)
        return F.relu(self.fc2(h) + h_mod).clamp(max=1.0)

    def forward(self, x, oid_true=None, cid_true=None):
        u0 = self.encode(x)
        unk_logit = self.unk_head(u0).squeeze(-1)
        s0 = self.e_open(u0)
        oid = s0.argmax(dim=-1) if oid_true is None else oid_true

        g01 = (1.0 + self.t01[oid]).clamp(0.25, 1.75)
        u1 = (u0 * g01).clamp(max=1.0)
        s1 = self.e_core(u1) + torch.where(
            self.mask01[oid], self.m01[oid],
            torch.full((x.shape[0], self.e_core.out_features), -20.0, device=x.device),
        )
        cid = s1.argmax(dim=-1) if cid_true is None else cid_true

        g12 = (1.0 + self.t12[cid]).clamp(0.25, 1.75)
        u2 = (u1 * g12).clamp(max=1.0)
        s2 = self.e_close(u2) + torch.where(
            self.mask12[cid], self.m12[cid],
            torch.full((x.shape[0], self.e_close.out_features), -20.0, device=x.device),
        )
        return unk_logit, s0, s1, s2


def build_compat_masks(bank: dict):
    o_by_id = {o["id"]: i for i, o in enumerate(bank["openers"])}
    z_by_id = {z["id"]: i for i, z in enumerate(bank["closers"])}
    if "compat_01" in bank and "compat_12" in bank:
        m01 = np.array(bank["compat_01"], dtype=bool)
        m12 = np.array(bank["compat_12"], dtype=bool)
        return m01, m12, o_by_id, z_by_id

    n0, n1, n2 = len(bank["openers"]), len(bank["cores"]), len(bank["closers"])
    m01 = np.zeros((n0, n1), dtype=bool)
    m12 = np.zeros((n1, n2), dtype=bool)
    for j, c in enumerate(bank["cores"]):
        allowed_o = c.get("allow_openers", ["none"])
        if "*" in allowed_o:
            m01[:, j] = True
        else:
            for o_name in allowed_o:
                for oi, op in enumerate(bank["openers"]):
                    if op.get("tone") == o_name or op["id"] == o_name:
                        m01[oi, j] = True
        if c.get("allow_closer", False):
            m12[j, :] = True
        else:
            m12[j, z_by_id[bank["closers"][0]["id"]]] = True
    return m01, m12, o_by_id, z_by_id


def _extract_obj_pairs(obj: dict, pairs: list):
    if "messages" in obj and isinstance(obj["messages"], list):
        msgs = obj["messages"]
        for i in range(len(msgs) - 1):
            if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                q = str(msgs[i].get("content", "")).strip()
                a = str(msgs[i + 1].get("content", "")).strip()
                if q and a:
                    pairs.append((q, a))
        return
    if "conversations" in obj and isinstance(obj["conversations"], list):
        convs = obj["conversations"]
        for i in range(len(convs) - 1):
            r0 = str(convs[i].get("from") or convs[i].get("role") or "").lower()
            r1 = str(convs[i + 1].get("from") or convs[i + 1].get("role") or "").lower()
            if r0 in ("human", "user") and r1 in ("gpt", "assistant", "bot"):
                q = str(convs[i].get("value") or convs[i].get("content") or "").strip()
                a = str(convs[i + 1].get("value") or convs[i + 1].get("content") or "").strip()
                if q and a:
                    pairs.append((q, a))
        return
    if "value" in obj and isinstance(obj["value"], list) and len(obj["value"]) >= 2:
        vals = obj["value"]
        for i in range(0, len(vals) - 1, 2):
            q, a = str(vals[i]).strip(), str(vals[i + 1]).strip()
            if q and a:
                pairs.append((q, a))
        return

    norm = {str(k).strip().lower(): v for k, v in obj.items()}
    q = str(
        norm.get("prompt") or norm.get("question") or norm.get("q")
        or norm.get("instruction") or norm.get("input") or norm.get("front")
        or norm.get("term") or norm.get("query") or ""
    ).strip()
    inp = str(norm.get("input") or "").strip()
    if norm.get("instruction") and inp and q != inp:
        q = f"{q} {inp}".strip()
    a = str(
        norm.get("response") or norm.get("answer") or norm.get("a")
        or norm.get("output") or norm.get("back") or norm.get("definition")
        or norm.get("completion") or norm.get("target") or norm.get("text") or ""
    ).strip()
    if q and a:
        pairs.append((q, a))
        aliases = norm.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError("aliases must be a list of questions")
        pairs.extend((alias, a) for alias in aliases)


def _open_text(path: Path):
    s = path.name.lower()
    if s.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8", errors="replace")
    if s.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace", newline="")


def read_pairs(path: Path):
    """Load JSONL/JSON/CSV/TSV/Markdown/Text/Parquet Q&A into a phrase_bank + training rows."""
    pairs = []
    name_low = path.name.lower()
    suf = path.suffix.lower()
    if suf in (".xz", ".gz"):
        suf = Path(path.stem).suffix.lower()

    if suf in (".csv", ".tsv"):
        delim = "\t" if suf == ".tsv" else ","
        with _open_text(path) as f:
            sample = f.read(2048)
            f.seek(0)
            has_hdr = csv.Sniffer().has_header(sample) if sample.strip() else False
            if has_hdr:
                for row in csv.DictReader(f, delimiter=delim):
                    _extract_obj_pairs(row, pairs)
            else:
                for row in csv.reader(f, delimiter=delim):
                    if len(row) >= 2 and row[0].strip() and row[1].strip():
                        pairs.append((row[0].strip(), row[1].strip()))
    elif suf == ".json":
        data = json.loads(_open_text(path).read())
        if isinstance(data, list):
            for obj in data:
                if isinstance(obj, dict):
                    _extract_obj_pairs(obj, pairs)
        elif isinstance(data, dict):
            seq = None
            for k in ("data", "pairs", "items", "examples", "rows"):
                if isinstance(data.get(k), list):
                    seq = data[k]
                    break
            if seq is not None:
                for obj in seq:
                    if isinstance(obj, dict):
                        _extract_obj_pairs(obj, pairs)
            else:
                for k, v in data.items():
                    if isinstance(v, str) and k.strip() and v.strip():
                        pairs.append((k.strip(), v.strip()))
    elif suf in (".md", ".txt"):
        lines = _open_text(path).read().splitlines()
        cur_q, cur_a = None, []
        for raw_ln in lines:
            ln = raw_ln.strip()
            if ln.startswith("Q:") or ln.startswith("q:"):
                if cur_q and cur_a:
                    pairs.append((cur_q, " ".join(cur_a)))
                cur_q, cur_a = ln[2:].strip(), []
            elif (ln.startswith("A:") or ln.startswith("a:")) and cur_q is not None:
                cur_a.append(ln[2:].strip())
            elif re.match(r"^#{1,4}\s+", ln):
                if cur_q and cur_a:
                    pairs.append((cur_q, " ".join(cur_a)))
                cur_q, cur_a = re.sub(r"^#{1,4}\s+", "", ln).strip(), []
            elif cur_q is not None and ln:
                cur_a.append(ln)
            elif not ln and cur_q and cur_a:
                pairs.append((cur_q, " ".join(cur_a)))
                cur_q, cur_a = None, []
            elif "::" in ln:
                q, a = ln.split("::", 1)
                if q.strip() and a.strip():
                    pairs.append((q.strip(), a.strip()))
            elif "=>" in ln:
                q, a = ln.split("=>", 1)
                if q.strip() and a.strip():
                    pairs.append((q.strip(), a.strip()))
            elif "\t" in ln:
                q, a = ln.split("\t", 1)
                if q.strip() and a.strip():
                    pairs.append((q.strip(), a.strip()))
        if cur_q and cur_a:
            pairs.append((cur_q, " ".join(cur_a)))
    elif suf == ".parquet":
        try:
            import pandas as pd
            df = pd.read_parquet(path)
            for rec in df.to_dict(orient="records"):
                _extract_obj_pairs(rec, pairs)
        except ImportError:
            try:
                import pyarrow.parquet as pq
                for rec in pq.read_table(path).to_pylist():
                    _extract_obj_pairs(rec, pairs)
            except ImportError as exc:
                raise RuntimeError("Parquet input requires 'pyarrow' or 'pandas'") from exc
    else:
        with _open_text(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    _extract_obj_pairs(obj, pairs)

    if not pairs:
        raise ValueError(f"No valid Q&A pairs found in {path}")

    return pairs


def parse_user_dataset(path: Path, max_cores: int = 800, title: str = ""):
    pairs = read_pairs(path)
    # Deduplicate responses into Cores (keeping <= 220 ASCII printable chars per core)
    ans_to_prompts = {}
    for q, a in pairs:
        clean_a = re.sub(r"\s+", " ", a).encode("ascii", errors="ignore").decode("ascii").strip()
        clean_q = re.sub(r"\s+", " ", q).encode("ascii", errors="ignore").decode("ascii").strip()
        if not clean_q or len(clean_a) < 3:
            continue
        if len(clean_a) > 220:
            cut = clean_a[:217].rfind(".")
            clean_a = clean_a[: cut + 1] if cut >= 80 else (clean_a[:217] + "...")
        ans_to_prompts.setdefault(clean_a, []).append(clean_q)

    items = sorted(ans_to_prompts.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:max_cores]

    openers = [
        {"id": "none", "tone": "none", "text": ""},
        {"id": "greet_hi", "tone": "greet", "text": "Hey!"},
        {"id": "note_1", "tone": "note", "text": "Quick answer:"},
        {"id": "comp_1", "tone": "compliment", "text": "Thanks! Here's what I've got:"},
        {"id": "ins_1", "tone": "insult", "text": "Nice try, still answering:"},
    ]
    closers = [
        {"id": "z_none", "text": ""},
    ]

    pack_label = title or path.stem
    cores = [
        {
            "id": "unk_1", "tag": "unk", "tones": ["unk"], "allow_openers": ["none", "compliment", "insult"],
            "allow_closer": False,
            "text": f"That isn't in my {pack_label} pack.",
        },
        {
            "id": "unk_topic", "tag": "unk_topic", "tones": ["unk"], "allow_openers": ["none", "compliment", "insult"],
            "allow_closer": False,
            "text": "No entry for '{TOPIC}' in this pack.",
        },
        {
            "id": "greet_core", "tag": "greet", "tones": ["greet"], "allow_openers": ["none", "greet"],
            "allow_closer": False,
            "text": f"Ready with {pack_label}! Ask me anything in this pack.",
        },
    ]

    rows = []
    # Add greetings
    for gq in ("hi", "hello", "hey", "hey there", "yo", "sup"):
        rows.append({"prompt": gq, "tone": "greet", "is_unknown": 0,
                     "opener_id": "none", "core_id": "greet_core", "closer_id": "z_none"})

    rng = random.Random(42)
    stop_w = {"what", "is", "the", "a", "an", "are", "how", "does", "do", "why", "explain", "define", "tell", "me", "about", "in", "of", "to", "for", "with"}
    for idx, (ans, qs) in enumerate(items):
        cid = f"c_{idx}"
        cores.append({
            "id": cid, "tag": "qa", "tones": ["qa"],
            "allow_openers": ["none", "note", "compliment", "insult"],
            "allow_closer": False, "text": ans,
        })
        for q in qs:
            rows.append({"prompt": q, "tone": "qa", "is_unknown": 0,
                         "opener_id": "none", "core_id": cid, "closer_id": "z_none"})
            # Synthesize lightweight paraphrases so sparse Q&A packs generalize cleanly
            kws = [w for w in re.findall(r"[a-z0-9']+", q.lower()) if w not in stop_w and len(w) >= 2]
            if kws:
                kw_s = " ".join(kws[:4])
                rows.append({"prompt": kw_s, "tone": "qa", "is_unknown": 0,
                             "opener_id": "none", "core_id": cid, "closer_id": "z_none"})
                rows.append({"prompt": f"what is {kw_s}", "tone": "qa", "is_unknown": 0,
                             "opener_id": "none", "core_id": cid, "closer_id": "z_none"})
                rows.append({"prompt": f"tell me about {kw_s}", "tone": "qa", "is_unknown": 0,
                             "opener_id": "none", "core_id": cid, "closer_id": "z_none"})
                rows.append({"prompt": f"explain {' '.join(kws[:3])}", "tone": "qa", "is_unknown": 0,
                             "opener_id": "note_1", "core_id": cid, "closer_id": "z_none"})
            if idx % 3 == 0:
                rows.append({"prompt": f"smart calculator, {q}", "tone": "qa", "is_unknown": 0,
                             "opener_id": "comp_1", "core_id": cid, "closer_id": "z_none"})
            elif idx % 3 == 1:
                rows.append({"prompt": f"dumb calc, {q}", "tone": "qa", "is_unknown": 0,
                             "opener_id": "ins_1", "core_id": cid, "closer_id": "z_none"})

    # Add out-of-domain unknown probes
    q_words = set()
    for q, _ in pairs:
        q_words.update(re.findall(r"[a-z0-9]+", q.lower()))
    n_unk = max(24, len(items))
    for i in range(n_unk):
        probe = OUT_OF_DOMAIN_PROBES[i % len(OUT_OF_DOMAIN_PROBES)]
        if i >= len(OUT_OF_DOMAIN_PROBES):
            probe = f"{probe} {rng.choice(['please', 'today', 'now', 'bro'])}"
        # Skip probe only if its content words overlap heavily with dataset
        pw = set(re.findall(r"[a-z0-9]+", probe)) - stop_w
        if len(pw & q_words) >= max(2, len(pw)):
            probe = f"xyzzy {i} random trivia"
        cid = "unk_topic" if extract_topic(probe) and (i % 2 == 0) else "unk_1"
        rows.append({"prompt": probe, "tone": "unk", "is_unknown": 1,
                     "opener_id": "none", "core_id": cid, "closer_id": "z_none"})

    bank = {"openers": openers, "cores": cores, "closers": closers}
    return bank, rows


def train_hypernet(bank: dict, rows: list, epochs: int = 65, h_dim: int = 24, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    m01_mask, m12_mask, o_by_id, z_by_id = build_compat_masks(bank)
    c_by_id = {c["id"]: i for i, c in enumerate(bank["cores"])}
    n0, n1, n2 = len(bank["openers"]), len(bank["cores"]), len(bank["closers"])

    rows = list(rows)
    fb_rng = random.Random(77)
    slow_cids = [i for i, c in enumerate(bank["cores"]) if c.get("tag") == "slow_1"]
    if slow_cids:
        scid = slow_cids[0]
        for p_slow in (
            "why are you so slow", "why are you slow", "you are so slow",
            "youre so slow", "you're so slow", "why u so slow", "why is this so slow",
        ):
            for _ in range(20):
                rows.append({"prompt": p_slow + fb_rng.choice(["", "?"]), "is_unknown": 0, "o": 0, "c": scid, "z": 0})

    unk_cids = [i for i, c in enumerate(bank["cores"]) if ("trivia_unknown" in c.get("tones", []) or "unk" in c.get("tag", "")) and "{TOPIC}" not in c["text"]]
    topic_cids = [i for i, c in enumerate(bank["cores"]) if "{TOPIC}" in c["text"]]
    if unk_cids:
        gibber_words = [
            "asdf", "qwerty", "pineapple", "banana", "penguin", "purple", "flamingo",
            "saxophone", "kazoo", "avocado", "giraffe", "broccoli", "zebra", "toaster",
            "waffle", "submarine", "tornado", "jellyfish", "noodle", "blarg", "zxcv",
        ]
        for _ in range(180):
            gp = " ".join(fb_rng.sample(gibber_words, fb_rng.randint(2, 4)))
            rows.append({"prompt": gp, "is_unknown": 1, "o": 0, "c": fb_rng.choice(unk_cids), "z": 0})
        if topic_cids:
            for r in list(rows):
                if r.get("is_unknown") == 1 and isinstance(r.get("c"), int) and "{TOPIC}" not in bank["cores"][r["c"]]["text"] and extract_topic(r["prompt"]) and fb_rng.random() < 0.16:
                    rows.append({"prompt": r["prompt"], "is_unknown": 1, "o": r.get("o", 0), "c": fb_rng.choice(topic_cids), "z": r.get("z", 0)})

    X_list, unk_y, o_y, c_y, z_y = [], [], [], [], []
    for r in rows:
        if "o" in r and isinstance(r["o"], int):
            oid = r["o"]
        else:
            oid = o_by_id.get(r.get("opener_id", "none"), 0)
        if "c" in r and isinstance(r["c"], int):
            cid = r["c"]
        else:
            cid = c_by_id.get(r.get("core_id"))
        if "z" in r and isinstance(r["z"], int):
            zid = r["z"]
        else:
            zid = z_by_id.get(r.get("closer_id", bank["closers"][0]["id"]), 0)
        if cid is None or not (0 <= oid < n0 and 0 <= cid < n1 and 0 <= zid < n2):
            continue
        if not m01_mask[oid, cid]:
            oid = 0
        if not m12_mask[cid, zid]:
            zid = 0
        X_list.append(featurize(r["prompt"]))
        unk_y.append(int(r.get("is_unknown", 0)))
        o_y.append(oid)
        c_y.append(cid)
        z_y.append(zid)

    X_np = np.stack(X_list)
    X_t = torch.from_numpy(X_np.astype(np.float32) / 120.0)
    unk_t = torch.tensor(unk_y, dtype=torch.float32)
    o_t = torch.tensor(o_y, dtype=torch.long)
    c_t = torch.tensor(c_y, dtype=torch.long)
    z_t = torch.tensor(z_y, dtype=torch.long)

    idx_all = np.arange(len(X_np))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx_all)
    n_val = max(1, min(600, len(idx_all) // 10))
    va_idx = torch.from_numpy(idx_all[:n_val])
    tr_idx = torch.from_numpy(idx_all[n_val:] if len(idx_all) > n_val else idx_all)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = HyperNet(n0, n1, n2, m01_mask, m12_mask, h_dim=h_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=1e-2)

    batch = min(128, max(24, len(tr_idx) // 16))
    X_d, unk_d, o_d, c_d, z_d = X_t.to(device), unk_t.to(device), o_t.to(device), c_t.to(device), z_t.to(device)

    for ep in range(1, epochs + 1):
        net.train()
        lr = 4e-4 + 0.5 * (3.5e-3 - 4e-4) * (1.0 + math.cos(math.pi * ep / epochs))
        for g in opt.param_groups:
            g["lr"] = lr
        perm = tr_idx[torch.randperm(len(tr_idx))].to(device)
        for s in range(0, len(perm), batch):
            b = perm[s:s + batch]
            ul, s0, s1, s2 = net(X_d[b], o_d[b], c_d[b])
            loss = (
                1.2 * F.binary_cross_entropy_with_logits(ul, unk_d[b])
                + 0.7 * F.cross_entropy(s0, o_d[b])
                + 1.0 * F.cross_entropy(s1, c_d[b])
                + 0.4 * F.cross_entropy(s2, z_d[b])
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

    net.eval().cpu()
    with torch.no_grad():
        vb = va_idx
        ul, s0, s1, _ = net(X_t[vb], o_t[vb], c_t[vb])
        unk_acc = float((((ul > 0).float()) == unk_t[vb]).float().mean())
        core_acc = float((s1.argmax(-1) == c_t[vb]).float().mean())
    print(f"  Trained HyperNet ({len(rows)} rows, {n1} cores, H={h_dim}): val unk_acc={unk_acc*100:.1f}% core_acc={core_acc*100:.1f}%")
    return quantize_hypernet(net, bank, m01_mask, m12_mask)


def quantize_hypernet(net: HyperNet, bank: dict, m01_mask: np.ndarray, m12_mask: np.ndarray) -> dict:
    h_dim = net.h_dim

    def quantize_linear(linear: nn.Linear, x_scale: float):
        w = linear.weight.detach().cpu().numpy()
        b = linear.bias.detach().cpu().numpy()
        s_w = max(float(np.abs(w).max()), 1e-6) / 127.0
        w_q = np.clip(np.round(w / s_w), -127, 127).astype(np.int8)
        b_q = np.round(b * (x_scale / s_w)).astype(np.int32)
        return w_q, b_q, x_scale / s_w

    w1_q, b1_q, sc1 = quantize_linear(net.fc1, 120.0)
    k1_mul = int(np.clip(round(127.0 * 512.0 / sc1), 1, 255))
    h_sc = (k1_mul / 512.0) * sc1

    wm_q, bm_q, scm = quantize_linear(net.w_mod, 120.0)
    km_mul = int(np.clip(round(64.0 * 512.0 / scm), 1, 255))

    w2_q, b2_q, sc2 = quantize_linear(net.fc2, h_sc)
    k2_mul = int(np.clip(round(h_sc * 512.0 / sc2), 1, 255))
    u_sc = h_sc

    wu_q, bu_q, scu = quantize_linear(net.unk_head, u_sc)
    eo_q, bo_q, sco = quantize_linear(net.e_open, u_sc)
    ec_q, bc_q, scc = quantize_linear(net.e_core, u_sc)
    ez_q, bz_q, scz = quantize_linear(net.e_close, u_sc)

    def mul_to_q6(sc):
        return int(np.clip(round(64.0 * 1024.0 / sc), 1, 255))

    m_u, m_o, m_c, m_z = mul_to_q6(scu), mul_to_q6(sco), mul_to_q6(scc), mul_to_q6(scz)

    t01_q = np.clip(np.round(net.t01.detach().cpu().numpy() * 64.0), -48, 48).astype(np.int8)
    t12_q = np.clip(np.round(net.t12.detach().cpu().numpy() * 64.0), -48, 48).astype(np.int8)

    def pack_compat(param_tensor, mask_arr):
        raw = param_tensor.detach().cpu().numpy() * 64.0
        q = np.clip(np.round(raw / 4.0), -64, 64).astype(np.int8)
        out = np.full_like(q, -128, dtype=np.int8)
        out[mask_arr] = q[mask_arr]
        return out

    m01_q = pack_compat(net.m01, m01_mask)
    m12_q = pack_compat(net.m12, m12_mask)
    exp_lut = np.clip(np.round(255.0 * np.exp(-np.arange(256, dtype=np.float64) / 32.0)), 0, 255).astype(np.uint8)
    is_unk_core = np.array(
        [1 if ("unk" in c.get("tag", "") or "trivia_unknown" in c.get("tones", [])) else 0 for c in bank["cores"]],
        dtype=np.uint8,
    )
    has_topic_core = np.array([1 if ("{TOPIC}" in c["text"]) else 0 for c in bank["cores"]], dtype=np.uint8)

    return {
        "bank": bank, "d_in": D_IN, "n_cue": N_CUE, "h_dim": h_dim,
        "w1_q": w1_q, "b1_q": b1_q, "k1_mul": k1_mul,
        "wm_q": wm_q, "bm_q": bm_q, "km_mul": km_mul,
        "w2_q": w2_q, "b2_q": b2_q, "k2_mul": k2_mul,
        "wu_q": wu_q, "bu_q": bu_q, "m_u": m_u,
        "eo_q": eo_q, "bo_q": bo_q, "m_o": m_o,
        "ec_q": ec_q, "bc_q": bc_q, "m_c": m_c,
        "ez_q": ez_q, "bz_q": bz_q, "m_z": m_z,
        "t01_q": t01_q, "t12_q": t12_q, "m01_q": m01_q, "m12_q": m12_q,
        "exp_lut": exp_lut, "is_unk_core": is_unk_core, "has_topic_core": has_topic_core,
    }


def serialize_stream(ckpt: dict, title: str, desc: str) -> bytes:
    bank = ckpt["bank"]
    n0 = len(bank["openers"])
    n1 = len(bank["cores"])
    n2 = len(bank["closers"])
    h_dim = int(ckpt.get("h_dim", ckpt["w1_q"].shape[0]))
    d_in = int(ckpt.get("d_in", D_IN))
    n_cue = int(ckpt.get("n_cue", N_CUE))

    exp_lut = bytes(np.asarray(ckpt["exp_lut"], dtype=np.uint8).tobytes())
    hdr = PACK_HDR_STRUCT.pack(
        title.encode("ascii", errors="replace")[:23].ljust(24, b"\0"),
        desc.encode("ascii", errors="replace")[:39].ljust(40, b"\0"),
        d_in, n_cue, h_dim, n0, n1, n2,
        int(ckpt["k1_mul"]), int(ckpt["km_mul"]), int(ckpt["k2_mul"]),
        int(ckpt["m_u"]), int(ckpt["m_o"]), int(ckpt["m_c"]), int(ckpt["m_z"]),
        int(np.asarray(ckpt["bu_q"]).reshape(-1)[0]),
        exp_lut,
    )

    chunks = [hdr]
    chunks.append(np.asarray(ckpt["is_unk_core"], dtype=np.uint8).tobytes())
    chunks.append(np.asarray(ckpt["has_topic_core"], dtype=np.uint8).tobytes())

    for key, dt in [
        ("w1_q", "<i1"), ("b1_q", "<i4"),
        ("wm_q", "<i1"), ("bm_q", "<i4"),
        ("w2_q", "<i1"), ("b2_q", "<i4"),
        ("wu_q", "<i1"),
        ("eo_q", "<i1"), ("bo_q", "<i4"),
        ("ec_q", "<i1"), ("bc_q", "<i4"),
        ("ez_q", "<i1"), ("bz_q", "<i4"),
        ("t01_q", "<i1"), ("t12_q", "<i1"),
        ("m01_q", "<i1"), ("m12_q", "<i1"),
    ]:
        chunks.append(np.asarray(ckpt[key], dtype=dt).tobytes())

    # String pool & offset tables
    pool = bytearray()
    for group_key in ("openers", "cores", "closers"):
        offs = [len(pool)]
        for entry in bank[group_key]:
            b = entry["text"].encode("ascii", errors="replace")
            pool.extend(b)
            offs.append(len(pool))
        chunks.append(np.asarray(offs, dtype="<u4").tobytes())
    chunks.append(bytes(pool))
    return b"".join(chunks)



# Keep normalization in sync with lib/knowledge.h.
QA_STOP = set("""a an the is are was were be do does did can could would should will
about of in on to for with tell me explain define give what how why who where when
which and or it this that please i hi hello hey yo sup hiya greetings""".split())
ASCII_MAP = str.maketrans(dict(zip("°±·½×̄ΣΩαδεθλμπσ⁻→√∞∩∪∫≅≈≠≤≥",
    "deg +/- * 1/2 * - sum ohm alpha delta epsilon theta lambda mu pi sigma - -> sqrt infinity intersect union integral ~= ~= != <= >=".split())))


def qa_ascii(text):
    return unicodedata.normalize("NFKD", " ".join(text.split()).translate(ASCII_MAP)).encode("ascii", "replace")


def canonical_question(question):
    words = qa_ascii(question).lower().rstrip(b"?.!").split()
    return b" ".join(w for w in words if w not in (b"the", b"an", b"a"))


def qa_key(question):
    words = re.findall(r"[a-z0-9]+|[+*/^=<>|\-]", qa_ascii(question).decode().lower())
    intent = next(({"how": 1, "why": 2, "when": 3, "where": 4}[w]
                   for w in words if w in ("how", "why", "when", "where")), 0)
    return intent, tuple(w[:23] for w in words if w not in QA_STOP)[:12]


def compress_answers(answers):
    # Each merge references earlier symbols only. A zero terminates each reply.
    pairs = bytearray(256)
    for symbol in range(128, 256):
        counts = Counter((a, b) for text in answers for a, b in zip(text, text[1:]))
        if not counts:
            break
        pair, count = counts.most_common(1)[0]
        if count < 3:
            break
        pairs[2 * (symbol - 128):2 * (symbol - 127)] = bytes(pair)
        answers = [text.replace(bytes(pair), bytes([symbol])) for text in answers]
    return pairs, answers


def compile_qa(pairs, title, desc, max_cores=65535, *, model=None):
    answers, rows, seen = {}, {}, set()
    for question, answer in pairs:
        text = qa_ascii(answer)
        if not text or len(text) > 383 or b"\0" in text:
            raise ValueError(f"Expected a 1..383 byte answer for {question!r}")
        key = qa_key(question)
        if not key[1]:
            raise ValueError(f"No searchable words in {question!r}")
        # Repeated source questions prefer the first (curated) reply.
        canonical = canonical_question(question)
        if canonical in seen:
            continue
        seen.add(canonical)
        cid = answers.setdefault(text, len(answers))
        rows[key, cid] = None
    if not answers or len(answers) > min(max_cores, 65535) or len(rows) > 65535:
        raise ValueError("Check answer and query counts against pack limits")
    freq = Counter(w for (_, terms), _ in rows for w in terms)
    vocab = {w: i for i, w in enumerate(sorted(freq), 1)}
    if len(vocab) > 65535:
        raise ValueError("Too many distinct terms")
    # Preserve v4 display metadata and n_core offset for pack discovery.
    header = struct.pack("<24s40sHHHH", qa_ascii(title)[:23], qa_ascii(desc)[:39],
                         len(vocab), len(rows), 0, len(answers))
    texts = list(answers)
    if model is not None:
        model.fit(pairs, answers, texts)
    table, compressed = compress_answers(texts)
    pool, offsets = bytearray(), []
    for text in compressed:
        offsets.append(len(pool).to_bytes(3, "little"))
        pool.extend(text + b"\0")
    index = bytearray()
    for w in vocab:
        weight = min(15, 1 + int(math.log2(len(rows) / freq[w])))
        index.extend(bytes([len(w), weight]) + w.encode())
    for (intent, terms), cid in rows:
        index.append(intent << 4 | len(terms))
        index.extend(offsets[cid])
        for w in terms:
            index.extend(vocab[w].to_bytes(2, "little"))
    stream = header + table + index + pool
    if model is not None:
        stream += model.encode(offsets) + struct.pack("<I", len(stream))
    return stream, len(answers)


def build_var_entry(name: str, payload: bytes, archived: bool = True) -> bytes:
    name_b = name.encode("ascii").ljust(8, b"\0")
    flag = 0x80 if archived else 0x00
    sz = len(payload) + 2
    return struct.pack("<HHB8sBBHH", 13, sz, 0x15, name_b, 0, flag, sz, len(payload)) + payload


def wrap_ti8x(entries: list[bytes], comment: str = "libaice LAIPv4 pack") -> bytes:
    body = b"".join(entries)
    hdr = b"**TI83F*\x1a\x0a\x00" + comment.encode("ascii", errors="replace")[:42].ljust(42, b"\0")
    chk = sum(body) & 0xFFFF
    return hdr + struct.pack("<H", len(body) & 0xFFFF) + body + struct.pack("<H", chk)


def pack_chain(stream: bytes, head_name: str, out_dir: Path,
                     enable_math: bool = False, max_part_bytes: int = 64000,
                     also_shards: bool = True, emit_8xg: bool = True, version: int = 4) -> tuple[Path | None, list[Path]]:
    head_name = valid_var_name(head_name)
    if max_part_bytes < 512 or max_part_bytes > 65000:
        raise ValueError("max_part_bytes must be in 512..65000")

    slices = [stream[i:i + max_part_bytes] for i in range(0, len(stream), max_part_bytes)]
    if not slices:
        slices = [b""]
    if len(slices) > 16:
        raise ValueError(f"Chain needs {len(slices)} AppVars (runtime LAIP_MAX_CHAIN=16, max ~1 MiB)")

    names = [shard_name(head_name, i) for i in range(len(slices))]
    if len(set(names)) != len(names):
        raise ValueError("Shard names collide. Choose a shorter head name.")
    raw_vars = [b""] * len(slices)

    # Build tail -> head so next_crc32 is exact
    next_name = ""
    next_crc = 0
    for i in range(len(slices) - 1, -1, -1):
        kind = 0 if i == 0 else 1
        flags = 1 if (i == 0 and enable_math) else 0
        lh = LINK_HDR_STRUCT.pack(
            b"LAIP", version, kind, i,
            next_name.encode("ascii").ljust(9, b"\0"),
            next_crc, len(slices[i]), flags,
        )
        raw = lh + slices[i]
        raw_vars[i] = raw
        next_name = names[i]
        next_crc = zlib.crc32(raw) & 0xFFFFFFFF

    out_dir.mkdir(parents=True, exist_ok=True)
    entries = [build_var_entry(names[i], raw_vars[i], archived=True) for i in range(len(slices))]
    xg_path = None
    # TI group data length is a uint16. Never wrap it for large chains.
    if emit_8xg and sum(map(len, entries)) > 65535:
        print(f"{head_name}: exceeds TI group limit, transfer all individual shards")
        emit_8xg, also_shards = False, True
    if emit_8xg:
        xg_path = out_dir / f"{head_name}.8xg"
        xg_path.write_bytes(wrap_ti8x(entries, comment=f"libaice pack {head_name}"))

    xv_paths = []
    if also_shards:
        sdir = out_dir if len(names) == 1 and not emit_8xg else (out_dir / "shards" / head_name)
        sdir.mkdir(parents=True, exist_ok=True)
        for i, nm in enumerate(names):
            xp = sdir / f"{nm}.8xv"
            xp.write_bytes(wrap_ti8x([entries[i]], comment=f"libaice shard {nm}"))
            xv_paths.append(xp)

    return xg_path, xv_paths


# Compatibility for existing scripts and notebooks.
pack_laip4_chain = pack_chain


def main():
    ap = argparse.ArgumentParser(description="Convert training data into chained TI-84+ CE LAIP v4/v5 AppVar packs (.8xg / .8xv)")
    ap.add_argument("--name", required=True, help="Head AppVar name (1-8 chars A-Z0-9, e.g. SNARK, BIO101)")
    ap.add_argument("--title", default="", help="Display title (<=23 chars)")
    ap.add_argument("--desc", default="", help="Short pack description (<=39 chars)")
    ap.add_argument("--out", default="training/out", help="Output directory (default: training/out)")
    ap.add_argument("--format", choices=["both", "8xg", "8xv"], default="both", help="Emit .8xg group, .8xv shards, or both")
    ap.add_argument("--ckpt", default="", help="Existing snark_matrix_ckpt.pt to export directly")
    ap.add_argument("--bank", default="", help="phrase_bank.json to train from")
    ap.add_argument("--data", default="", help="Training rows JSONL (used with --bank)")
    ap.add_argument("--input", default="", help="User Q&A (.jsonl/.json/.csv/.tsv/.md/.txt/.parquet) dataset")
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--h-dim", type=int, default=24)
    ap.add_argument("--max-cores", type=int, default=65535)
    ap.add_argument("--legacy", action="store_true", help="Train v4 Q&A instead of compiling v5")
    ap.add_argument("--max-part-bytes", type=int, default=64000, help="Split threshold per AppVar (default 64000)")
    ap.add_argument("--math", action="store_true", help="Enable built-in symbolic math solver for this pack")
    args = ap.parse_args()

    head_name = valid_var_name(args.name)
    title = (args.title or head_name)[:23]
    desc = (args.desc or f"Custom pack ({head_name})")[:39]

    compact = args.input and not args.legacy and not (args.ckpt or args.bank)
    if compact:
        stream, count = compile_qa(read_pairs(Path(args.input)), title, desc, args.max_cores)
    elif args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    elif args.bank:
        bank = json.loads(Path(args.bank).read_text())
        rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()] if args.data else []
        if not rows:
            raise SystemExit("--bank requires --data JSONL training rows")
        ckpt = train_hypernet(bank, rows, epochs=args.epochs, h_dim=args.h_dim)
    elif args.input:
        bank, rows = parse_user_dataset(Path(args.input), max_cores=args.max_cores, title=title)
        ckpt = train_hypernet(bank, rows, epochs=args.epochs, h_dim=args.h_dim)
    else:
        raise SystemExit("Specify one of --ckpt, --bank + --data, or --input")

    if not compact:
        stream = serialize_stream(ckpt, title=title, desc=desc)
        count = len(ckpt["bank"]["cores"])
    xg_path, xv_paths = pack_chain(
        stream, head_name=head_name, out_dir=Path(args.out),
        version=5 if compact else 4, enable_math=args.math, max_part_bytes=args.max_part_bytes,
        also_shards=(args.format in ("both", "8xv")),
        emit_8xg=(args.format in ("both", "8xg")),
    )
    out_msg = str(xg_path) if xg_path else ", ".join(str(p) for p in xv_paths)
    print(f"Packed {head_name}: {count} cores, {len(stream):,} B stream -> "
          f"{len(xv_paths) or 1} AppVar(s) -> {out_msg}")


if __name__ == "__main__":
    main()
