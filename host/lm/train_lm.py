"""Train the calculator language model (or a same-vocab float teacher) on dialogues.

Usage: .venv/bin/python -I host/lm/train_lm.py CORPUS_DIR [--steps N] [--hidden H]

Sequence format per dialogue: <user> text <bot> reply <end> <user> text <bot>
reply <end>. Loss covers reply tokens and <end> (weight 1) plus optional
user-turn weight. Numbers stay as written, as on the calculator. Educational
replies that hand over the next step are dropped, so the experts learn to let
the student work it through.
"""
import argparse
import json
import lzma
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "distill"))
import model as lm  # noqa: E402
from model import FloatTeacher, Model, Ternary  # noqa: E402
from seeds import SUBJECTS  # noqa: E402
from tokenizer import BOT, END, NUM, PAD, USER, Tokenizer, train  # noqa: E402

SEED = 84
HERE = Path(__file__).parent


# An educational reply that tells the student which operation to do next gives
# away a step. The teacher sometimes does this despite its instructions.
STEP = re.compile(r"^\W*(?:first,?\s*|then,?\s*|next,?\s*)?(?:subtract|add|divide|multiply|move|plug|"
                  r"substitute|factor|expand|distribute|cancel|combine)\b|from both sides", re.I)


def leaks(edu, turns):
    if not edu:
        return False
    replies = turns[1::2]
    return any(STEP.search(t) for t in replies)


CHAT = {"kind": "chat"}   # the language pack corpus ("lang") and anything unlisted


def jsonl(path):
    """Open PATH, or PATH.xz (data/, host/data.py) when only that exists."""
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".xz").exists():
        return lzma.open(path.with_name(path.name + ".xz"), "rt")
    return open(path)


def has(path):
    path = Path(path)
    return path.exists() or path.with_name(path.name + ".xz").exists()


def dialogues(folder, subjects=None):
    """(group_key, subject, edu, turns) per dialogue. Rows of directed.jsonl and
    rag_dialogues.jsonl, when the folder has them, are loaded cleanly too."""
    folder = Path(folder)
    if folder.is_file():
        with jsonl(folder) as fh:
            for line in fh:
                yield from _parse_row(json.loads(line), subjects)
        return
    main_file = folder / "dialogues.jsonl"
    if has(main_file):
        with jsonl(main_file) as fh:
            for line in fh:
                yield from _parse_row(json.loads(line), subjects)
    directed = folder / "directed.jsonl"
    if has(directed):
        with jsonl(directed) as fh:
            for line in fh:
                row = json.loads(line)
                d, *turns = row["value"]
                for key, subject, edu, turns in check(dict(key=row["key"], value=turns), subjects):
                    yield key, subject, edu, [("directions", d)] + turns
    rag = folder / "rag_dialogues.jsonl"
    if has(rag):
        with jsonl(rag) as fh:
            for line in fh:
                yield from _parse_row(json.loads(line), subjects)


def _parse_row(row, subjects):
    """Accept plain turns, optional top-level 'fact'/'directions', or ['fact', txt] tuple items."""
    prefix = []
    if "directions" in row and row["directions"]:
        prefix.append(("directions", row["directions"]))
    if "fact" in row and row["fact"]:
        prefix.append(("fact", row["fact"]))
    turns = []
    for item in row["value"]:
        if isinstance(item, (list, tuple)) and len(item) == 2 and item[0] in ("directions", "fact"):
            prefix.append((item[0], item[1]))
        else:
            turns.append(item)
    for key, subject, edu, ok_turns in check(dict(key=row["key"], value=turns), subjects):
        yield key, subject, edu, prefix + ok_turns


def check(row, subjects):
    key = row["key"]
    subject = key.split("|")[0]
    if subjects and subject not in subjects:
        return
    turns = row["value"]
    edu = SUBJECTS.get(subject, CHAT)["kind"] == "edu"
    if leaks(edu, turns) or any(len(t) > 300 for t in turns):
        return
    yield key, subject, edu, turns


USER_WEIGHT = 0.3   # loss weight on user tokens; replies weigh 1


def encode(tok, edu, turns, user_weight=None):
    """<user> text <bot> reply <end> per exchange.
    Leading ("directions", d) -> <user> d <bot> <end> (no loss, NOT copyable).
    Leading ("fact", f) -> <user> f <bot> <end> (no loss, COPYABLE in T_MEM)."""
    uw = USER_WEIGHT if user_weight is None else user_weight
    ids, mask, copy_src = [], [], []
    i = 0
    while i < len(turns) and isinstance(turns[i], tuple):
        kind, text = turns[i]
        t_toks = tok.encode(text, raw_numbers=True)
        part = [USER] + t_toks + [BOT, END]
        ids += part
        mask += [0] * len(part)
        if kind == "fact":
            copy_src += [0] + [1] * len(t_toks) + [0, 0]
        else:
            copy_src += [0] * len(part)
        i += 1
    for j, text in enumerate(turns[i:]):
        if j % 2 == 0:
            u_toks = tok.encode(text, raw_numbers=True)
            part = [USER] + u_toks + [BOT]
            ids += part
            mask += [0] + [uw] * (len(part) - 1)
            copy_src += [0] + [1] * len(u_toks) + [0]
        else:
            part = tok.encode(text, raw_numbers=True) + [END]
            ids += part
            mask += [1] * len(part)
            copy_src += [0] * len(part)
    return np.array(ids, np.int16), np.array(mask, np.float32), np.array(copy_src, np.uint8)


def batches(rows, size, rng, max_tokens=0):
    """Length-bucketed batches with optional token-budget cap to reduce padding
    waste and stabilize per-step token counts."""
    ordered = sorted(rows, key=lambda r: len(r[0]) + rng.random() * 12)
    chunks, cur, cur_max = [], [], 0
    for r in ordered:
        rlen = len(r[0]) + 1
        new_max = max(cur_max, rlen)
        if cur and (len(cur) >= size or (max_tokens > 0 and (len(cur) + 1) * new_max > max_tokens)):
            chunks.append(cur)
            cur, cur_max = [r], rlen
        else:
            cur.append(r)
            cur_max = new_max
    if cur:
        chunks.append(cur)
    rng.shuffle(chunks)
    for chunk in chunks:
        T = max(len(r[0]) for r in chunk) + 1
        B = len(chunk)
        x = torch.full((B, T), PAD, dtype=torch.long)
        m = torch.zeros((B, T), dtype=torch.float32)
        cm = torch.zeros((B, T), dtype=torch.bool)
        for j, (ids, mask, copy_src) in enumerate(chunk):
            x[j, :len(ids)] = torch.from_numpy(ids.astype(np.int64))
            m[j, :len(mask)] = torch.from_numpy(mask)
            cm[j, :len(copy_src)] = torch.from_numpy(copy_src.astype(bool))
        yield x, m, cm


def loss_of(model, x, m, fast=False, replies_only=False, teacher=None, kl_alpha=0.0, kl_temp=2.0, copy_mask=None):
    if isinstance(model, Model):
        logits, _ = model(x[:, :-1], fast=fast, copy_mask=None if copy_mask is None else copy_mask[:, :-1])
    else:
        logits, _ = model(x[:, :-1], fast=fast)
    target, weight = x[:, 1:], m[:, 1:]
    if replies_only:
        weight = (weight == 1).float()
    w_sum = weight.sum().clamp(min=1.0)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    ce_loss = (ce * weight.reshape(-1)).sum() / w_sum
    if teacher is not None and kl_alpha > 0.0:
        with torch.no_grad():
            t_logits, _ = teacher(x[:, :-1], fast=True)
        T = kl_temp
        # Pointer-mixture models (attend=True) return log-probabilities, not raw logits:
        # dividing log-probs by T>1 and scaling by T^2 inflates tail noise and blows up KL.
        if isinstance(model, Model) and model.attend:
            kl = F.kl_div(
                F.log_softmax(logits, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="none",
            ).sum(-1)
        else:
            kl = F.kl_div(
                F.log_softmax(logits / T, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="none",
            ).sum(-1) * (T * T)
        kl_loss = (kl * weight).sum() / w_sum
        return (1.0 - kl_alpha) * ce_loss + kl_alpha * kl_loss
    return ce_loss


def sample(model, tok, prompt, edu=False, greedy=False, limit=60, temp=0.7, top_k=20,
           min_p=0.0, no_repeat_ngram=0, device="cpu"):
    """Sample a reply banning special control tokens, matching calculator decoding."""
    banned = (PAD, USER, BOT, NUM)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            ids = [USER] + tok.encode(prompt, raw_numbers=True) + [BOT]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, h = model(x, fast=False) if isinstance(model, Model) else model(x)
            out = []
            nxt = logits[0, -1].clone()
            for _ in range(limit):
                for b in banned:
                    nxt[b] = float("-inf")
                for t in set(out[-24:]):
                    nxt[t] -= 1.5           # repeat penalty, matching calculator decoder
                if no_repeat_ngram >= 2 and len(out) >= no_repeat_ngram - 1:
                    prefix = tuple(out[-(no_repeat_ngram - 1):])
                    for idx in range(len(out) - no_repeat_ngram + 1):
                        if tuple(out[idx:idx + no_repeat_ngram - 1]) == prefix:
                            nxt[out[idx + no_repeat_ngram - 1]] = float("-inf")
                if greedy or temp <= 0:
                    t = int(nxt.argmax())
                else:
                    scaled = nxt / temp
                    if top_k > 0 and top_k < scaled.numel():
                        v, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < v[-1], float("-inf"))
                    probs = F.softmax(scaled, -1)
                    if min_p > 0.0:
                        thresh = probs.max() * min_p
                        probs = probs.masked_fill(probs < thresh, 0.0)
                        probs = probs / probs.sum().clamp(min=1e-9)
                    t = int(torch.multinomial(probs, 1))
                if t == END:
                    break
                out.append(t)
                if isinstance(model, Model) and not model.attend:
                    logits, h = model(torch.tensor([[t]], dtype=torch.long, device=device), h, fast=False)
                else:
                    seq = torch.tensor([ids + out], dtype=torch.long, device=device)
                    logits, _ = model(seq, fast=False) if isinstance(model, Model) else model(seq)
                nxt = logits[0, -1].clone()
            return tok.decode(out)
    finally:
        if was_training:
            model.train()


def resolve_device(spec, prefer_mps):
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        return torch.device("cuda")
    if spec == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit("MPS requested but not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(model, lr, is_quant_student):
    if not is_quant_student:
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "embed" not in name and "pos" not in name:
                decay.append(p)
            else:
                no_decay.append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": 0.01})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=lr)

    # Ternary QAT: zero weight decay on ternary weight matrices (STE weights),
    # tiny wd=1e-4 only on embeddings/biases/scalars.
    ternary_ids = {id(m.weight) for m in model.modules() if isinstance(m, Ternary)}
    tern_params, other_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in ternary_ids:
            tern_params.append(p)
        else:
            other_params.append(p)
    groups = []
    if tern_params:
        groups.append({"params": tern_params, "weight_decay": 0.0})
    if other_params:
        groups.append({"params": other_params, "weight_decay": 1e-4})
    return torch.optim.AdamW(groups, lr=lr)


def build_scheduler(opt, total_steps, lr, min_lr, warmup_frac=0.05, last_epoch=-1):
    warmup = max(1, int(round(total_steps * warmup_frac)))
    min_ratio = min(1.0, max(0.0, min_lr / max(lr, 1e-12)))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        if total_steps <= warmup:
            return min_ratio
        progress = min(1.0, float(step - warmup) / float(total_steps - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda, last_epoch=last_epoch)


def load_teacher(path, expected_pieces, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("teacher"), f"{path} is not a FloatTeacher checkpoint"
    assert ck["pieces"] == expected_pieces, "teacher vocabulary does not match student vocabulary"
    teacher = FloatTeacher(**ck["config"]).to(device)
    teacher.load_state_dict(ck["state"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def main():
    global USER_WEIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", nargs="+", help="folders holding dialogues.jsonl; FOLDER:N repeats one N times")
    ap.add_argument("--subjects", help="comma list; keep only these subjects")
    ap.add_argument("--tokenizer", help="reuse this vocab.json instead of training one")
    ap.add_argument("--vocab-extra", nargs="*", default=[],
                    help="folders whose text the tokenizer must cover well (weighted up)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="token budget per batch (0 = batch * 128)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--exact", type=float, default=0.25,
                    help="fraction of steps, at the end, on the exact int8-state path")
    ap.add_argument("--float", action="store_true", help="no quantization, for comparison")
    ap.add_argument("--weights", choices=["ternary", "vq"], default="ternary")
    ap.add_argument("--resume", action="store_true", help="continue from --out if it holds a checkpoint")
    ap.add_argument("--attend", action="store_true", help="attention and copying over user turns (arch 2)")
    ap.add_argument("--attend-v2", action="store_true", help="ARCH_ATTN2 (arch 5): post-tanh + sliding-window self-attention")
    ap.add_argument("--layers", type=int, choices=[1, 2], default=1)
    ap.add_argument("--init", help="checkpoint to start from, all weights trainable (fine-tuning)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--base", help="checkpoint whose layer 1, embeddings and head are reused and frozen")
    ap.add_argument("--expert", type=int, choices=[64, 192], help="with --base: train a subject expert of this width")
    ap.add_argument("--user-weight", type=float, default=None,
                    help="loss weight on user tokens (default 0.05 with --attend, else 0.3)")
    ap.add_argument("--train-teacher", action="store_true", help="train a same-vocab FloatTeacher checkpoint")
    ap.add_argument("--teacher-kind", choices=["transformer", "gru"], default="transformer")
    ap.add_argument("--teacher-dim", type=int, default=256)
    ap.add_argument("--teacher-layers", type=int, default=4)
    ap.add_argument("--teacher-heads", type=int, default=4)
    ap.add_argument("--teacher", help="FloatTeacher checkpoint for same-vocab KL logit distillation")
    ap.add_argument("--kl-alpha", type=float, default=0.5, help="weight of KL distillation loss (0..1)")
    ap.add_argument("--kl-temp", type=float, default=2.0, help="temperature for KL distillation")
    ap.add_argument("--out", default=str(HERE / "model.pt"))
    args = ap.parse_args()

    lm.QUANT = not args.float
    lm.WEIGHTS = args.weights
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    rng = random.Random(SEED)

    base = torch.load(args.base, map_location="cpu", weights_only=False) if args.base else None
    init = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    if base:
        args.attend = bool(base.get("attend"))
        args.attend_v2 = bool(base.get("v2"))
    if args.attend_v2:
        args.attend = True
    if args.user_weight is None:
        USER_WEIGHT = 0.05 if args.attend else 0.3
    else:
        USER_WEIGHT = args.user_weight

    device = resolve_device(args.device, prefer_mps=(args.train_teacher or args.float))

    subjects = set(args.subjects.split(",")) if args.subjects else None
    # Group all rows by unique dialogue key BEFORE applying :N repetition so
    # repeated corpora and directed.jsonl never leak across train and held-out.
    grouped = {}
    for spec in args.corpus:
        folder, _, times_s = spec.partition(":")
        times = int(times_s or 1)
        for key, subject, edu, turns in dialogues(folder, subjects):
            grouped.setdefault(key, []).append((times, subject, edu, turns))

    if base or init:
        tok = Tokenizer((base or init)["pieces"])
    elif args.tokenizer:
        tok = Tokenizer.load(args.tokenizer)
    elif args.teacher:
        t_ck = torch.load(args.teacher, map_location="cpu", weights_only=False)
        tok = Tokenizer(t_ck["pieces"])
    else:
        texts = [t if isinstance(t, str) else t[1]
                 for items in grouped.values() for _, _, _, turns in items for t in turns]
        extra = [t if isinstance(t, str) else t[1] for folder in args.vocab_extra
                 for _, _, _, turns in dialogues(folder) for t in turns]
        boost = max(1, len(texts) // max(1, 4 * len(extra)))
        tok = train(texts + extra * boost, args.vocab)
    tok.save(Path(args.out).with_suffix(".vocab.json"))

    keys = sorted(grouped.keys())
    rng.shuffle(keys)
    held_groups = min(500, max(1, len(keys) // 20))
    test_keys = set(keys[:held_groups])
    train_keys = keys[held_groups:]
    assert not (test_keys & set(train_keys))

    test = [encode(tok, edu, turns, USER_WEIGHT)
            for k in sorted(test_keys) for _, _, edu, turns in grouped[k]]
    rows = []
    for k in train_keys:
        for times, _, edu, turns in grouped[k]:
            enc = encode(tok, edu, turns, USER_WEIGHT)
            rows.extend([enc] * times)
    del grouped
    print(f"{len(rows)} training ({len(train_keys)} unique) and {len(test)} held-out ({len(test_keys)} unique) dialogues, "
          f"{sum(len(r[0]) for r in rows)} training tokens, vocabulary {len(tok.pieces)}, device={device}, user_weight={USER_WEIGHT}",
          flush=True)

    teacher = load_teacher(args.teacher, tok.pieces, device) if (args.teacher and not args.train_teacher) else None

    if args.train_teacher:
        model = FloatTeacher(len(tok.pieces), kind=args.teacher_kind, d_model=args.teacher_dim,
                             layers=args.teacher_layers, heads=args.teacher_heads).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"FloatTeacher ({args.teacher_kind}, d={args.teacher_dim}, L={args.teacher_layers}): {n_params:,} params", flush=True)
    else:
        model = Model(len(tok.pieces), hidden=args.hidden, layers=args.layers, attend=args.attend,
                      expert=args.expert or 0, v2=args.attend_v2).to(device)
        if base:
            new = ("xw", "xp") if args.expert else ("ix2", "hh2", "mix")
            missing, unexpected = model.load_state_dict(base["state"], strict=False)
            assert not unexpected and all(k.startswith(new) for k in missing), (missing, unexpected)
            for name, p in model.named_parameters():
                p.requires_grad = name.startswith(new)
            if args.expert:
                # Small random init (not exact zero) lets gradients flow into xw from step 0.
                nn.init.normal_(model.xp.weight, std=1e-3)
                nn.init.zeros_(model.xp.bias)
        if init:
            model.load_state_dict(init["state"])
        print(f"{model.parameters_on_calculator()} calculator weights, "
              f"about {model.parameters_on_calculator() * 1.6 / 8 / 1024:.1f} KiB ternary", flush=True)

    is_quant_student = (not args.train_teacher) and (not args.float)
    opt = build_optimizer(model, args.lr, is_quant_student)
    step, start = 0, time.time()

    if args.resume and Path(args.out).exists():
        ck = torch.load(args.out, map_location="cpu", weights_only=False)
        assert ck["pieces"] == tok.pieces, "resume with --tokenizer set to the run's vocab.json"
        model.load_state_dict(ck["state"])
        step = ck.get("step", 0)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" not in ck:
            for g in opt.param_groups:
                g.setdefault("initial_lr", args.lr)
        sched = build_scheduler(opt, args.steps, args.lr, args.min_lr,
                                last_epoch=-1 if "sched" in ck else step - 1)
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        rng = random.Random(SEED + step)
        print(f"resumed at step {step}", flush=True)
    else:
        sched = build_scheduler(opt, args.steps, args.lr, args.min_lr)

    max_tokens = args.max_tokens if args.max_tokens > 0 else args.batch * 128

    def held_out():
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                bs = min(args.batch, len(test))
                tot_fast = tot_exact = n_b = 0.0
                for x, m, cm in batches(test, bs, random.Random(0), max_tokens=max_tokens):
                    x, m, cm = x.to(device), m.to(device), cm.to(device)
                    tot_fast += float(loss_of(model, x, m, True, True, copy_mask=cm))
                    if is_quant_student:
                        tot_exact += float(loss_of(model, x, m, False, True, copy_mask=cm))
                    n_b += 1
                n_b = max(1.0, n_b)
                if is_quant_student:
                    return tot_exact / n_b, tot_fast / n_b
                return tot_fast / n_b, tot_fast / n_b
        finally:
            if was_training:
                model.train()

    def save_ckpt(include_opt=True):
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if args.train_teacher:
            payload = dict(teacher=True, config=model.config(), state=cpu_state,
                           pieces=tok.pieces, step=step)
        else:
            payload = dict(state=cpu_state, hidden=args.hidden, layers=args.layers, attend=args.attend,
                           v2=args.attend_v2, expert=args.expert or 0, quant=not args.float,
                           weights=args.weights, pieces=tok.pieces, step=step)
        if include_opt:
            payload["opt"] = opt.state_dict()
            payload["sched"] = sched.state_dict()
        torch.save(payload, args.out)

    if base and not (args.resume and Path(args.out).exists()):
        val_ex, val_fa = held_out()
        print(f"step 0 (base model alone): held-out exact {val_ex:.3f} / fast {val_fa:.3f}", flush=True)

    while step < args.steps:
        for x, m, cm in batches(rows, args.batch, rng, max_tokens=max_tokens):
            x, m, cm = x.to(device), m.to(device), cm.to(device)
            fast = (not is_quant_student) or step < args.steps * (1 - args.exact)
            loss = loss_of(model, x, m, fast, teacher=teacher,
                           kl_alpha=args.kl_alpha if teacher is not None else 0.0,
                           kl_temp=args.kl_temp, copy_mask=cm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 250 == 0 or step == args.steps:
                val_ex, val_fa = held_out()
                cur_lr = opt.param_groups[0]["lr"]
                if is_quant_student:
                    print(f"step {step}: train {float(loss.detach()):.3f}, held-out exact {val_ex:.3f} / fast {val_fa:.3f}, "
                          f"lr {cur_lr:.2e} ({'fast' if fast else 'exact'}, {time.time()-start:.0f} s)", flush=True)
                else:
                    print(f"step {step}: train {float(loss.detach()):.3f}, held-out {val_ex:.3f}, "
                          f"lr {cur_lr:.2e} ({time.time()-start:.0f} s)", flush=True)
            if step % 500 == 0:
                save_ckpt(include_opt=True)
            if step >= args.steps:
                break
    save_ckpt(include_opt=False)
    for subject, prompt in [("core", "hi there"), ("core", "how was your weekend?"),
                            ("core", "what is a sinkhole?"), ("core", "i feel really stressed about school"),
                            ("science", "why does ice float"),
                            ("math", "just tell me the answer to 3x+4=19"),
                            ("math", "what is a function"), ("ez80", "what does djnz do"),
                            ("ez80", "my program crashes when it returns"),
                            ("blue", "is this game safe to run"), ("red", "how do i fuzz an appvar parser")]:
        edu = SUBJECTS.get(subject, CHAT)["kind"] == "edu"
        print(f"[{subject}] {prompt} -> {sample(model, tok, prompt, edu, device=device)}")


if __name__ == "__main__":
    main()
