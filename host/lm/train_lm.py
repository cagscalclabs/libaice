"""Train the calculator language model on distilled dialogues.

Usage: .venv/bin/python -I host/lm/train_lm.py CORPUS_DIR [--steps N] [--hidden H]

Sequence format per dialogue: <user> text <bot> reply <end> <user> text <bot>
reply <end>. Loss covers reply tokens and <end> only. Educational replies
containing digits are dropped, and educational inputs have numbers replaced.
"""
import argparse
import json
import lzma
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
from model import Model  # noqa: E402
from seeds import SUBJECTS  # noqa: E402
from tokenizer import BOT, END, PAD, USER, Tokenizer, train  # noqa: E402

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
    return any(re.search(r"\d", t) or STEP.search(t) for t in replies)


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
    """(subject, edu, turns) per dialogue. Rows of directed.jsonl, when the
    folder has one, start with their directions: turns[0] is then a
    DIRECTIONS marker tuple, see encode. Either file may be .xz compressed."""
    with jsonl(Path(folder) / "dialogues.jsonl") as fh:
        for line in fh:
            yield from check(json.loads(line), subjects)
    directed = Path(folder) / "directed.jsonl"
    if has(directed):
        with jsonl(directed) as fh:
            for line in fh:
                row = json.loads(line)
                d, *turns = row["value"]
                for subject, edu, turns in check(dict(key=row["key"], value=turns), subjects):
                    yield subject, edu, [("directions", d)] + turns


def check(row, subjects):
    subject = row["key"].split("|")[0]
    if subjects and subject not in subjects:
        return
    turns = row["value"]
    edu = SUBJECTS.get(subject, CHAT)["kind"] == "edu"
    if leaks(edu, turns) or any(len(t) > 300 for t in turns):
        return
    yield subject, edu, turns


USER_WEIGHT = 0.3   # loss weight on user tokens; replies weigh 1


def encode(tok, edu, turns):
    """<user> text <bot> reply <end> per exchange. A leading ("directions", d)
    becomes <user> d <bot> <end> with no loss: input the model conditions on."""
    ids, mask = [], []
    if turns and isinstance(turns[0], tuple):
        part = [USER] + tok.encode(turns[0][1], raw_numbers=True) + [BOT, END]
        ids += part
        mask += [0] * len(part)
        turns = turns[1:]
    for i, text in enumerate(turns):
        if i % 2 == 0:
            part = [USER] + tok.encode(text, raw_numbers=not edu) + [BOT]
            ids += part
            mask += [0] + [USER_WEIGHT] * (len(part) - 1)
        else:
            part = tok.encode(text, raw_numbers=not edu) + [END]
            ids += part
            mask += [1] * len(part)
    return np.array(ids, np.int16), np.array(mask, np.float32)


def batches(rows, size, rng):
    rows = sorted(rows, key=lambda r: len(r[0]) + rng.random() * 40)
    starts = list(range(0, len(rows) - size + 1, size))
    rng.shuffle(starts)
    for i in starts:
        chunk = rows[i:i+size]
        T = max(len(r[0]) for r in chunk) + 1
        x = torch.full((size, T), PAD)
        m = torch.zeros((size, T))
        for j, (ids, mask) in enumerate(chunk):
            x[j, :len(ids)] = torch.from_numpy(ids.astype(np.int64))
            m[j, :len(mask)] = torch.from_numpy(mask)
        yield x, m


def loss_of(model, x, m, fast=False, replies_only=False):
    logits, _ = model(x[:, :-1], fast=fast)
    target, weight = x[:, 1:], m[:, 1:]
    if replies_only:
        weight = (weight == 1).float()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    return (loss * weight.reshape(-1)).sum() / weight.sum()


def sample(model, tok, prompt, edu, greedy=True, limit=60):
    with torch.no_grad():
        ids = [USER] + tok.encode(prompt, raw_numbers=not edu) + [BOT]
        logits, h = model(torch.tensor([ids]))
        out = []
        nxt = logits[0, -1]
        for _ in range(limit):
            for t in set(out[-24:]):
                nxt[t] -= 1.5           # repeat penalty, as the calculator decoder will
            t = int(nxt.argmax()) if greedy else int(torch.multinomial(F.softmax(nxt / 0.7, -1), 1))
            if t == END:
                break
            out.append(t)
            if model.attend:            # attention needs the whole sequence; fine for samples
                logits, _ = model(torch.tensor([ids + out]))
            else:
                logits, h = model(torch.tensor([[t]]), h)
            nxt = logits[0, -1].clone()
        return tok.decode(out)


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
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--exact", type=float, default=0.1,
                    help="fraction of steps, at the end, on the exact int8-state path")
    ap.add_argument("--float", action="store_true", help="no quantization, for comparison")
    ap.add_argument("--weights", choices=["ternary", "vq"], default="ternary")
    ap.add_argument("--resume", action="store_true", help="continue from --out if it holds a checkpoint")
    ap.add_argument("--attend", action="store_true", help="attention and copying over user turns")
    ap.add_argument("--layers", type=int, choices=[1, 2], default=1)
    ap.add_argument("--init", help="checkpoint to start from, all weights trainable (fine-tuning)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--base", help="checkpoint whose layer 1, embeddings and head are reused and frozen")
    ap.add_argument("--expert", type=int, choices=[64, 192], help="with --base: train a subject expert of this width")
    ap.add_argument("--user-weight", type=float, default=USER_WEIGHT)
    ap.add_argument("--out", default=str(HERE / "model.pt"))
    args = ap.parse_args()
    lm.QUANT = not args.float
    lm.WEIGHTS = args.weights
    USER_WEIGHT = args.user_weight
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    rng = random.Random(SEED)

    subjects = set(args.subjects.split(",")) if args.subjects else None
    data = []
    for spec in args.corpus:
        folder, _, times = spec.partition(":")
        data += list(dialogues(folder, subjects)) * int(times or 1)
    rng.shuffle(data)
    base = torch.load(args.base, weights_only=False) if args.base else None
    init = torch.load(args.init, weights_only=False) if args.init else None
    if base or init:
        tok = Tokenizer((base or init)["pieces"])
    elif args.tokenizer:
        tok = Tokenizer.load(args.tokenizer)
    else:
        texts = [t if isinstance(t, str) else t[1] for _, _, turns in data for t in turns]
        extra = [t if isinstance(t, str) else t[1] for folder in args.vocab_extra
                 for _, _, turns in dialogues(folder) for t in turns]
        # Subject text is a small share of the corpus; repeat it so its words
        # still earn vocabulary pieces.
        boost = max(1, len(texts) // max(1, 4 * len(extra)))
        tok = train(texts + extra * boost, args.vocab)
    tok.save(Path(args.out).with_suffix(".vocab.json"))
    rows = [encode(tok, edu, turns) for _, edu, turns in data]
    del data
    held = min(500, max(1, len(rows) // 20))
    test, rows = rows[:held], rows[held:]
    print(f"{len(rows)} training and {held} held-out dialogues, "
          f"{sum(len(r[0]) for r in rows)} training tokens, vocabulary {len(tok.pieces)}", flush=True)

    if base:
        args.attend = bool(base.get("attend"))
    model = Model(len(tok.pieces), hidden=args.hidden, layers=args.layers, attend=args.attend,
                  expert=args.expert or 0)
    if base:
        new = ("xw", "xp") if args.expert else ("ix2", "hh2", "mix")
        missing, unexpected = model.load_state_dict(base["state"], strict=False)
        assert not unexpected and all(k.startswith(new) for k in missing), (missing, unexpected)
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(new)
        if args.expert:
            # Starts as the language model exactly: the correction is 0.
            nn.init.zeros_(model.xp.weight)
    if init:
        model.load_state_dict(init["state"])
    print(f"{model.parameters_on_calculator()} calculator weights, "
          f"about {model.parameters_on_calculator() * 1.6 / 8 / 1024:.1f} KiB ternary", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=max(0.05, 3 / args.steps))
    step, start = 0, time.time()

    def held_out():
        with torch.no_grad():
            return sum(float(loss_of(model, x, m, True, True)) for x, m in
                       batches(test, min(args.batch, len(test)), random.Random(0))) / max(
                           1, len(test) // min(args.batch, len(test)))
    if base and not (args.resume and Path(args.out).exists()):
        print(f"step 0 (base model alone): held-out {held_out():.3f}", flush=True)
    if args.resume and Path(args.out).exists():
        ck = torch.load(args.out, weights_only=False)
        assert ck["pieces"] == tok.pieces, "resume with --tokenizer set to the run's vocab.json"
        model.load_state_dict(ck["state"])
        step = ck.get("step", 0)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
        else:   # older checkpoint without optimizer state: fast-forward the schedule
            for _ in range(step):
                sched.step()
        rng = random.Random(SEED + step)
        print(f"resumed at step {step}", flush=True)
    while step < args.steps:
        for x, m in batches(rows, args.batch, rng):
            fast = args.float or step < args.steps * (1 - args.exact)
            loss = loss_of(model, x, m, fast)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 250 == 0 or step == args.steps:
                val = held_out()
                print(f"step {step}: train {float(loss.detach()):.3f}, held-out {val:.3f} "
                      f"({time.time()-start:.0f} s)", flush=True)
            if step % 500 == 0:
                torch.save(dict(state=model.state_dict(), hidden=args.hidden, layers=args.layers, attend=args.attend, expert=args.expert or 0, quant=not args.float,
                                weights=args.weights, pieces=tok.pieces, step=step,
                                opt=opt.state_dict(), sched=sched.state_dict()), args.out)
            if step >= args.steps:
                break
    torch.save(dict(state=model.state_dict(), hidden=args.hidden, layers=args.layers, attend=args.attend, expert=args.expert or 0, quant=not args.float, weights=args.weights, pieces=tok.pieces), args.out)
    for subject, prompt in [("core", "hi there"), ("core", "how was your weekend?"),
                            ("core", "what is a sinkhole?"), ("core", "i feel really stressed about school"), ("science", "why does ice float"),
                            ("math", "just tell me the answer to 3x+4=19"),
                            ("math", "what is a function"), ("ez80", "what does djnz do"),
                            ("ez80", "my program crashes when it returns"),
                            ("blue", "is this game safe to run"), ("red", "how do i fuzz an appvar parser")]:
        edu = SUBJECTS.get(subject, CHAT)["kind"] == "edu"
        print(f"[{subject}] {prompt} -> {sample(model, tok, prompt, edu)}")


if __name__ == "__main__":
    main()
