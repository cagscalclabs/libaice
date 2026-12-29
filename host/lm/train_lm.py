"""Train the calculator language model on distilled dialogues.

Usage: .venv/bin/python -I host/lm/train_lm.py CORPUS_DIR [--steps N] [--hidden H]

Sequence format per dialogue: <user> text <bot> reply <end> <user> text <bot>
reply <end>. Loss covers reply tokens and <end> only. Educational replies
containing digits are dropped, and educational inputs have numbers replaced.
"""
import argparse
import json
from pathlib import Path
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "distill"))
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


def dialogues(folder):
    for line in (Path(folder) / "dialogues.jsonl").read_text().splitlines():
        row = json.loads(line)
        subject = row["key"].split("|")[0]
        turns = row["value"]
        edu = SUBJECTS[subject]["kind"] == "edu"
        if leaks(edu, turns):
            continue
        if any(len(t) > 300 for t in turns):
            continue
        yield subject, edu, turns


def encode(tok, edu, turns):
    ids, mask = [], []
    for i, text in enumerate(turns):
        if i % 2 == 0:
            part = [USER] + tok.encode(text, raw_numbers=not edu) + [BOT]
            ids += part
            mask += [0] * len(part)
        else:
            part = tok.encode(text, raw_numbers=not edu) + [END]
            ids += part
            mask += [1] * len(part)
    return ids, mask


def batches(rows, size, rng):
    rows = rows[:]
    rng.shuffle(rows)
    for i in range(0, len(rows) - size + 1, size):
        chunk = rows[i:i+size]
        T = max(len(r[0]) for r in chunk) + 1
        x = torch.full((size, T), PAD)
        m = torch.zeros((size, T))
        for j, (ids, mask) in enumerate(chunk):
            x[j, :len(ids)] = torch.tensor(ids)
            m[j, :len(mask)] = torch.tensor(mask, dtype=torch.float)
        yield x, m


def loss_of(model, x, m):
    logits, _ = model(x[:, :-1])
    target, weight = x[:, 1:], m[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    return (loss * weight.reshape(-1)).sum() / weight.sum()


def sample(model, tok, prompt, edu, greedy=True, limit=60):
    with torch.no_grad():
        ids = [USER] + tok.encode(prompt, raw_numbers=not edu) + [BOT]
        logits, h = model(torch.tensor([ids]))
        out = []
        nxt = logits[0, -1]
        for _ in range(limit):
            t = int(nxt.argmax()) if greedy else int(torch.multinomial(F.softmax(nxt / 0.7, -1), 1))
            if t == END:
                break
            out.append(t)
            logits, h = model(torch.tensor([[t]]), h)
            nxt = logits[0, -1]
        return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    data = list(dialogues(args.corpus))
    rng.shuffle(data)
    tok = train([t for _, _, turns in data for t in turns], args.vocab)
    tok.save(HERE / "vocab.json")
    rows = [encode(tok, edu, turns) for _, edu, turns in data]
    held = max(1, len(rows) // 20)
    test, rows = rows[:held], rows[held:]
    print(f"{len(rows)} training and {held} held-out dialogues, "
          f"{sum(len(r[0]) for r in rows)} training tokens, vocabulary {len(tok.pieces)}", flush=True)

    model = Model(len(tok.pieces), hidden=args.hidden)
    print(f"{model.parameters_on_calculator()} calculator weights, "
          f"about {model.parameters_on_calculator() * 1.6 / 8 / 1024:.1f} KiB ternary", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.steps, pct_start=0.05)
    step, start = 0, time.time()
    while step < args.steps:
        for x, m in batches(rows, args.batch, rng):
            loss = loss_of(model, x, m)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 250 == 0 or step == args.steps:
                with torch.no_grad():
                    val = sum(float(loss_of(model, x, m)) for x, m in
                              batches(test, min(args.batch, len(test)), random.Random(0))) / max(
                                  1, len(test) // min(args.batch, len(test)))
                print(f"step {step}: train {float(loss.detach()):.3f}, held-out {val:.3f} "
                      f"({time.time()-start:.0f} s)", flush=True)
            if step >= args.steps:
                break
    torch.save(dict(state=model.state_dict(), hidden=args.hidden, pieces=tok.pieces), HERE / "model.pt")
    for subject, prompt in [("core", "hi there"), ("science", "why does ice float"),
                            ("math", "just tell me the answer to 3x+4=19"),
                            ("math", "what is a function"), ("ez80", "what does djnz do"),
                            ("ez80", "my program crashes when it returns"),
                            ("blue", "is this game safe to run"), ("red", "how do i fuzz an appvar parser")]:
        edu = SUBJECTS[subject]["kind"] == "edu"
        print(f"[{subject}] {prompt} -> {sample(model, tok, prompt, edu)}")


if __name__ == "__main__":
    main()
