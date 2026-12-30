"""Directed conversations: the same openers with a directions turn first.

Usage: .venv/bin/python -I host/distill/directed.py MODEL_DIR [--per N]
       [--batch N] [--pause SECONDS] [--memory-gb GB]

Reads host/distill/out/full/dialogues.jsonl and writes directed.jsonl there:
per dialogue key, [directions, message, reply, follow-up, reply] where both
replies follow the directions (and the subject's own system prompt, so the
hint-only rules still hold). Resumable, like run.py. The language model
sees the directions as a first user turn with an empty reply:
<user> directions <bot> <end> (API.md, Directions).
"""
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).parent))
import run  # noqa: E402  (its --batch, --pause, --memory-gb options apply)
from seeds import SUBJECTS, system  # noqa: E402

# Kinds of directions the model is trained to follow. At most 160 characters.
DIRECTIONS = [
    "Explain each step in simple words.",
    "Keep every reply to one short sentence.",
    "Define any new term you use.",
    "Quiz me: answer with a question that checks what I know.",
    "Check my reasoning and say which part is weak, without fixing it for me.",
    "Rewrite your explanations more simply, as if for a younger student.",
    "Give one example with every explanation.",
    "Be encouraging and patient. I get frustrated easily.",
    "Answer in a calm, formal tone.",
    "Use an analogy whenever you explain something.",
    "Summarize what we discussed so far in your reply.",
    "Be brief and direct. No small talk.",
]
DEV_DIRECTIONS = [
    "You are a security researcher for the TI-84 Plus CE. Be precise and name the risk first.",
    "You are an eZ80 assembly mentor. Mention registers and flags when they matter.",
    "Review like a careful code reviewer: list the problem, then the fix.",
]


def main():
    per = run.option("--per", 400, int)
    teacher = run.Teacher(sys.argv[1])
    rng = random.Random(84)
    rows = [json.loads(l) for l in (run.OUT / "dialogues.jsonl").read_text().splitlines()]
    by_subject = {}
    for row in rows:
        by_subject.setdefault(row["key"].split("|")[0], []).append(row)
    jobs = {}
    for s, group in sorted(by_subject.items()):
        rng.shuffle(group)
        pool = DIRECTIONS + (DEV_DIRECTIONS if SUBJECTS[s]["kind"] == "dev" else [])
        for row in group[:per]:
            m, _, f, _ = row["value"]
            jobs[row["key"]] = (s, rng.choice(pool), m, f)

    def directed(s, d, m):
        return system(s, m) + f"\nThe app gave you these directions for the whole chat: {d}"

    def ask(batch):
        first = teacher.chat([[{"role": "system", "content": directed(s, d, m)}, {"role": "user", "content": m}]
                              for s, d, m, f in batch], 0.6, 80)
        second = teacher.chat([[{"role": "system", "content": directed(s, d, m + " " + f)},
                                {"role": "user", "content": m}, {"role": "assistant", "content": r},
                                {"role": "user", "content": f}]
                               for (s, d, m, f), r in zip(batch, first)], 0.6, 80)
        return [[d, m, r, f, r2] for (s, d, m, f), r, r2 in zip(batch, first, second)]
    done = run.stage("directed", jobs, ask)
    print(f"{len(done)} directed dialogues, {teacher.tokens} generated tokens this run")


if __name__ == "__main__":
    main()
