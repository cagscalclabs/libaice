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
from seeds import SUBJECTS, system  # noqa: E402

# Kinds of directions the model is trained to follow. Each group holds 4-5
# paraphrases of one intent so the model generalizes beyond fixed wording.
# Every string is plain ASCII and at most 160 characters.
DIRECTION_GROUPS = [
    (
        "Explain each step in simple words.",
        "Walk me through it step by step in plain language.",
        "Break your explanation into simple, easy steps.",
        "Use simple everyday words for every step.",
    ),
    (
        "Keep every reply to one short sentence.",
        "Answer in a single brief sentence only.",
        "Reply using just one short sentence.",
        "Limit every answer to one concise sentence.",
    ),
    (
        "Define any new term you use.",
        "Always explain any vocabulary word you introduce.",
        "Briefly define unfamiliar terms as you use them.",
        "Whenever you mention a technical term, say what it means.",
    ),
    (
        "Quiz me: answer with a question that checks what I know.",
        "Test my understanding by replying with a quick quiz question.",
        "Coach me with questions that check what I already know.",
        "Ask me a short check-in question instead of just telling me.",
    ),
    (
        "Check my reasoning and say which part is weak, without fixing it for me.",
        "Point out the weak spot in my thinking, but do not solve it for me.",
        "Tell me where my reasoning breaks down without giving the fix.",
        "Critique my logic gently and let me correct it myself.",
    ),
    (
        "Rewrite your explanations more simply, as if for a younger student.",
        "Explain this like you are talking to a middle schooler.",
        "Keep your explanations super simple and beginner-friendly.",
        "Use very easy language, as if teaching a younger learner.",
    ),
    (
        "Give one example with every explanation.",
        "Include a short concrete example whenever you explain something.",
        "Back up every explanation with one quick example.",
        "Always pair your explanation with a simple example.",
    ),
    (
        "Be encouraging and patient. I get frustrated easily.",
        "Stay warm, patient, and supportive because I get stuck easily.",
        "Keep a kind and encouraging tone and take it slow with me.",
        "Be extra patient and reassuring while helping me.",
    ),
    (
        "Answer in a calm, formal tone.",
        "Use a polite, formal, and measured tone.",
        "Respond formally and calmly, like a textbook tutor.",
        "Keep your wording formal, clear, and composed.",
    ),
    (
        "Use an analogy whenever you explain something.",
        "Compare ideas to everyday things using a short analogy.",
        "Explain concepts with a relatable real-world analogy.",
        "Include a simple analogy every time you explain a concept.",
    ),
    (
        "Summarize what we discussed so far in your reply.",
        "Start or end with a quick recap of what we covered so far.",
        "Briefly sum up our conversation so far as part of your answer.",
        "Include a short summary of what we talked about so far.",
    ),
    (
        "Be brief and direct. No small talk.",
        "Get straight to the point with no filler or small talk.",
        "Keep replies short, direct, and strictly on topic.",
        "Skip the pleasantries and give a concise, direct reply.",
    ),
]

DEV_DIRECTION_GROUPS = [
    (
        "You are a security researcher for the TI-84 Plus CE. Be precise and name the risk first.",
        "Act as a TI-84 Plus CE security analyst: state the main risk first, then details.",
        "Lead with the security risk in precise technical terms for the TI-84 Plus CE.",
        "Respond like a CE security researcher and call out the risk up front.",
    ),
    (
        "You are an eZ80 assembly mentor. Mention registers and flags when they matter.",
        "Coach me like an eZ80 assembly mentor and note key registers or flags.",
        "Act as an eZ80 mentor: call out relevant registers and CPU flags clearly.",
        "Guide me on eZ80 assembly and highlight which registers or flags are affected.",
    ),
    (
        "Review like a careful code reviewer: list the problem, then the fix.",
        "Act as a strict code reviewer: name the bug first, then suggest the fix.",
        "Give code-review style feedback: state the issue clearly, then the fix.",
        "Review my issue concisely by stating the root cause first and the fix second.",
    ),
]

DIRECTIONS = [p for g in DIRECTION_GROUPS for p in g]
DEV_DIRECTIONS = [p for g in DEV_DIRECTION_GROUPS for p in g]


def main():
    import run  # lazy import: MLX runner is only needed when executing directed.py directly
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
        pool = DIRECTION_GROUPS + (DEV_DIRECTION_GROUPS if SUBJECTS[s]["kind"] == "dev" else [])
        for row in group[:per]:
            m, _, f, _ = row["value"]
            parts = row["key"].split("|")
            topic = parts[1] if len(parts) > 1 else ""
            subtopic = parts[2] if len(parts) > 2 else ""
            jobs[row["key"]] = (s, topic, subtopic, rng.choice(rng.choice(pool)), m, f)

    def directed(s, topic, subtopic, d, m):
        return system(s, m, topic=topic, subtopic=subtopic) + f"\nThe app gave you these directions for the whole chat: {d}"

    def ask(batch):
        first = teacher.chat([[{"role": "system", "content": directed(s, t, sub, d, m)}, {"role": "user", "content": m}]
                              for s, t, sub, d, m, f in batch], 0.6, 80)
        second = teacher.chat([[{"role": "system", "content": directed(s, t, sub, d, m + " " + f)},
                                {"role": "user", "content": m}, {"role": "assistant", "content": r},
                                {"role": "user", "content": f}]
                               for (s, t, sub, d, m, f), r in zip(batch, first)], 0.6, 80)
        return [[d, m, r, f, r2] for (s, t, sub, d, m, f), r, r2 in zip(batch, first, second)]
    done = run.stage("directed", jobs, ask)
    print(f"{len(done)} directed dialogues, {teacher.tokens} generated tokens this run")


if __name__ == "__main__":
    main()
