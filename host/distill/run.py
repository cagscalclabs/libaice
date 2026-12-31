"""Generate two-turn training conversations with the teacher model.

Stages, each resumable and stored as JSONL in host/distill/out/:
  subtopics  specific subtopics per subject topic
  messages   opening student messages per subtopic and style
  dialogues  reply, student follow-up, reply

Usage: .venv/bin/python -I host/distill/run.py MODEL_DIR [--pilot]
       [--out DIR] [--subjects LIST] [--batch N] [--pause SECONDS] [--memory-gb GB]

--batch, --pause and --memory-gb trade speed for a cooler, more usable Mac.
--out overrides the default host/distill/out/{full,pilot} directory.
--subjects restricts distillation to a comma-separated subset (e.g. math or core,science,ez80,blue,red).
"""
import json
from pathlib import Path
import random
import re
import sys
import time

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).parent))
from seeds import STYLES, SUBJECTS, system  # noqa: E402

def option(name, default, kind):
    return kind(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


PILOT = "--pilot" in sys.argv
OUT = Path(option("--out", str(Path(__file__).parent / "out" / ("pilot" if PILOT else "full")), str))
SUBJECT_FILTER = set(option("--subjects", "", str).split(",")) - {""}
SEED = 84
BATCH = option("--batch", 32, int)
PAUSE = option("--pause", 0.0, float)      # Idle seconds after each batch.
MEMORY_GB = option("--memory-gb", 0.0, float)
SUBTOPICS = 2 if PILOT else 8
PER_STYLE = 2 if PILOT else 3


class Teacher:
    def __init__(self, path):
        self.model, self.tok = load(path)
        self.tokens = 0
        self.start = time.time()

    def chat(self, conversations, temp, max_tokens):
        sampler = make_sampler(temp=temp, top_p=0.95)
        out = []
        for i in range(0, len(conversations), BATCH):
            prompts = [self.tok.apply_chat_template(c, add_generation_prompt=True)
                       for c in conversations[i:i+BATCH]]
            try:
                texts = batch_generate(self.model, self.tok, prompts, max_tokens=max_tokens,
                                       sampler=sampler).texts
            except Exception as error:      # Out of GPU memory and similar. Skip the batch.
                print(f"  batch failed: {error!r}", flush=True)
                mx.clear_cache()
                texts = [""] * len(prompts)
            self.tokens += sum(len(self.tok.encode(t)) for t in texts)
            out += [t.strip() for t in texts]
            if PAUSE:
                mx.clear_cache()
                time.sleep(PAUSE)
            rate = self.tokens / (time.time() - self.start)
            print(f"  {i+len(prompts)}/{len(conversations)} ({rate:.0f} tok/s)", flush=True)
        return out


def lines(text):
    """One item per line, without numbering, bullets or quotes."""
    items = []
    for line in text.splitlines():
        line = re.sub(r'^\s*(?:\d+[.)]|[-*•])\s*', "", line).strip().strip('"').strip()
        if 3 <= len(line) <= 150 and line.isascii():
            items.append(line)
    return items


def stage(name, jobs, run):
    """jobs: {key: payload}. run(list of payloads) -> list of results."""
    path = OUT / f"{name}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row["value"]
    todo = [k for k in jobs if k not in done]
    print(f"{name}: {len(done)} done, {len(todo)} to go", flush=True)
    with path.open("a") as f:
        for i in range(0, len(todo), BATCH*4):
            keys = todo[i:i+BATCH*4]
            for key, value in zip(keys, run([jobs[k] for k in keys])):
                if not value or (isinstance(value, list) and not all(value)):
                    continue        # Failed or empty generation. Retried next run.
                done[key] = value
                f.write(json.dumps(dict(key=key, value=value)) + "\n")
            f.flush()
    return done


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mx.random.seed(SEED)
    if MEMORY_GB:
        mx.set_memory_limit(int(MEMORY_GB * 2**30))
        mx.set_cache_limit(int(MEMORY_GB * 2**30) // 4)
    rng = random.Random(SEED)
    teacher = Teacher(sys.argv[1])

    if SUBJECT_FILTER:
        unknown = SUBJECT_FILTER - set(SUBJECTS)
        if unknown:
            raise SystemExit(f"Unknown --subjects: {sorted(unknown)}")
    jobs = {f"{s}|{t}": (s, t) for s, info in SUBJECTS.items()
            if not SUBJECT_FILTER or s in SUBJECT_FILTER
            for t in info["topics"][:1 if PILOT else None]}
    def ask_subtopics(batch):
        return teacher.chat([[{"role": "user", "content":
            f"List {SUBTOPICS} specific subtopics a student might ask about within \"{t.removeprefix('chat:')}\" in "
            f"{SUBJECTS[s]['name']}. One per line, a few words each, no numbering."}]
            for s, t in batch], 0.8, 200)
    subtopics = stage("subtopics", jobs, ask_subtopics)

    jobs = {}
    for key, text in subtopics.items():
        s, t = key.split("|")
        if SUBJECT_FILTER and s not in SUBJECT_FILTER:
            continue
        for sub in lines(text)[:SUBTOPICS]:
            kind = "chat" if t.startswith("chat:") else SUBJECTS[s]["kind"]
            for k, style in enumerate(STYLES[kind]):
                jobs[f"{s}|{t}|{sub}|{k}"] = (s, sub, style)
    def ask_messages(batch):
        who = {"edu": "a high school student", "dev": "a calculator programmer or hobbyist"}
        return teacher.chat([[{"role": "user", "content":
            f"Write {PER_STYLE} different messages that {who[SUBJECTS[s]['kind']]} might type into a "
            f"chatbot on their TI-84 Plus CE about \"{sub}\" ({SUBJECTS[s]['name']}). Style: {style}. "
            "Casual, mostly lowercase, 3 to 20 words, varied wording. One per line, no numbering."}]
            for s, sub, style in batch], 0.9, 60*PER_STYLE)
    messages = stage("messages", jobs, ask_messages)

    openers = []
    for key, text in messages.items():
        s, t, sub, _ = key.split("|", 3)
        if SUBJECT_FILTER and s not in SUBJECT_FILTER:
            continue
        openers += [(f"{key}|{i}", s, t, sub, m) for i, m in enumerate(lines(text)[:PER_STYLE])]
    rng.shuffle(openers)
    jobs = {k: (s, t, sub, m) for k, s, t, sub, m in openers}

    def ask_dialogues(batch):
        first = teacher.chat([[{"role": "system", "content": system(s, m, topic=t, subtopic=sub)},
                               {"role": "user", "content": m}]
                              for s, t, sub, m in batch], 0.6, 80)
        follow = teacher.chat([[{"role": "user", "content":
            f"Here is a chat between a user and a calculator assistant about {sub} ({t.removeprefix('chat:')}).\n"
            f"User: {m}\nAssistant: {r}\n"
            "Write only the user's next message: 2 to 15 words, casual, mostly lowercase. It may be a "
            "follow-up question, confusion, thanks, a new related question, or pushing for more."}]
            for (s, t, sub, m), r in zip(batch, first)], 0.9, 40)
        follow = [lines(f)[0] if lines(f) else "ok thanks" for f in follow]
        second = teacher.chat([[{"role": "system", "content": system(s, m + " " + f, topic=t, subtopic=sub)},
                                {"role": "user", "content": m},
                                {"role": "assistant", "content": r}, {"role": "user", "content": f}]
                               for (s, t, sub, m), r, f in zip(batch, first, follow)], 0.6, 80)
        return [[m, r, f, r2] for (s, t, sub, m), r, f, r2 in zip(batch, first, follow, second)]
    dialogues = stage("dialogues", jobs, ask_dialogues)
    print(f"{len(dialogues)} dialogues, {teacher.tokens} generated tokens this run")


if __name__ == "__main__":
    main()
