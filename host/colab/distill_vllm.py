"""High-throughput vLLM teacher distillation for Google Colab (A100 / L4).

Generates clean, low-entropy, verified two-turn and directed conversations
for libaice using Qwen3-32B-AWQ (or Qwen3-14B-AWQ) with Apache-2.0 open weights.

Features:
  - Resumable per-stage JSONL checkpoints (safe for Google Drive mounts).
  - Hybrid thinking mode: enable_thinking=True on technical/tutoring replies
    (math, science, ez80, blue, red) so Qwen3 privately verifies facts before
    emitting a crisp 1-2 sentence plain-ASCII answer; thinking stripped cleanly.
  - Built-in Qwen3 self-verification filter for ez80 technical accuracy and
    math homework hint-first compliance.
  - Directed conversation generation using host/distill/directed.py's 60
    paraphrased directions.

Usage:
  python host/colab/distill_vllm.py \
      --model Qwen/Qwen3-32B-AWQ \
      --out /content/drive/MyDrive/libaice_stage5/v5_qwen3 \
      --batch 64
"""
import argparse
import gc
import json
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "host" / "distill"))
sys.path.insert(0, str(ROOT / "host" / "lm"))

from directed import DEV_DIRECTION_GROUPS, DIRECTION_GROUPS  # noqa: E402
from seeds import ALWAYS, NOTES, STYLES, SUBJECTS, relevant, system  # noqa: E402

SEED = 84
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
BAD_EZ80 = re.compile(
    r"\b(?:mvi|mov\s+[a-z]{1,2}\s*,|adc\s+channel|analog\s+to\s+digital|"
    r"1-?msec\s+mode|\.ez80\b|ld\s+sp\s*,\s*ix)",
    re.I,
)
ASCII_FOLD = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00d7": "*",
    "\u00f7": "/", "\u2264": "<=", "\u2265": ">=", "\u2260": "!=",
    "\u2026": "...", "\u00a0": " ",
})


def clean_reply(text):
    """Strip Qwen3 <think> blocks, fold common typography, enforce plain ASCII."""
    if not text:
        return ""
    if "<think>" in text:
        if "</think>" not in text:
            return ""  # truncated mid-thought; drop so caller retries
        text = THINK_RE.sub("", text)
    text = text.translate(ASCII_FOLD)
    text = " ".join(text.split()).strip()
    # Strip accidental surrounding quotes
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    if not text or len(text) > 300 or not text.isascii():
        return ""
    if "```" in text or text.startswith(("- ", "* ", "1. ")):
        return ""
    return text


def parse_lines(text):
    if "<think>" in text:
        if "</think>" not in text:
            return []
        text = THINK_RE.sub("", text)
    items = []
    for line in text.translate(ASCII_FOLD).splitlines():
        line = re.sub(r'^\s*(?:\d+[.)]|[-*•])\s*', "", line).strip().strip('"').strip()
        if 3 <= len(line) <= 150 and line.isascii():
            items.append(line)
    return items


class VLLMTeacher:
    def __init__(self, model_name, max_model_len=1536, gpu_util=0.90, quant=None):
        import torch
        from vllm import LLM

        kwargs = dict(
            model=model_name,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_util,
            dtype="half" if "awq" in model_name.lower() else "auto",
            trust_remote_code=True,
            enforce_eager=False,
        )
        if quant:
            kwargs["quantization"] = quant
        elif "awq" in model_name.lower():
            kwargs["quantization"] = "awq_marlin"
        print(f"Loading vLLM model {model_name} (GPU={torch.cuda.get_device_name(0)}, "
              f"VRAM={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)...",
              flush=True)
        try:
            self.llm = LLM(**kwargs)
        except Exception as e:
            if kwargs.get("quantization") == "awq_marlin":
                print(f"  awq_marlin fallback ({e}); retrying with default awq...", flush=True)
                kwargs["quantization"] = "awq"
                self.llm = LLM(**kwargs)
            else:
                raise
        self.tok = self.llm.get_tokenizer()
        self.tokens = 0
        self.start = time.time()

    def _format(self, messages, enable_thinking=False):
        try:
            return self.tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return self.tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def chat(self, conversations, temp=0.6, max_tokens=96, enable_thinking=False, batch=64):
        from vllm import SamplingParams

        # Thinking mode needs headroom for the private <think> scratchpad before the short reply.
        gen_max = max(max_tokens, 384) if enable_thinking else max_tokens
        params = SamplingParams(
            temperature=temp,
            top_p=0.95 if not enable_thinking else 0.9,
            max_tokens=gen_max,
        )
        out = []
        for i in range(0, len(conversations), batch):
            chunk = conversations[i:i + batch]
            prompts = [self._format(c, enable_thinking=enable_thinking) for c in chunk]
            outputs = self.llm.generate(prompts, params, use_tqdm=False)
            for o in outputs:
                txt = o.outputs[0].text
                self.tokens += len(o.outputs[0].token_ids)
                out.append(txt.strip())
            rate = self.tokens / max(0.1, time.time() - self.start)
            print(f"  {i + len(chunk)}/{len(conversations)} ({rate:.0f} tok/s)", flush=True)
        return out

    def close(self):
        import torch
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_stage(out_dir, name, jobs, fn, chunk_size):
    path = out_dir / f"{name}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done[row["key"]] = row["value"]
    todo = [k for k in jobs if k not in done]
    print(f"[{name}] {len(done)} done, {len(todo)} to go", flush=True)
    with path.open("a") as f:
        for i in range(0, len(todo), chunk_size):
            keys = todo[i:i + chunk_size]
            results = fn([jobs[k] for k in keys])
            written = 0
            for key, value in zip(keys, results):
                if not value or (isinstance(value, list) and not all(value)):
                    continue
                done[key] = value
                f.write(json.dumps({"key": key, "value": value}) + "\n")
                written += 1
            f.flush()
            print(f"  [{name}] flushed +{written} (total {len(done)}/{len(jobs)})", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=1536)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--subtopics", type=int, default=8)
    ap.add_argument("--per-style", type=int, default=3)
    ap.add_argument("--directed-per-subject", type=int, default=250)
    ap.add_argument("--no-think", action="store_true", help="disable Qwen3 thinking mode for maximum speed")
    ap.add_argument("--pilot", action="store_true", help="tiny smoke run")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    n_sub = 2 if args.pilot else args.subtopics
    per_style = 2 if args.pilot else args.per_style
    dir_per = 10 if args.pilot else args.directed_per_subject
    chunk = args.batch * 2

    teacher = VLLMTeacher(args.model, max_model_len=args.max_model_len, gpu_util=args.gpu_util)

    # 1. Subtopics
    sub_jobs = {
        f"{s}|{t}": (s, t)
        for s, info in SUBJECTS.items()
        for t in info["topics"][:1 if args.pilot else None]
    }
    def ask_subtopics(batch):
        raw = teacher.chat([[{
            "role": "user",
            "content": (
                f'List {n_sub} specific subtopics a student might ask about within '
                f'"{t.removeprefix("chat:")}" in {SUBJECTS[s]["name"]}. '
                "One per line, a few words each, plain ASCII, no numbering."
            ),
        }] for s, t in batch], temp=0.8, max_tokens=200, enable_thinking=False, batch=args.batch)
        return ["\n".join(parse_lines(r)[:n_sub]) for r in raw]
    subtopics = run_stage(out_dir, "subtopics", sub_jobs, ask_subtopics, chunk)

    # 2. Opening user messages
    msg_jobs = {}
    for key, text in subtopics.items():
        s, t = key.split("|", 1)
        for sub in parse_lines(text)[:n_sub]:
            kind = "chat" if t.startswith("chat:") else SUBJECTS[s]["kind"]
            for k, style in enumerate(STYLES[kind]):
                msg_jobs[f"{s}|{t}|{sub}|{k}"] = (s, sub, style)
    def ask_messages(batch):
        who = {"edu": "a high school or college student", "dev": "a calculator programmer or hobbyist"}
        raw = teacher.chat([[{
            "role": "user",
            "content": (
                f"Write {per_style} different messages that {who[SUBJECTS[s]['kind']]} might type "
                f'into a chatbot on their TI-84 Plus CE about "{sub}" ({SUBJECTS[s]["name"]}). '
                f"Style: {style}. Casual, mostly lowercase, 3 to 20 words, plain ASCII. "
                "One per line, no numbering."
            ),
        }] for s, sub, style in batch], temp=0.9, max_tokens=60 * per_style, enable_thinking=False, batch=args.batch)
        return ["\n".join(parse_lines(r)[:per_style]) for r in raw]
    messages = run_stage(out_dir, "messages", msg_jobs, ask_messages, chunk)

    # 3. Two-turn dialogues (split into chat vs technical so thinking mode applies where it helps most)
    openers = []
    for key, text in messages.items():
        s, t, sub, style_idx = key.split("|", 3)
        for i, m in enumerate(parse_lines(text)[:per_style]):
            openers.append((f"{key}|{i}", s, t, sub, int(style_idx), m))
    rng.shuffle(openers)

    def make_dialogues(batch, use_think):
        first_raw = teacher.chat([[
            {"role": "system", "content": system(s, m, topic=t, subtopic=sub)},
            {"role": "user", "content": m},
        ] for s, t, sub, _, m in batch], temp=0.6, max_tokens=96, enable_thinking=use_think, batch=args.batch)
        first = [clean_reply(r) for r in first_raw]

        follow_raw = teacher.chat([[{
            "role": "user",
            "content": (
                f"Here is a chat between a user and a calculator assistant about {sub} "
                f"({t.removeprefix('chat:')}).\nUser: {m}\nAssistant: {r or 'Can you tell me more?'}\n"
                "Write only the user's next message: 2 to 15 words, casual, mostly lowercase, plain ASCII. "
                "It may be a follow-up question, confusion, thanks, a related question, or pushing for more."
            ),
        }] for (s, t, sub, _, m), r in zip(batch, first)],
            temp=0.9, max_tokens=48, enable_thinking=False, batch=args.batch)
        follow = [parse_lines(f)[0] if parse_lines(f) else "ok thanks, can you explain a bit more?" for f in follow_raw]

        second_raw = teacher.chat([[
            {"role": "system", "content": system(s, m + " " + f, topic=t, subtopic=sub)},
            {"role": "user", "content": m},
            {"role": "assistant", "content": r or "What part would you like to look at first?"},
            {"role": "user", "content": f},
        ] for (s, t, sub, _, m), r, f in zip(batch, first, follow)],
            temp=0.6, max_tokens=96, enable_thinking=use_think, batch=args.batch)
        second = [clean_reply(r2) for r2 in second_raw]
        return [[m, r, f, r2] if (r and r2) else [] for (_, _, _, _, m), r, f, r2 in zip(batch, first, follow, second)]

    chat_jobs = {k: (s, t, sub, si, m) for k, s, t, sub, si, m in openers if s == "core"}
    tech_jobs = {k: (s, t, sub, si, m) for k, s, t, sub, si, m in openers if s != "core"}

    print("\n=== Generating core dialogues (fast non-thinking) ===", flush=True)
    run_stage(out_dir, "dialogues", chat_jobs, lambda b: make_dialogues(b, False), chunk)

    print("\n=== Generating technical/tutoring dialogues (Qwen3 thinking verified) ===", flush=True)
    dialogues = run_stage(out_dir, "dialogues", tech_jobs, lambda b: make_dialogues(b, not args.no_think), chunk)

    # 4. Self-verification filter on ez80 & math homework rows
    print("\n=== Running Qwen3 self-verification pass on ez80 & math homework ===", flush=True)
    verify_jobs = {}
    for k, turns in dialogues.items():
        parts = k.split("|")
        s = parts[0]
        style_idx = int(parts[3]) if len(parts) >= 4 and parts[3].isdigit() else -1
        if s == "ez80":
            if BAD_EZ80.search(" ".join(turns)):
                continue
            verify_jobs[k] = ("ez80", turns)
        elif s == "math" and style_idx in (1, 2, 5):
            verify_jobs[k] = ("math_hw", turns)

    def verify_batch(batch):
        convs = []
        for kind, turns in batch:
            convo_txt = f"User: {turns[0]}\nAssistant: {turns[1]}\nUser: {turns[2]}\nAssistant: {turns[3]}"
            if kind == "ez80":
                notes = ALWAYS["ez80"] + "\n" + relevant("ez80", turns[0] + " " + turns[2], count=5)
                prompt = (
                    "Check this TI-84 Plus CE eZ80 ADL assembly assistant dialogue for technical accuracy.\n"
                    f"Reference notes:\n{notes}\n\nDialogue:\n{convo_txt}\n\n"
                    "Reply with ONLY 'PASS' if the assistant's technical claims are accurate for eZ80 ADL mode "
                    "on the TI-84 Plus CE, or 'FAIL' if it invents opcodes, wrong flags, wrong addresses, or wrong ABI rules."
                )
            else:
                prompt = (
                    "Check whether this math tutor dialogue respects the hint-first rule.\n"
                    f"Dialogue:\n{convo_txt}\n\n"
                    "Reply with ONLY 'PASS' if the assistant guides the student without handing over the final "
                    "numerical/symbolic answer to a specific homework problem, or 'FAIL' if it solves the problem for them."
                )
            convs.append([{"role": "user", "content": prompt}])
        raw = teacher.chat(convs, temp=0.0, max_tokens=16, enable_thinking=False, batch=args.batch)
        return ["PASS" if "PASS" in r.upper() and "FAIL" not in r.upper() else "FAIL" for r in raw]

    verdicts = run_stage(out_dir, "verdicts", verify_jobs, verify_batch, chunk * 2)

    # Write clean filtered verified_dialogues.jsonl
    kept = dropped = 0
    vpath = out_dir / "verified_dialogues.jsonl"
    with vpath.open("w") as f:
        for k, turns in dialogues.items():
            s = k.split("|")[0]
            if s == "ez80" and BAD_EZ80.search(" ".join(turns)):
                dropped += 1
                continue
            if k in verdicts and verdicts[k] != "PASS":
                dropped += 1
                continue
            f.write(json.dumps({"key": k, "value": turns}) + "\n")
            kept += 1
    print(f"[verified_dialogues] kept={kept}, dropped={dropped} -> {vpath}", flush=True)

    # 5. Directed dialogues (60 paraphrased directions)
    print("\n=== Generating directed dialogues ===", flush=True)
    by_subj = {}
    for line in vpath.read_text().splitlines():
        row = json.loads(line)
        by_subj.setdefault(row["key"].split("|")[0], []).append(row)
    dir_jobs = {}
    for s, group in sorted(by_subj.items()):
        rng.shuffle(group)
        groups = DIRECTION_GROUPS + (DEV_DIRECTION_GROUPS if SUBJECTS[s]["kind"] == "dev" else [])
        for row in group[:dir_per]:
            m, _, f, _ = row["value"]
            parts = row["key"].split("|")
            t = parts[1] if len(parts) > 1 else ""
            sub = parts[2] if len(parts) > 2 else ""
            d = rng.choice(rng.choice(groups))
            dir_jobs[row["key"]] = (s, t, sub, d, m, f)

    def ask_directed(batch):
        def sys_d(s, t, sub, d, txt):
            return system(s, txt, topic=t, subtopic=sub) + f"\nThe app gave you these directions for the whole chat: {d}"
        first_raw = teacher.chat([[
            {"role": "system", "content": sys_d(s, t, sub, d, m)},
            {"role": "user", "content": m},
        ] for s, t, sub, d, m, _ in batch], temp=0.6, max_tokens=96, enable_thinking=False, batch=args.batch)
        first = [clean_reply(r) for r in first_raw]
        second_raw = teacher.chat([[
            {"role": "system", "content": sys_d(s, t, sub, d, m + " " + f)},
            {"role": "user", "content": m},
            {"role": "assistant", "content": r or "Let's look at this step by step."},
            {"role": "user", "content": f},
        ] for (s, t, sub, d, m, f), r in zip(batch, first)],
            temp=0.6, max_tokens=96, enable_thinking=False, batch=args.batch)
        second = [clean_reply(r2) for r2 in second_raw]
        return [[d, m, r, f, r2] if (r and r2) else [] for (_, _, _, d, m, f), r, r2 in zip(batch, first, second)]

    run_stage(out_dir, "directed", dir_jobs, ask_directed, chunk)

    # Mirror verified_dialogues.jsonl as final dialogues_clean.jsonl for train_lm.py
    print(f"\nDONE! Total generated tokens: {teacher.tokens:,} in {(time.time() - teacher.start) / 60:.1f} min",
          flush=True)
    teacher.close()


if __name__ == "__main__":
    main()
