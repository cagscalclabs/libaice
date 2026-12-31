"""Build AILANG.8xv from a checkpoint plus the expected CE results for gentest.

Usage: .venv/bin/python -I host/lm/gen_expect.py CHECKPOINT
Writes gentest/obj/AILANG*.8xv, gentest/obj/expect.h and gentest/obj/autotest.json.
A subject expert checkpoint (train_lm.py --expert) also writes the subject
pack gentest/obj/AISUBJ.8xv, and the test opens it. The CE must reproduce every
reply byte and the hidden state after each reply exactly (host/lm/intref.py).
"""
from pathlib import Path
import json
import struct
import subprocess
import zlib
import sys

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
import intref  # noqa: E402

ROOT = Path(__file__).parents[2]
SEED = 0x5EED84
CAP = 512
PROMPTS = ["hi there", "what is a sinkhole?", "how was your weekend?",
           # Long turns push the attention memory past 128 user tokens.
           "i have been reading about volcanoes and earthquakes all week, and i still do not get why "
           "some mountains explode while others just leak lava slowly",
           "my friend says the moon makes the tides, my teacher says the sun matters too, and my "
           "brother says it is all about the wind. who is right?"]
# Directions: the subject pack carries its own in its header (applied by
# ai_Init); the language-only test sets some with ai_SetDirections.
SUBJECT_DIRECTIONS = "Explain each step in simple words."
CHAT_DIRECTIONS = "Be brief and direct. No small talk."
SUBJECT_PROMPTS = ["what is a function?", "why does ice float on water?",
                   "just tell me the answer to 3x+4=19",
                   "my notes say chlorophyll absorbs 2 colors of light and reflects green, so why "
                   "are plants green and not black? i do not get it",
                   "my teacher says 12 divided by 4 is 3, like repeated subtraction. how does that "
                   "work when it does not divide evenly, like 13 divided by 4?"]


MATH_TEST_PROMPTS = [
    "HOW MANY VARIABLES IN THE EQUATION 9x+7y",
    "how many variables in 3x + 4 = 19?",
    "what is the degree of 2x^3 - 5x + 7?",
    "solve 3x+4=19",
    "solve 5x - 2 = 2x + 10",
    "solve 2x + 1 = 4",
    "solve x^2 - 5x + 6 = 0",
    "solve x^2 + 1 = 0",
    "factor x^2 - 9",
    "derivative of 3x^2 + 5x - 7",
    "integral of 3x^2 + 4x",
    "what is (12 + 8) * 3 - 15?",
]


def convbin(name, data):
    out_dir = ROOT / "gentest" / "obj"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / f"{name}.bin"
    raw.write_bytes(data)
    # Archived: RAM-resident packs fill RAM and the test program fails to launch.
    subprocess.run(["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name, "-i", str(raw),
                    "-o", str(out_dir / f"{name}.8xv")], check=True, capture_output=True)


def c_string(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--ngram", help="optional raw SEC_NGRAM binary file to attach to AISUBJ")
    ap.add_argument("--facts", help="optional raw SEC_FACTS binary file to attach to AISUBJ")
    ap.add_argument("--math-test", action="store_true", help="test all symbolic math router handlers")
    args = ap.parse_args()
    ng = Path(args.ngram).read_bytes() if args.ngram else None
    fc = Path(args.facts).read_bytes() if args.facts else None
    m = intref.Model(torch.load(args.checkpoint, map_location="cpu", weights_only=False),
                     ngram_blob=ng, facts_blob=fc)
    parts = m.pack_parts("AILANG")
    data = parts["AILANG"]
    (ROOT / "gentest" / "obj").mkdir(parents=True, exist_ok=True)
    files = ["clibs.8xg", "libaice.8xv"]
    for pname, pbytes in parts.items():
        convbin(pname, pbytes)
        files.append(f"{pname}.8xv")
    lines, prompts_in = [], PROMPTS
    if m.expert:
        lang_crc = struct.unpack("<I", data[-4:])[0]
        sub = m.subject_pack("AISUBJ", lang_crc, (2, 3), "Math and science", directions=SUBJECT_DIRECTIONS)
        convbin("AISUBJ", sub)
        files.append("AISUBJ.8xv")
        # The same expert bound to some other language pack: must be refused.
        convbin("AIOTHER", m.subject_pack("AIOTHER", lang_crc ^ 1, (2, 3), "Wrong base",
                                          ngram=b"", facts=b""))
        files.append("AIOTHER.8xv")
        # Subject type must be 0 and the reserved header bytes zero (the old
        # signed type 1 and its capability flags are gone).
        for name, at in (("AITYPE1", 5), ("AIRSVD", 9)):
            bad = bytearray(m.subject_pack(name, lang_crc, (2, 3), "Math and science",
                                           ngram=b"", facts=b""))
            bad[at] = 1
            bad[-4:] = struct.pack("<I", zlib.crc32(bad[6:-4]))
            convbin(name, bytes(bad))
            files.append(f"{name}.8xv")
        lines.append('#define GEN_PACK "AISUBJ"')
        prompts_in = SUBJECT_PROMPTS
        extra = []
        if m.ngram_keys:
            extra.append(f"ngram={len(m.ngram_keys)} ({len(m.ngram_blob)}B)")
        if m.facts:
            extra.append(f"facts={len(m.facts)} ({len(m.facts_blob)}B)")
        ex_s = (", " + ", ".join(extra)) if extra else ""
        print(f"AISUBJ: {len(sub)} bytes, expert width {m.expert}{ex_s}")
    if args.math_test:
        prompts_in = MATH_TEST_PROMPTS
    test = json.loads((ROOT / "gentest" / "autotest.json").read_text())
    test["transfer_files"] = files + ["AIGEN.8xp"]
    (ROOT / "gentest" / "obj").mkdir(parents=True, exist_ok=True)
    (ROOT / "gentest" / "obj" / "autotest.json").write_text(json.dumps(test))
    h, state, steps, logits, mem = [0] * m.state_len, SEED, 0, 0, []
    d = SUBJECT_DIRECTIONS if m.expert else CHAT_DIRECTIONS
    h = m.directions(h, d, mem)
    steps += len(m.encode(d, True)) + 3
    if not m.expert:
        lines.append(f"#define GEN_DIRS {c_string(d)}")
    lines += [f"#define GEN_SEED {SEED}", f"#define GEN_CAP {CAP}",
              f"#define GEN_CASES {len(prompts_in)}", f"#define GEN_STATE_LEN {m.state_len}"]
    prompts, replies, states = [], [], []
    import math_tool
    for p in prompts_in:
        math_ans = math_tool.match_math(p)
        card = None if math_ans is not None else m.match_fact(p)
        text, out, h, state = m.reply(h, p, True, state, mem=mem, capacity=CAP)
        if math_ans is None:
            n_in = len(m.encode(p, True)) + 2
            steps += n_in + len(out) + 1
            if card is None:
                logits += min(len(out) + 1, m.max_reply)
        prompts.append(c_string(p))
        replies.append(c_string(text))
        states.append("{" + ",".join(str(v) for v in h) + "}")
        print(f"{p} -> {text}")
    lines += [f"#define GEN_STEPS {steps}", f"#define GEN_LOGITS {logits}",
              "static const char *const gen_prompts[] = {" + ",".join(prompts) + "};",
              "static const char *const gen_replies[] = {" + ",".join(replies) + "};",
              f"static const int8_t gen_states[][{m.state_len}] = {{" + ",".join(states) + "};"]
    out_dir = ROOT / "gentest" / "obj"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "expect.h").write_text("\n".join(lines) + "\n")
    arch = (intref.ARCH_WORD2 if m.layers == 2 else intref.ARCH_WORD1) if m.word_level else (
        intref.ARCH_ATTN2 if m.v2 else (intref.ARCH_ATTN if m.attend else intref.ARCH_GRU1))
    pinfo = ", ".join(f"{k}={len(v)}B" for k, v in parts.items())
    print(f"AILANG (arch {arch}): {pinfo}; {steps} steps, {logits} logit passes")


if __name__ == "__main__":
    main()
