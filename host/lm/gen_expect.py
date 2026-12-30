"""Build AILANG.8xv from a checkpoint plus the expected CE results for gentest.

Usage: .venv/bin/python -I host/lm/gen_expect.py CHECKPOINT [--dev FLAGS]
Writes bin/AILANG.8xv, gentest/obj/expect.h and gentest/obj/autotest.json.
A subject expert checkpoint (train_lm.py --expert) also writes the subject
pack bin/AISUBJ.8xv, and the test opens it: numbers become <num> and the
masked tokens are never produced. With --dev the subject pack is a dev pack
with those capability flags, signed by a throwaway key that the test build
installs with ai_TestKey; tampered and wrongly keyed copies must be refused.
The CE must reproduce every
reply byte and the hidden state after each reply exactly (host/lm/intref.py).
"""
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import zlib

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
import intref  # noqa: E402
import devpack  # noqa: E402

ROOT = Path(__file__).parents[2]
SEED = 0x5EED84
CAP = 128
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


def convbin(name, data):
    raw = ROOT / "bin" / f"{name}.bin"
    raw.write_bytes(data)
    # Archived: RAM-resident packs fill RAM and the test program fails to launch.
    subprocess.run(["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name, "-i", str(raw),
                    "-o", str(ROOT / "bin" / f"{name}.8xv")], check=True, capture_output=True)


def c_string(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def test_key(tmp):
    """Throwaway ML-DSA-44 key: (private PEM path, raw public key)."""
    key, pub = tmp / "k.pem", tmp / "p.der"
    subprocess.run(["openssl", "genpkey", "-algorithm", "ML-DSA-44", "-out", key], check=True)
    subprocess.run(["openssl", "pkey", "-in", key, "-pubout", "-outform", "DER", "-out", pub], check=True)
    return key, pub.read_bytes()[-1312:]


def main():
    m = intref.Model(torch.load(sys.argv[1], weights_only=False))
    dev = int(sys.argv[sys.argv.index("--dev") + 1]) if "--dev" in sys.argv else None
    data = m.pack("AILANG")
    (ROOT / "bin").mkdir(exist_ok=True)
    convbin("AILANG", data)
    files = ["clibs.8xg", "libaice.8xv", "AILANG.8xv"]
    lines, prompts_in, raw, banned, guard = [], PROMPTS, True, (), True
    if m.expert:
        lang_crc = struct.unpack("<I", data[-4:])[0]
        sub = m.subject_pack("AISUBJ", lang_crc, (2, 3), "Math and science", directions=SUBJECT_DIRECTIONS)
        if dev is not None:
            with tempfile.TemporaryDirectory() as tmp:
                key, pk = test_key(Path(tmp))
                tkey = len(list((ROOT / "keys").glob("*.pub.pem")))   # the test key's ID
                signed = devpack.dev_pack(sub, dev, tkey, key)
                # Body changed after signing (CRC still right): only the
                # signature can refuse it.
                other = m.subject_pack("AIBADSIG", lang_crc, (2, 3), "Math and science")
                body = devpack.dev_body(other, dev, tkey)
                bad = bytearray(body)
                bad[bad.index(b"Math")] ^= 0x20
                bad[-4:] = struct.pack("<I", zlib.crc32(bad[:-4]))
                convbin("AIBADSIG", devpack.dev_pack(other, dev, tkey, key, body)[:6 + devpack.SIG_LEN] + bytes(bad))
                # Claims the built-in key 0 but is signed by the test key.
                convbin("AIBADKEY", devpack.dev_pack(
                    m.subject_pack("AIBADKEY", lang_crc, (2, 3), "Math and science"), dev, 0, key))
            sub = signed
            files += ["AIBADSIG.8xv", "AIBADKEY.8xv"]
            lines.append("#define GEN_DEV 1")
            lines.append("static const uint8_t gen_testkey[] = {" + ",".join(str(b) for b in pk) + "};")
        convbin("AISUBJ", sub)
        files.append("AISUBJ.8xv")
        # The same expert bound to some other language pack: must be refused.
        convbin("AIOTHER", m.subject_pack("AIOTHER", lang_crc ^ 1, (2, 3), "Wrong base"))
        files.append("AIOTHER.8xv")
        lines.append('#define GEN_PACK "AISUBJ"')
        prompts_in, raw, banned = SUBJECT_PROMPTS, False, m.masked
        flags = dev or 0
        raw, guard = bool(flags & 1), not flags & 4
        if flags & 2:
            banned = ()
        print(f"AISUBJ: {len(sub)} bytes, expert width {m.expert}, {len(banned)} masked tokens")
    test = json.loads((ROOT / "gentest" / "autotest.json").read_text())
    test["transfer_files"] = files + ["AIGEN.8xp"]
    (ROOT / "gentest" / "obj").mkdir(parents=True, exist_ok=True)
    (ROOT / "gentest" / "obj" / "autotest.json").write_text(json.dumps(test))
    h, state, steps, logits, mem = [0] * m.hidden, SEED, 0, 0, []
    d = SUBJECT_DIRECTIONS if m.expert else CHAT_DIRECTIONS
    h = m.directions(h, d, mem)
    steps += len(m.encode(d, True)) + 3
    if not m.expert:
        lines.append(f"#define GEN_DIRS {c_string(d)}")
    lines += [f"#define GEN_SEED {SEED}", f"#define GEN_CAP {CAP}", f"#define GEN_CASES {len(prompts_in)}"]
    prompts, replies, states = [], [], []
    for p in prompts_in:
        n_in = len(m.encode(p, raw)) + 2
        text, out, h, state = m.reply(h, p, raw, state, mem=mem, capacity=CAP, banned_extra=banned,
                                      guard=bool(m.expert) and guard)
        assert not set(out) & set(banned)
        steps += n_in + len(out) + 1
        logits += min(len(out) + 1, 60)
        prompts.append(c_string(p))
        replies.append(c_string(text))
        states.append("{" + ",".join(str(v) for v in h) + "}")
        print(f"{p} -> {text}")
    lines += [f"#define GEN_STEPS {steps}", f"#define GEN_LOGITS {logits}",
              "static const char *const gen_prompts[] = {" + ",".join(prompts) + "};",
              "static const char *const gen_replies[] = {" + ",".join(replies) + "};",
              f"static const int8_t gen_states[][{m.hidden}] = {{" + ",".join(states) + "};"]
    out_dir = ROOT / "gentest" / "obj"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "expect.h").write_text("\n".join(lines) + "\n")
    print(f"AILANG: {len(data)} bytes, {steps} steps, {logits} logit passes")


if __name__ == "__main__":
    main()
