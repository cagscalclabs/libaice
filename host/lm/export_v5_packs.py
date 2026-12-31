"""Build Stage 5 whole-word (ARCH_WORD2 = 6) 4-AppVar AILANG + 5 dedicated subject packs
with 11-bit whole-word SEC_NGRAM and verbatim SEC_FACTS, and export unsigned TI-84+ CE
.8xv files into host/lm/packs_v5/.
"""
import json
from pathlib import Path
import struct
import subprocess
import sys
import torch

sys.path.insert(0, str(Path(__file__).parent))
import fact_cards  # noqa: E402
import intref  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
WORD_DIR = HERE / "word_v5"
OUT_DIR = HERE / "packs_v5"

SUBJECT_SPECS = [
    ("math", 2, "AIMATH", "Math",
     "Give a hint first. Guide the student step by step without giving away the final answer."),
    ("science", 3, "AISCI", "Science",
     "Explain science concepts clearly and concisely using accurate physical and biological principles."),
    ("ez80", 4, "AIEZ80", "eZ80 / TI-84+ CE",
     "Answer TI-84+ CE eZ80 assembly and CEdev questions accurately using ADL mode conventions."),
    ("blue", 5, "AIBLUE", "CE Security",
     "Give clear defensive TI-84+ CE security guidance: verify hashes, use backups, and test in CEmu."),
    ("red", 6, "AIRED", "CE Red Team",
     "Give authorized TI-84+ CE security testing guidance: fuzz in CEmu, respect scope, and disclose responsibly."),
]


def load_jsonl_turns(path, subject=None):
    turns_list = []
    if not path.exists():
        return turns_list
    is_dir = path.name == "directed.jsonl"
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        key = d.get("key", "")
        subj = key.split("|")[0]
        if subject is not None and subj != subject:
            continue
        val = d.get("value", [])
        turns = val[1:] if is_dir else [t for t in val if isinstance(t, str)]
        if len(turns) >= 2:
            turns_list.append(turns)
    return turns_list


def to_8xv(name, raw_bytes, out_dir):
    bin_path = out_dir / f"{name}.bin"
    xv_path = out_dir / f"{name}.8xv"
    bin_path.write_bytes(raw_bytes)
    subprocess.run(
        ["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name,
         "-i", str(bin_path), "-o", str(xv_path)],
        check=True,
    )
    release_dir = ROOT / "bin"
    release_dir.mkdir(exist_ok=True)
    (release_dir / f"{name}.8xv").write_bytes(xv_path.read_bytes())
    return xv_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_cards, n_kw = fact_cards.verify()
    print(f"fact_cards verified: {n_cards} cards, {n_kw} unique keywords")

    v5_qwen = ROOT / "host/distill/out/v5_qwen3/verified_dialogues.jsonl"
    v5_dir = ROOT / "host/distill/out/v5_qwen3/directed.jsonl"
    rag_path = ROOT / "host/open/clean_v3/rag_dialogues.jsonl"
    base_path = ROOT / "host/open/clean_v3/dialogues.jsonl"

    # 1. Base 4-AppVar AILANG (+ whole-word 11-bit SEC_NGRAM)
    lang_ck = torch.load(WORD_DIR / "word-v5-lang.pt", map_location="cpu", weights_only=False)
    lang_im = intref.Model(lang_ck)
    base_turns = (
        load_jsonl_turns(v5_qwen)
        + load_jsonl_turns(v5_dir)
        + load_jsonl_turns(rag_path)
        + load_jsonl_turns(base_path)[:4000]
    )
    base_ng = lang_im.build_ngram(base_turns, max_entries=2048)
    base_ng_cnt = struct.unpack_from("<H", base_ng, 0)[0]

    lang_full_ck = dict(lang_ck)
    lang_full_ck["ngram"] = base_ng
    torch.save(lang_full_ck, WORD_DIR / "word-v5-lang-full.pt")

    lang_im_full = intref.Model(lang_full_ck)
    parts = lang_im_full.pack_parts("AILANG", title="Language v5", version=5)
    main_bytes = parts["AILANG"]
    lang_crc = struct.unpack_from("<I", main_bytes, len(main_bytes) - 4)[0]
    for pname, pbytes in parts.items():
        assert len(pbytes) <= 65500, f"{pname} too big: {len(pbytes)}"
        xv = to_8xv(pname, pbytes, OUT_DIR)
        extra = f" [ngram={base_ng_cnt} ({len(base_ng)} B), crc={lang_crc:#010x}]" if pname == "AILANG" else ""
        print(f"{pname:8s}: {len(pbytes):5d} B raw -> {xv.name} ({xv.stat().st_size} B){extra}")

    # 2. All 5 dedicated whole-word U=64 subject packs (+ SEC_NGRAM + SEC_FACTS)
    for subj, sid, pack_name, title, dirs in SUBJECT_SPECS:
        ck = torch.load(WORD_DIR / f"word-v5-subj-{subj}.pt", map_location="cpu", weights_only=False)
        im = intref.Model(ck)

        scards = [(c.keywords, c.text) for c in fact_cards.CARDS if c.subject == subj]
        facts_blob = intref.pack_facts(scards)

        subj_turns = (
            load_jsonl_turns(v5_qwen, subject=subj)
            + load_jsonl_turns(rag_path, subject=subj)
            + load_jsonl_turns(v5_dir, subject=subj)
        )
        ng_blob = im.build_ngram(subj_turns, max_entries=1536)
        ng_cnt = struct.unpack_from("<H", ng_blob, 0)[0]

        full_ck = dict(ck)
        full_ck["ngram"] = ng_blob
        full_ck["facts"] = facts_blob
        torch.save(full_ck, WORD_DIR / f"word-v5-subj-{subj}-full.pt")

        pack_bytes = im.subject_pack(
            pack_name, lang_crc, (sid,), title, directions=dirs, version=5,
            ngram=ng_blob, facts=facts_blob,
        )
        assert len(pack_bytes) <= 65500, f"{pack_name} too big: {len(pack_bytes)}"
        xv = to_8xv(pack_name, pack_bytes, OUT_DIR)
        print(f"{pack_name:8s}: {len(pack_bytes):5d} B raw -> {xv.name} ({xv.stat().st_size} B) "
              f"[expert U={im.expert}, ngram={ng_cnt} ({len(ng_blob)} B), "
              f"facts={len(scards)} ({len(facts_blob)} B), dialogues={len(subj_turns)}]")


if __name__ == "__main__":
    main()
