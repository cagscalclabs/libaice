"""Build Stage 4 combined subject checkpoints (expert + per-subject SEC_NGRAM + per-subject SEC_FACTS)
and export unsigned TI-84+ CE .8xv packs into host/lm/packs/ without touching bin/AI*.8xv.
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
from train_lm import dialogues  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT_DIR = HERE / "packs"

SUBJECT_SPECS = [
    ("math", 1, "AIMATH", "Math",
     "Give a hint first. Guide the student step by step without giving away the final answer."),
    ("science", 2, "AISCI", "Science",
     "Explain science concepts clearly and concisely using accurate physical and biological principles."),
    ("ez80", 3, "AIEZ80", "eZ80 / TI-84+ CE",
     "Answer TI-84+ CE eZ80 assembly and CEdev questions accurately using ADL mode conventions."),
    ("blue", 4, "AIBLUE", "CE Security",
     "Give clear defensive TI-84+ CE security guidance: verify hashes, use backups, and test in CEmu."),
    ("red", 5, "AIRED", "CE Red Team",
     "Give authorized TI-84+ CE security testing guidance: fuzz in CEmu, respect scope, and disclose responsibly."),
]


def to_8xv(name, raw_bytes, out_dir):
    bin_path = out_dir / f"{name}.bin"
    xv_path = out_dir / f"{name}.8xv"
    bin_path.write_bytes(raw_bytes)
    subprocess.run(
        ["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name,
         "-i", str(bin_path), "-o", str(xv_path)],
        check=True,
    )
    return xv_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lang_ck = torch.load(HERE / "lang-v3.pt", map_location="cpu", weights_only=False)
    lang_model = intref.Model(lang_ck)
    lang_bytes = lang_model.pack("AILANG", title="Language", version=4)
    assert len(lang_bytes) <= 65500, f"AILANG too big: {len(lang_bytes)}"
    lang_crc = struct.unpack_from("<I", lang_bytes, len(lang_bytes) - 4)[0]
    xv = to_8xv("AILANG", lang_bytes, OUT_DIR)
    print(f"AILANG : {len(lang_bytes):5d} B raw -> {xv.name} ({xv.stat().st_size} B), crc={lang_crc:#010x}")

    n_cards, n_kw = fact_cards.verify()
    print(f"fact_cards verified: {n_cards} cards, {n_kw} unique keywords")

    rag_path = ROOT / "host/open/clean_v3/rag_dialogues.jsonl"
    dist_dir = ROOT / "host/open/clean_v3/distilled"

    for subj, sid, pack_name, title, dirs in SUBJECT_SPECS:
        ck_path = HERE / f"subj-{subj}-v4.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        im = intref.Model(ck)

        # Per-subject SEC_FACTS (only this subject's tightened cards)
        scards = [(c.keywords, c.text) for c in fact_cards.CARDS if c.subject == subj]
        facts_blob = intref.pack_facts(scards)

        # Per-subject SEC_NGRAM from this subject's dialogues (rag + distilled)
        subj_turns = []
        for src in (rag_path, dist_dir):
            for _, _, _, turns in dialogues(src, subjects={subj}):
                subj_turns.append(turns)
        ngram_blob = im.build_ngram(subj_turns, max_entries=1536)
        ng_cnt = struct.unpack_from("<H", ngram_blob, 0)[0]

        # Save combined checkpoint for eval_suite.py and CEmu gen-profile
        full_ck = dict(ck)
        full_ck["ngram"] = ngram_blob
        full_ck["facts"] = facts_blob
        full_path = HERE / f"subj-{subj}-v4-full.pt"
        torch.save(full_ck, full_path)

        # Export .8xv subject pack
        pack_bytes = im.subject_pack(
            pack_name, lang_crc, (sid,), title, directions=dirs, version=4,
            ngram=ngram_blob, facts=facts_blob,
        )
        assert len(pack_bytes) <= 65500, f"{pack_name} too big: {len(pack_bytes)}"
        xv = to_8xv(pack_name, pack_bytes, OUT_DIR)
        print(f"{pack_name:7s}: {len(pack_bytes):5d} B raw -> {xv.name} ({xv.stat().st_size} B) "
              f"[expert U={im.expert}, ngram={ng_cnt} ({len(ngram_blob)} B), "
              f"facts={len(scards)} ({len(facts_blob)} B), dialogues={len(subj_turns)}]")


if __name__ == "__main__":
    main()
