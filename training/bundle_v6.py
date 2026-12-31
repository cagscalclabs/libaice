"""Package the CE and Colab artifacts from the repository root."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

subjects = sorted(Path("training/data/subfields").glob("*.jsonl"))
out = Path("training/out/v6")
binary = Path("bin")
binary.mkdir(exist_ok=True)
with ZipFile(binary/"v6-training.zip", "w", ZIP_DEFLATED) as z:
    for path in [*subjects, *sorted(Path("training/data/concepts").glob("*.jsonl")),
                 "training/semantic.py", "training/converter.py", "training/distill_concepts.py",
                 "training/colab/build_subject_packs.py", "host/lm/fact_cards.py", "SEMANTIC.md"]:
        z.write(path)

with ZipFile(binary/"libaice-v6.zip", "w", ZIP_DEFLATED) as z:
    for path in [binary/"LIBAICE.8xv", Path("chat/bin/AICHAT.8xp"), Path("SEMANTIC.md")]:
        z.write(path, path.name)
    z.writestr("INSTALL.txt", "Install LibLoad and FILEIOC. Transfer LIBAICE.8xv and AICHAT.8xp. "
               "Replace the desired subject packs and keep AppVars archived. "
               "For packs shipped as shards, transfer all files in that pack's folder. "
               "Use MODE to select CYBER and try 'what is a firewll' followed by 'example'.\n")
    for source in subjects:
        name = source.stem
        shard_dir = out/"shards"/name
        head = (shard_dir/(name+".8xv")).read_bytes()
        if head[78] != 6:
            raise ValueError(name)
        if head[82]:
            seen = set()
            while name:
                if name in seen:
                    raise ValueError("Cycle in pack")
                seen.add(name)
                path = shard_dir/(name+".8xv")
                z.write(path, f"packs/{source.stem}/{path.name}")
                name = path.read_bytes()[82:91].split(b"\0")[0].decode()
        else:
            path = out/(name+".8xg")
            if path.read_bytes()[74:-2] != head[74:-2]:
                raise ValueError(f"Stale pack {name}")
            z.write(path, "packs/"+path.name)
    snark = Path("training/out/SNARK.8xg")
    if snark.exists():
        z.write(snark, "packs/"+snark.name)

for name in ("libaice-v6.zip", "v6-training.zip"):
    with ZipFile(binary/name) as z:
        if z.testzip() is not None:
            raise ValueError(name)
    print(binary/name)
