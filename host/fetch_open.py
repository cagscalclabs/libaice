"""Fetch the pinned upstream datasets and rebuild the open corpora.

    .venv/bin/python -I host/fetch_open.py          download (about 1.6 GB), check, rebuild
    .venv/bin/python -I host/fetch_open.py --check  check what is already there

Pins and checksums: data/UPSTREAM.sha256. Files already present are only
checked, never downloaded again.
"""
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
HF = "https://huggingface.co/datasets"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pins():
    for line in (ROOT / "data/UPSTREAM.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            want, path, *rest = line.split("  ")
            yield want, ROOT / path, rest


def main():
    check_only = "--check" in sys.argv
    bad = 0
    for want, path, rest in pins():
        if path.suffix == ".parquet" and not path.exists() and not check_only:
            ref, repo_path = rest
            repo, rev = ref.split("@")
            url = f"{HF}/{repo}/resolve/{rev}/{repo_path}"
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"fetching {url}")
            part = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(url, part)
            part.rename(path)
        if path.suffix == ".jsonl" and not check_only and not (path.exists() and sha(path) == want):
            args = rest[0].split()
            subprocess.run([sys.executable, "-I", str(ROOT / "host/lm/opencorpus.py"), *args],
                           cwd=ROOT, check=True)
        ok = path.exists() and sha(path) == want
        bad += not ok
        print(("ok   " if ok else "FAIL ") + str(path.relative_to(ROOT)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
