"""Package minimal libaice Python code + clean_v3 base text for Google Colab upload.

Creates host/colab/libaice_colab_src.zip (~1.5 MB) containing only the host
Python modules and clean_v3 base/RAG dialogues needed to run Stage 5 Qwen3-32B
distillation + CUDA FloatTeacher/student/expert training on Colab A100/L4.
"""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "host" / "colab" / "libaice_colab_src.zip"

FILES = [
    "host/distill/seeds.py",
    "host/distill/directed.py",
    "host/colab/distill_vllm.py",
    "host/lm/model.py",
    "host/lm/intref.py",
    "host/lm/tokenizer.py",
    "host/lm/train_lm.py",
    "host/lm/eval_suite.py",
    "host/lm/fact_cards.py",
    "host/open/clean_v3/dialogues.jsonl",
    "host/open/clean_v3/rag_dialogues.jsonl",
]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in FILES:
            p = ROOT / rel
            assert p.exists(), f"Missing required file: {p}"
            zf.write(p, rel)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KiB, {len(FILES)} files)")


if __name__ == "__main__":
    main()
