#!/bin/sh
# Keep corpus generation running until it finishes, gently. Background
# priority, small batches, a pause after each batch and a memory cap. caffeinate
# keeps the Mac from idle sleep while it runs. Each run resumes from the JSONL files.
cd "$(dirname "$0")/../.." || exit 1
log=host/distill/out/full.log
for attempt in 1 2 3 4 5 6 7 8 9 10; do
    echo "== attempt $attempt $(date)" >> "$log"
    caffeinate -i nice -n 19 taskpolicy -b .venv/bin/python -I host/distill/run.py \
        host/teacher/qwen2.5-7b-instruct-4bit --batch 16 --pause 1 --memory-gb 7 >> "$log" 2>&1
    echo "== exit $? $(date)" >> "$log"
    grep -q " dialogues, " "$log" && exit 0
    sleep 60
done
