#!/bin/sh
# Wait for the corpus run (screen libaice-distill) to finish, then generate the
# directed conversations with the same gentle settings.
# Run detached: screen -dmS libaice-directed host/distill/after.sh
cd "$(dirname "$0")/../.." || exit 1
while screen -ls | grep -q libaice-distill; do sleep 300; done
log=host/distill/out/directed.log
for attempt in 1 2 3 4 5; do
    echo "== attempt $attempt $(date)" >> "$log"
    caffeinate -i nice -n 19 taskpolicy -b .venv/bin/python -I host/distill/directed.py \
        host/teacher/qwen2.5-7b-instruct-4bit --batch 16 --pause 1 --memory-gb 7 >> "$log" 2>&1
    grep -q " directed dialogues, " "$log" && exit 0
    sleep 60
done
