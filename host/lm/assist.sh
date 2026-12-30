#!/bin/sh
# Fine-tune the language model toward answering, after host/lm/lang.sh is done.
# Run detached: screen -dmS libaice-assist host/lm/assist.sh
cd "$(dirname "$0")/../.."
while pgrep -f "train_lm.py host/open/lang " > /dev/null; do sleep 60; done
exec caffeinate -i nice -n 15 taskpolicy -b .venv/bin/python -I host/lm/train_lm.py \
  host/open/assist /tmp/ft-distill:10 --subjects lang,core --init host/lm/lang.pt --lr 1e-3 \
  --steps 3000 --batch 64 --threads 2 --out host/lm/assist.pt --resume >> host/lm/assist.log 2>&1
