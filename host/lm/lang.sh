#!/bin/sh
# Language pack training, resumable. Run detached: screen -dmS libaice-lang host/lm/lang.sh
cd "$(dirname "$0")/../.."
exec caffeinate -i nice -n 15 taskpolicy -b .venv/bin/python -I host/lm/train_lm.py \
  host/open/lang /tmp/lang-distill --subjects lang,core --tokenizer host/lm/lang.vocab.json \
  --steps 6000 --batch 64 --threads 2 --out host/lm/lang.pt --resume >> host/lm/lang.log 2>&1
