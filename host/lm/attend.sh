#!/bin/sh
# Language model with attention over user turns, then the assistant fine-tune.
# Resumable. Run detached: screen -dmS libaice-attend host/lm/attend.sh
cd "$(dirname "$0")/../.."
P="caffeinate -i nice -n 15 taskpolicy -b .venv/bin/python -I host/lm/train_lm.py"
$P host/open/lang /tmp/lang-distill --subjects lang,core --tokenizer host/lm/lang.vocab.json --attend \
  --steps 6000 --batch 64 --threads 2 --out host/lm/lang-att.pt --resume >> host/lm/lang-att.log 2>&1 || exit 1
$P host/open/assist /tmp/ft-distill:10 --subjects lang,core --init host/lm/lang-att.pt --attend --lr 1e-3 \
  --steps 3000 --batch 64 --threads 2 --out host/lm/assist-att.pt --resume >> host/lm/assist-att.log 2>&1
