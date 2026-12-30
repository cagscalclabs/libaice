"""Generate CE session checks against the integer host model."""
from pathlib import Path
import json
import random
from corpus import EVAL, TRAIN, PROBES, CHALLENGE
from neural import Chat, VOCAB, LEX
from dialogue import NAMES, replies
from expanded import sessions as dialogues
from heldout import held

ANSWERS = list(dict.fromkeys(t for d in range(len(NAMES)) for a in range(16) for t in replies(d,a)))

OUT = Path("proof/obj")
SETUP = ("", "hello", "solve", "help", "help|i tried", "i added 8")


def vectors():
    chat = Chat(32)
    sessions = []
    for p, _, group in TRAIN + EVAL + CHALLENGE:
        for text in group.split("|"):
            sessions.append([w for w in (SETUP[p].split("|") + [text]) if w])
    sessions += [[text] for text in PROBES + list(VOCAB)]
    sessions += [["solve an equation", "3x+7=14", "i added 7", "again", "help"],
                 ["  SOLVE   3y - 12 = -5 ", "i divided by 6", "I subtracted 9"],
                 ["a"*160], ["help "*32], ["help "*15], [" HI!  "]]
    rng = random.Random(840)
    for _ in range(50):
        sessions.append([" ".join(rng.choices(list(VOCAB), k=rng.randint(1,7)))
                         for _ in range(4)])
    groups = [[(0, text) for text in session] for session in sessions]
    for d in range(len(NAMES)):
        # Archived words: whole phrases, bucket edges, near misses, long bags.
        groups += [[(d,t)] for _, t in held(d)]
        words = sorted(chat.models[d][2], key=lambda w: (w[0], len(w), w))
        picks = rng.sample(words, 24) + [w for i, w in enumerate(words) if d == 1 and
                 (i in (0, len(words)-1) or w[0] != words[i-1][0] or w[0] != words[(i+1)%len(words)][0])]
        groups += [[(d,w)] for w in picks]
        groups += [[(d,w+"q")] for w in picks[:6]] + [[(d,w[:-1])] for w in picks[6:12] if len(w) > 1]
        groups += [[(d," ".join(rng.sample(words,n)))] for n in (2,5,9) for _ in range(4)]
        groups += [[(d,"cat "*15)], [(d,"cat "*16)], [(d,"tree help "*7+"tree")]]
        groups += [[(d,t) for t,_ in session] for session in dialogues(d)]
        groups += [[(d,word)] for word in LEX[d]]
    groups += [[(1,"triangles"), (2,"forces"), (3,"stack"), (4,"suspicious program"),
                (1,"i tried that"), (2,"i tried that"), (4,"hello"), (3,"help")]*5]
    for group in groups:
        if any(len(t) > 160 for _, t in group):
            continue
        last = None
        for domain, text in group:
            # A session is bound to one pack (ai_Init): switching starts a new one.
            new = domain != last
            if new:
                chat.history.clear()
                chat.hints = 0
            last = domain
            action, reply = chat.turn(text, domain)
            yield int(new), text, ANSWERS.index(reply), domain

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"vectors.h").open("w") as f:
        print("static const char *const answers[] = {", file=f)
        for text in ANSWERS:
            print(json.dumps(text)+",", file=f)
        print("};\nstatic const struct vector cases[] = {", file=f)
        rows = list(vectors())
        for reset, text, action, domain in rows:
            print(f"{{{reset},{json.dumps(text)},{action},{domain}}},", file=f)
        print("};", file=f)
        print(len(rows), "neural turn fixtures")
