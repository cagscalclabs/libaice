"""Deterministic int4 differential vectors for the private CE self-test."""
from pathlib import Path
import random
from neural import ACTIONS, MATH, forward, load


def cases():
    rng = random.Random(84)
    model = load()
    for i in range(128):
        if i < MATH:
            ids = [i+1]
        elif i < MATH*2:
            ids = [i+1-MATH]*15
        else:
            ids = rng.choices(range(1,MATH+1), k=rng.randint(1,15))
        prev = i % ACTIONS
        hidden, scores, action = forward(model, ids, prev)
        yield prev, ids, hidden, scores, action


if __name__ == "__main__":
    Path("obj").mkdir(exist_ok=True)
    with Path("obj/golden.inc").open("w") as out:
        for prev, ids, hidden, scores, action in cases():
            data = [prev, len(ids), *ids, action, *hidden]
            print(" db "+",".join(map(str, data)), file=out)
            print(" dl "+",".join(map(str, scores)), file=out)
        print(" db 255", file=out)
