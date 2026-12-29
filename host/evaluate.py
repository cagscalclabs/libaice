"""Report the fixed split, including disagreements, without touching weights."""
import sys
from corpus import TRAIN, EVAL, PROBES, CHALLENGE
from neural import ACTIONS, NAMES, load, infer, tokens
from heldout import held
from policy import Action, State, baseline, normalize


def evaluate(groups):
    model = load()
    results = []
    for previous, target, prompts in groups:
        for text in prompts.split("|"):
            hints = int(previous in (2, 3, 4))
            state = State(hints, Action(previous))
            rule = baseline(normalize(text.encode())[0], state)
            pred = infer(model, text, (previous, hints))[0]
            ablated = infer(model, text, (0, hints))[0]
            results.append((target, pred, ablated, rule))
            if pred != target:
                print(f"previous={previous} {text!r}: wanted {target}, got {pred}")
    print(len(results), "turns, correct (model / context removed / rule)",
          [sum(row[i] == row[0] for row in results) for i in (1,2,3)])


def held_out():
    """Unseen phrasing, with and without the archived open vocabulary."""
    print("Held-out phrasing: network, built-in words only, with lexicon (fallbacks)")
    total = [0]*4
    for domain, name in enumerate(NAMES):
        small, full = load(domain), load(domain, True)
        rows = [(a, t, infer(small, t, (0, 0), domain)[0], infer(full, t, (0, 0), domain)[0])
                for a, t in held(domain)]
        line = [sum(r[2] == r[0] for r in rows), sum(r[3] == r[0] for r in rows),
                sum(r[3] == 0 for r in rows), len(rows)]
        total = [a+b for a, b in zip(total, line)]
        print(f"{name:7} {line[0]:3} {line[1]:3} ({line[2]}) of {line[3]}")
        if "-v" in sys.argv:
            for a, t, _, got in rows:
                if a != got:
                    print(f"    wanted {a}, got {got}: {t}")
    print(f"Total   {total[0]:3} {total[1]:3} ({total[2]}) of {total[3]}")
    for domain in range(len(NAMES)):
        full = load(domain, True)
        assert all(infer(full, t, (p, 1), domain)[0] == 0 for p in range(ACTIONS) for t in PROBES)
    print(len(PROBES)*ACTIONS*len(NAMES), "open-vocabulary neutral probe checks passed")


if __name__ == "__main__":
    print("Training")
    evaluate(TRAIN)
    print("Original unseen wording")
    evaluate(EVAL)
    print("Compositional challenge")
    evaluate(CHALLENGE)
    print("Combined unseen nonempty feature bags, deduplicated by previous action")
    seen = {(p, tuple(sorted(tokens(t)))) for p, _, g in TRAIN for t in g.split("|")}
    novel = []
    for p, a, g in EVAL + CHALLENGE:
        for t in g.split("|"):
            key = p, tuple(sorted(tokens(t)))
            if key[1] and key not in seen:
                novel.append((p, a, t))
                seen.add(key)
    evaluate(novel)
    model = load()
    assert all(infer(model, t, (p, 1))[0] == 0 for p in range(6) for t in PROBES)
    print(len(PROBES)*6, "neutral probe checks passed")
    state = (0, 0)
    for text in ("solve an equation", "3x+7=14", "i added 7"):
        state = infer(model, text, state)
        print(text, tokens(text), state)
    held_out()
