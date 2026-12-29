"""Compile bounded phrase/action tables and independent C driver inputs."""
import json
from pathlib import Path
from policy import Action, CATALOG, PHRASES, PATTERNS, State, complete, Intent, baseline
from bench import CASES

OUT = Path("proof/obj")
STATES = [State(n, a) for n in range(3) for a in Action if n or a in (Action.NEUTRAL, Action.GREET, Action.CHECK)]


def tables():
    # A single byte stores the next state. Its last action identifies the reply.
    transitions = []
    for state in STATES:
        for intent in list(Intent)[:-1]:
            action = baseline(intent, state)
            count = state.hints + int(action in (Action.FOCUS, Action.STRATEGY))
            transitions.append(STATES.index(State(count, action)))
    yield "transitions:", transitions
    # Compile one-byte catalog offsets while the catalog fits in one page.
    data = bytearray()
    offsets = []
    for line in CATALOG:
        offsets.append(len(data))
        data.extend(line.encode("ascii") + b"\0")
    assert len(data) <= 256
    yield "offsets:", [offsets[s.last] for s in STATES]
    yield "catalog:", data
    dictionary = bytearray()
    for flag, entries in ((0, sorted(PHRASES.items())), (128, PATTERNS.items())):
        for phrase, intent in entries:
            dictionary.extend([intent | flag, len(phrase) + 1])
            dictionary.extend(phrase.encode("ascii") + b"\0")
    yield "phrases:", dictionary + b"\0"


def vectors():
    examples = ["unknown", "HELLO!", "solve an equation", "help", "I tried that.",
                "3x+7=14", "Solve 2X + 3 = 11", "x - 12 = -3", "I added 7",
                "I subtracted 18.", "I divided by 2", "I multiplied by 4",
                "I added 7 to both sides", "I added 7?", "I added 7 correct?",
                "x=4", "3x+7=14 yes?", "I added", "I added 7!"]
    for i, state in enumerate(STATES):
        for text in examples + list(PHRASES) + list(CASES[Intent.UNKNOWN]):
            reply, after = complete(text.encode("ascii"), state)
            yield (i, text, STATES.index(after), after.last.value)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "tables.inc").open("w") as f:
        print(f"    .equ STATE_COUNT, {len(STATES)}", file=f)
        for label, data in tables():
            print(label, len(data), "bytes")
            print(label, file=f)
            for i in range(0, len(data), 16):
                print("    .db " + ",".join(map(str, data[i:i+16])), file=f)
    with (OUT / "vectors.h").open("w") as f:
        print(f"#define STATE_COUNT {len(STATES)}", file=f)
        print("static const char *const answers[] = {", file=f)
        for text in CATALOG:
            print(json.dumps(text) + ",", file=f)
        print("};\nstatic const struct vector cases[] = {", file=f)
        rows = list(vectors())
        for i, text, after, action in rows:
            print(f"{{{i},{json.dumps(text)},{after},{action}}},", file=f)
        print("};", file=f)
        print(len(rows), "cases")
