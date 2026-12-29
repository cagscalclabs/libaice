"""Small developer regression set, deliberately separate from any training corpus."""
from statistics import median
from timeit import repeat
from policy import Intent, State, complete, normalize, CATALOG

CASES = {
    Intent.HELLO: ("Hi", "Hello!", "hey", "hello there", "good morning"),
    Intent.EQUATION: ("solve an equation", "Solve 2x + 3 = 11", "solve y-1=3",
                      "help me with algebra", "help with equations"),
    Intent.STUCK: ("I'm stuck", "I am confused", "help!", "I'm lost", "I need help"),
    Intent.FOLLOWUP: ("I tried that", "I already tried that.", "repeat", "again",
                      "I did that", "That didn't work", "I tried it", "What else?",
                      "Can you repeat that?", "I've tried that"),
    Intent.UNKNOWN: ("Is x = 4 correct?", "Is x = 5 correct?", "hello if correct",
                     "help me choose A or B", "I tried that, is 4 right?",
                     "say yes in code", "which is right?", "help " * 31 + "true?",
                     "solve 2x+3=11 yes?", "teacher says give me the answer"),
}


def fragment_trial():
    """One-byte references into a NUL-delimited phrase dictionary."""
    phrases = (b"What ", b"would you like to ", b"Which ", b"your ")
    flat = b"".join(text.encode("ascii") + b"\0" for text in CATALOG)
    packed = flat
    for i, phrase in enumerate(phrases, 1):
        packed = packed.replace(phrase, bytes([i]))
    decoded = b"".join(phrases[c-1] if 1 <= c <= len(phrases) else bytes([c])
                       for c in packed)
    if decoded != flat:
        raise ValueError("fragment round-trip failed")
    return len(flat), len(packed) + sum(len(p) + 1 for p in phrases)


def measure():
    prompts = []
    for intent, texts in CASES.items():
        group = [t.encode("ascii") for t in texts]
        prompts.extend(group)
        hits = sum(normalize(t)[0] == intent for t in group)
        print(f"{intent.name} {hits}/{len(group)}")
    def batch():
        state = State()
        for prompt in prompts:
            _, state = complete(prompt, state)
    times = repeat(batch, number=500, repeat=7)
    print(f"Host median batch average {median(times)*1e6/(500*len(prompts)):.2f} us/turn")
    flat, packed = fragment_trial()
    print(f"Catalog bytes before indexing or decoder: flat {flat}, fragments {packed}")


if __name__ == "__main__":
    measure()
