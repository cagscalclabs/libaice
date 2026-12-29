"""Integer reference for the CE embedding-bag network. No baseline decisions."""
import re
import json
from dialogue import DOMAINS, NAMES, replies
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "src" / "network.json"
LEXICON = MODEL.with_name("lexicon.json")
WIDTH = 24
ACTIONS = 16
MARGIN = 6
# Word families carry no action labels. ID 0 is padding.
WORDS = [
    "a an the i am i'm me my it that this to with can could you please for about of on both sides by from so just some now what how",

    "hi hey hello greetings hiya", "there", "good", "morning afternoon evening",
    "solve solving", "equation equations", "algebra algebraic", "isolate isolating",
    "variable variables", "help assist assistance helping", "need want", "stuck",
    "lost confused unsure puzzled", "start starting begin beginning", "hint hints",
    "try tried trying", "already", "did done", "again repeat restate", "else next",
    "didn't didnt not", "work working worked", "still", "added add adding",
    "subtract subtracted subtracting", "multiplied multiply multiplying",
    "divide divided dividing", "operation step", "used applied", "then",
    "understand", "don't dont", "approach strategy", "thanks thank", "practice",
    "really very pretty quite super", "another different", "ive i've", "more",
    "who name yourself", "capabilities capable topics skills do", "explain explaining",
    "clarify clarification rephrase simpler simplify meaning mean", "feel feeling feels",
    "frustrated stressed overwhelmed nervous anxious tired scared worried",
    "hard difficult tough confusing", "bye goodbye later", "okay ok cool great awesome nice got appreciate",
    "learn learning studying", "think thinking", "happened happening wrong", "question questions",
    "because why", "example examples", "continue keep going forward", "talk chat discuss",
    "ready", "support", "sure",
]
WORDS[0] += (" in is too where at around into of us we our your an here and have has having had"
             " would like lets let's may will should be are was were its it's im much lots as"
             " bit little part does make makes sense these those under regarding during"
             " on using been about today first tell show give any get getting")
# Number words are operands. Ignoring them keeps replies independent of a value.
WORDS[0] += (" zero one two three four five six seven eight nine ten eleven twelve"
             " twenty thirty forty fifty hundred thousand no what's that's there's i'll i'd")
# Variable and choice names must not steer a reply either.
WORDS[0] += " " + " ".join("abcdefghijklmnopqrstuvwxyz")
WORDS[1] += " welcome"
WORDS[10] += " guide guidance"
WORDS[13] += " struggling struggle trouble"
WORDS[17] += " before"
WORDS[22] += " works"
WORDS[21] += " can't cant isn't doesn't won't couldn't"
WORDS[34] += " thx"
WORDS[0] = " ".join(dict.fromkeys(WORDS[0].split()))
VOCAB = {w: i for i, group in enumerate(WORDS) for w in group.split()}
MATH = len(WORDS)
# Each domain reuses the same fixed range of input rows. No topic ID is passed to the head.
def vocabulary(domain):
    words = sorted({word for group, *_ in DOMAINS[domain] for word in group.split()} - VOCAB.keys())
    return {w: MATH + 1 + i for i,w in enumerate(words)}

LEX = [vocabulary(i) for i in range(len(NAMES))]
CONTEXT = MATH + 1 + max(map(len, LEX))
assert CONTEXT <= 255

EQUATION = re.compile(r"(?:solve +)?[0-9]*[a-z] *[+-] *[0-9]+ *= *-?[0-9]+")
CHECK_WORDS = set("added subtracted multiplied divided adding subtracting multiplying dividing".split())


def tokens(text, domain=0, lexicon=()):
    """Feature IDs, plus the word itself when only the archived lexicon has it."""
    if not 1 <= len(text) <= 160 or not all(32 <= ord(c) <= 126 for c in text):
        raise ValueError("invalid prompt")
    line = text.lower().strip(" ")
    if not line:
        raise ValueError("empty")
    if EQUATION.fullmatch(line):
        return [MATH]
    question = line.endswith("?")
    if line[-1] in ".!?":
        line = line[:-1]
    words = line.split()
    if len(words) > 32:
        return []
    ids = []
    attempted = False
    for word in words:
        if word.isdigit() or (word.startswith("-") and word[1:].isdigit()):
            if not attempted or question:
                return []
            continue
        token = VOCAB.get(word, LEX[domain].get(word))
        if token is None:
            if word not in lexicon:
                return []
            token = word
        attempted |= word in CHECK_WORDS
        if token:
            ids.append(token)
    return ids if len(ids) <= 15 and not (attempted and question) else []


def unpack(row):
    return [((v + 8) % 16) - 8 for b in row for v in (b & 15, b >> 4)]


def load(domain=0, extended=False):
    """Embedded network, or the AppVar form with its open-vocabulary rows."""
    data = json.loads(MODEL.read_text())
    assert data["words"] == WORDS
    net = data["models"][NAMES[domain]]
    assert net["lex"] == LEX[domain]
    model = [[unpack(bytes.fromhex(row)) for row in net[k]] for k in ("embed", "head")]
    if extended:
        data = json.loads(LEXICON.read_text())[NAMES[domain]]
        codes = [unpack(bytes.fromhex(row)) for row in data["codes"]]
        model.append({w: codes[i] for w, i in data["words"].items()})
    return model


def forward(model, ids, previous):
    emb, head, *lexicon = model
    sums = emb[CONTEXT + previous].copy()
    for token in ids:
        sums = [a + b for a, b in zip(sums, lexicon[0][token] if isinstance(token, str) else emb[token])]
    hidden = [max(0, min(15, v)) for v in sums]
    # Offset each signed weight by 8 for unsigned MLT. Shared shift cancels.
    scores = [sum(a * (b + 8) for a, b in zip(hidden, row)) for row in head]
    best, runner = sorted(range(ACTIONS), key=lambda i: -scores[i])[:2]
    return hidden, scores, best if scores[best] - scores[runner] >= MARGIN else 0


def infer(model, text, state=(0, 0), domain=0):
    previous, hints = state
    ids = tokens(text, domain, model[2] if len(model) > 2 else ())
    action = forward(model, ids, previous)[2] if ids else 0
    if action in (2, 3):
        if hints >= 2:
            action = 4
        else:
            hints += 1
    return action, hints


class Chat:
    """Reference for two-byte ring records. No prompts enter history."""
    def __init__(self, capacity=256, extended=True):
        if not 2 <= capacity <= 32768 or capacity % 2:
            raise ValueError("context size")
        self.limit = capacity//2
        self.models = [load(i, extended) for i in range(len(NAMES))]
        self.history = []
        self.hints = 0

    def turn(self, text, domain=0):
        recent = [(a,v) for d,a,v in reversed(self.history) if d == domain]
        previous = recent[0][0] if recent else 0
        action, self.hints = infer(self.models[domain], text, (previous, self.hints), domain)
        variant = next(((v+1)%3 for a,v in recent if a == action), 0)
        self.history.append((domain, action, variant))
        self.history = self.history[-self.limit:]
        return action, replies(domain, action)[variant]
