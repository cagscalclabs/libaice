"""Pure host baseline. Each successful turn returns (NUL-terminated bytes, state)."""
from dataclasses import dataclass
from enum import IntEnum
import re


class Action(IntEnum):
    NEUTRAL = 0
    GREET = 1
    FOCUS = 2
    STRATEGY = 3
    REFLECT = 4
    CHECK = 5


CATALOG = (
    "What have you tried so far?",
    "What would you like to practice?",
    "What are you trying to isolate?",
    "Which approach would you like to try?",
    "Which part of your approach felt uncertain?",
    "How could you check the effect of that operation?",
)


class Intent(IntEnum):
    UNKNOWN = 0
    HELLO = 1
    EQUATION = 2
    STUCK = 3
    FOLLOWUP = 4
    STEP = 5
    END = 6


_PHRASES = {
    Intent.HELLO: ("hi", "hello", "hey", "hello there", "good morning"),
    Intent.EQUATION: ("solve an equation", "help me with algebra", "help with equations"),
    Intent.STUCK: ("help", "i am stuck", "i'm stuck", "i am confused", "i'm lost", "i need help"),
    Intent.FOLLOWUP: ("i tried that", "i already tried that", "repeat", "again",
                      "i did that", "that didn't work", "i tried it", "what else",
                      "can you repeat that", "i've tried that"),
}
# These same pattern tokens are compiled into the CE phrase table.
# Each pattern consumes the entire input. No operand is retained.
TOKENS = {"#": r"[0-9]+", "%": r"[0-9]*", "@": "[a-z]", "~": " *",
          "&": "[+-]", "^": "-?"}
PATTERNS = {
    prefix + "%@~&~#~=~^#": Intent.EQUATION for prefix in ("", "solve ")
}
for verb in ("added", "subtracted", "multiplied by", "divided by"):
    for suffix in ("", " to both sides", " from both sides", " on both sides"):
        PATTERNS[f"i {verb} ^#{suffix}"] = Intent.STEP
_MATCHERS = [(re.compile("".join(TOKENS.get(c, re.escape(c)) for c in pattern)), intent)
             for pattern, intent in PATTERNS.items()]


PHRASES = {phrase: intent for intent, group in _PHRASES.items() for phrase in group}


def normalize(prompt):
    if type(prompt) is not bytes or not 1 <= len(prompt) <= 160:
        raise ValueError("invalid input")
    if any(b < 32 or b > 126 for b in prompt):
        raise ValueError("expected printable ASCII")
    words = prompt.decode("ascii").lower().split()
    if not words:
        raise ValueError("empty input")
    intent = Intent.UNKNOWN
    if len(words) < 32:  # reserve one slot for END, never classify a prefix
        line = " ".join(words)
        intent = PHRASES.get(line[:-1] if line[-1] in ".!?" else line, Intent.UNKNOWN)
        if intent == Intent.UNKNOWN:
            for pattern, candidate in _MATCHERS:
                if pattern.fullmatch(line.removesuffix(".")):
                    intent = candidate
                    break
    return intent, Intent.END


@dataclass(frozen=True)
class State:
    hints: int = 0
    last: Action = Action.NEUTRAL


def baseline(intent, state):
    if (type(state) is not State or type(state.hints) is not int
            or not 0 <= state.hints <= 2 or type(state.last) is not Action
            or (state.hints == 0 and state.last not in (Action.NEUTRAL, Action.GREET, Action.CHECK))):
        raise ValueError("invalid context")
    if type(intent) is not Intent or intent in (Intent.UNKNOWN, Intent.END):
        return Action.NEUTRAL
    if intent == Intent.HELLO:
        return Action.GREET
    if intent == Intent.STEP:
        return Action.REFLECT if state.hints and state.last == Action.CHECK else Action.CHECK
    if state.hints == 2 or intent == Intent.FOLLOWUP:
        return Action.REFLECT if state.hints else Action.NEUTRAL
    action = (Action.FOCUS if intent == Intent.EQUATION and state.last != Action.FOCUS
              else Action.STRATEGY)
    return Action.REFLECT if state.last == action else action


def complete(prompt, state=State(), capacity=128, *, prediction=None):
    """Optional host-only prediction is (integer action ID, confident boolean)."""
    intent, _ = normalize(prompt)
    action = baseline(intent, state)
    if prediction is not None:
        if type(prediction) is not tuple or len(prediction) != 2:
            raise ValueError("invalid prediction")
        code, confident = prediction
        if type(code) is not int or not 0 <= code < len(Action) or type(confident) is not bool:
            raise ValueError("invalid prediction")
        # Only the baseline transition or a neutral fallback is admissible.
        if not confident or code != action:
            action = Action.NEUTRAL
    reply = CATALOG[action].encode("ascii") + b"\0"
    if type(capacity) is not int or not len(reply) <= capacity <= 0xFFFFFF:
        raise ValueError("invalid capacity")
    hint = action in (Action.FOCUS, Action.STRATEGY)
    return reply, State(state.hints + int(hint), action)
