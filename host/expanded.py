"""Author-written training families and separate multi-turn evaluation sessions."""
from neural import ACTIONS, DOMAINS, VOCAB, tokens
from corpus import TRAIN

# Vary the previous action so that a topic change can interrupt any conversation.
UNIVERSAL = {
    1: "hello|hi there|good morning|hey|hello again|good evening",
    2: "solve an equation|algebra|isolate the variable|9k+5=123|help with equations|solving equations",
    5: "i added 2|i tried subtracting|i divided by 9|i multiplied|i used an operation|i tried adding",
    12: "thanks|thank you|thank you for helping|thanks for the help|thanks again|goodbye|ok thanks|i got it|great|that worked|bye|cool|i understand now",
    13: "who are you|what can you do|what topics|your name|what are your capabilities|lets chat|can we talk|can you help me|i have a question",
    14: "this is hard|i feel frustrated|i am overwhelmed|i am worried|too difficult|i'm tired|this is confusing|feeling stressed|very nervous",
    15: "what do you mean|please rephrase|can you clarify|explain that|why|i need an example|can you explain again",
}

def examples(domain):
    result = {}
    def add(p, a, text):
        ids = tuple(sorted(tokens(text, domain)))
        if not ids:
            raise ValueError(text)
        result[p, ids] = a

    for p in range(ACTIONS):
        for a, texts in UNIVERSAL.items():
            for text in texts.split("|"):
                target = a
                if p == 2 and a == 2:
                    target = 3
                if p == 5 and a == 5:
                    target = 4
                add(p, target, text)
        for text in ("i tried", "already did that", "it didn't work", "next",
                     "what else", "repeat", "i have tried that", "again", "i did that",
                     "continue", "i tried that step", "it did not work", "i think i did"):
            add(p, 4 if p not in (0,1,12,13) else 0, text)
        for text in ("help", "i'm lost", "i am stuck", "i don't understand",
                     "i need a hint", "i'm still confused", "another strategy", "more help",
                     "can you guide me", "i need support", "what should i try", "i am not sure",
                     "i'm having trouble", "how do i start", "i need a different approach"):
            add(p, 4 if p in (3,5) or 6 <= p <= 11 else 3, text)
        for text in ("i want to learn", "i'm ready", "lets practice", "where should i begin"):
            add(p, 3, text)
    for p, a, group in TRAIN:
        for text in group.split("|"):
            if text not in ("thanks", "that worked"):
                add(p, a, text)
    for topic, (group, *_) in enumerate(DOMAINS[domain]):
        terms = group.split()
        for j, term in enumerate(terms):
            if term in VOCAB:
                continue
            # Each word is seen independently and in multiple syntactic frames.
            for k, frame in enumerate(("{}", "help me with {}", "i want to learn {}",
                                       "explain {}", "i'm confused about {}", "can we talk about {}",
                                       "i need a hint about {}", "i have a question about {}", "help me understand {}", "i am stuck with {}")):
                add((j*7+k*3)%ACTIONS, topic+6, frame.format(term))
            add(0, topic+6, term)
            add(6+topic, topic+6, term)
    return result


# Each list is a conversation. No action or state resets between its turns.
COMMON_DIALOGUES = [
    [("hi there!",1), ("who are you?",13), ("i'm feeling anxious",14),
     ("i need some help",3), ("i have already tried",4), ("please clarify",15),
     ("thank you so much",12)],
    [("hey",1), ("solve 17r-8=37",2), ("i want help",3), ("i subtracted 8",5),
     ("i tried that",4), ("it worked",12)],
    [("i am struggling",3), ("is x=9 correct?",0), ("explain that please",15),
     ("this feels difficult",14), ("bye",12)],
]
DOMAIN_DIALOGUES = [
    ("math", "science", "homework", "coding", "chart", "essay"),
    ("triangles", "parabola", "sine", "sampling", "percent", "polynomials"),
    ("momentum", "acids", "genetics", "ecosystems", "measurement", "density"),
    ("flags", "stack", "pointers", "djnz", "timing", "fasmg"),
    ("publisher", "suspicious program", "appvars", "backups", "usb", "monitoring"),
    ("permission", "attacker", "opcodes", "crashes", "sandbox", "severity"),
]


def sessions(domain):
    yield from COMMON_DIALOGUES
    for i, term in enumerate(DOMAIN_DIALOGUES[domain]):
        yield [("can you help me understand " + term, i+6), ("i am still lost",4),
               ("could you explain that",15), ("thanks for your help",12)]
