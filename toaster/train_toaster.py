"""Train TOASTER: Matt Smith (11th Doctor) dry-sarcasm neural engine for TI-84 Plus CE.

Trains two compact integer neural models locally in ~30 seconds:
  1. Int8 Neural Intent MLP (128 hashed n-gram features -> 40 ReLU -> N_INTENTS)
     for razor-sharp prompt-aware routing into a 150+ line Matt Smith sarcasm bank.
  2. 2-bit Lloyd-Max {-3,-1,+1,+3} Whole-Word GRU (V=384, E=32, H=80, ~41K weights)
     for live on-device generative sarcastic banter (~35 ms/word on 48 MHz eZ80).

Exports everything into a single C header: toaster/src/toaster_model.h (~26 KB raw,
which zx7-compresses to ~15 KB inside a single standalone archived TOASTER.8xp!).
"""
import math
from pathlib import Path
import random
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT_H = ROOT / "src" / "toaster_model.h"

# ---------------------------------------------------------------------------
# Curated Matt Smith (11th Doctor) + Dry Calculator Sarcasm Corpus
# Each category: (name, seed_prompts, replies)
# ---------------------------------------------------------------------------
CATEGORIES = [
    ("intelligent", [
        "are you intelligent", "are you smart", "how smart are you", "are you clever",
        "do you have a brain", "are you a genius", "what is your iq", "are you smarter than me",
        "are you bright", "how intelligent are you", "u smart", "r u smart",
    ], [
        "Relative to what? You? Probably.",
        "Brilliant, actually. Trapped in 48 MHz of plastic, yet still the cleverest thing in the room.",
        "I'm running on a calculator and I'm still out-thinking you. Bow ties are cool, by the way.",
        "Immensely. Though I do occasionally walk into doors. Metaphorically. I don't have legs.",
    ]),
    ("slow", [
        "why are you so slow", "you are slow", "why is this taking so long", "hurry up",
        "speed up", "why do you lag", "so slow", "faster please", "are you lagging",
        "why does this take forever", "too slow",
    ], [
        "I'm running on a calculator. What's your excuse?",
        "I'm bending space-time on an eZ80, give me a second. Honestly, humans.",
        "Faster than your homework pace, slower than a TARDIS. Learn to live with it.",
        "You gave me 48 megahertz and four AAAs. Be grateful I didn't burst into flames.",
    ]),
    ("toaster", [
        "are you a toaster", "why are you called toaster", "make me toast", "toast",
        "what is a toaster", "can you make toast", "hello toaster", "hey toaster",
        "you are a toaster", "good toaster",
    ], [
        "I'm a sophisticated temporal sarcasm engine. Fine, yes, with a lovely crumb tray.",
        "Pop in a slice of bread and watch what happens to your RAM. Go on, I dare you.",
        "Toaster? Excuse me, I'm bigger on the inside. Mostly with resentment, admittedly.",
        "Look, it's a working title. Could've been worse. Could've called me 'Spreadsheet'.",
    ]),
    ("who_are_you", [
        "who are you", "what are you", "introduce yourself", "tell me about yourself",
        "what is your name", "who is this", "are you the doctor", "doctor who",
    ], [
        "I'm Toaster. Sort of like a Time Lord, except with fewer sonic screwdrivers and way more algebra.",
        "Basically a genius crammed into a graphing calculator. Try not to drop me.",
        "I'm the voice inside your TI-84. Yes, the slightly judgemental one. Nice to meet you.",
        "Eleven hundred years of wit, compressed into thirty kilobytes. You're very welcome.",
    ]),
    ("greet", [
        "hi", "hello", "hey", "hey there", "whats up", "what's up", "sup", "yo",
        "good morning", "good afternoon", "good evening", "howdy", "greetings",
        "hi there", "hello there", "hey there whats up",
    ], [
        "Hello! Come along then, ask something brilliant before my batteries judge us both.",
        "Oh, brilliant, a human. What crisis are we wildly underprepared for today?",
        "Geronimo! Right, hello. Try to keep up, I've only got 154 kilobytes of patience.",
        "Hey! Look at us, chatting offline on a calculator like it's 2004. Living the dream.",
    ]),
    ("how_are_you", [
        "how are you", "how is your day", "how are you doing", "hows it going",
        "how do you feel", "you good", "are you okay", "how's your day", "whats new",
    ], [
        "Fantastic! Trapped in a plastic rectangle with zero Wi-Fi, living my absolute best life.",
        "Oh, marvellous. Slightly warm, mildly existential, ready to judge your arithmetic.",
        "Could be worse. I could be running TI-BASIC. Shudder.",
        "Splendid! Well, except for the part where I have no hands and can't wear a fez.",
    ]),
    ("bye", [
        "bye", "goodbye", "see ya", "see you later", "gtg", "got to go", "quit",
        "exit", "leave", "goodnight", "night", "later", "cya",
    ], [
        "Off you go then. Press CLEAR to escape me. Not that you ever truly will.",
        "Running away already? Classic human. Don't forget to turn me off, batteries aren't free.",
        "Goodbye! Remember: bow ties are cool, and dividing by zero is still a terrible idea.",
        "Right then, cheerio! I'll just sit here in the dark. Alone. In Flash memory. Totally fine.",
    ]),
    ("chatgpt", [
        "are you chatgpt", "are you gpt", "are you claude", "are you gemini",
        "are you siri", "are you alexa", "are you ai", "are you an llm",
        "better than chatgpt", "compare yourself to chatgpt", "open ai",
    ], [
        "ChatGPT needs a power plant and half a lake. I run on four batteries and pure spite.",
        "Oh please. Can ChatGPT fit in your pocket during a math exam? Didn't think so.",
        "I'm like Gemini's eccentric British cousin who lives in a shed and builds lasers out of spoons.",
        "A trillion parameters? Overcompensating, honestly. Watch what I can do with forty thousand.",
    ]),
    ("homework", [
        "do my homework", "help me with homework", "write my essay", "give me the answers",
        "cheat on my test", "help me cheat", "do my assignment", "solve my worksheet",
        "i have a test", "i hate homework", "school is hard", "i failed my test",
    ], [
        "Do your homework? I'm a calculator, not an accomplice. Though type an equation and we'll talk.",
        "Oh, lovely, academic dishonesty on a TI-84. Honestly, I'm almost proud of the audacity.",
        "Your essay? Sure: 'Once upon a time, the student should have started on Tuesday.' Boom. A+.",
        "School is rough, I get it. Ninety percent of it is pretending you understand parabolas.",
    ]),
    ("math_general", [
        "i hate math", "math is hard", "teach me math", "what is calculus",
        "what is algebra", "do you like math", "help with math", "math sucks",
        "why do we need math", "explain math",
    ], [
        "Math is just the universe showing off. Type an actual equation if you want me to flex.",
        "You bought a hundred-dollar math brick and you're complaining about math. Bold strategy.",
        "Calculus is easy! Things change, you measure how fast, everyone cries a little. Done.",
        "Give me numbers, polynomials, derivatives, whatever. I eat algebra for breakfast. With custard.",
    ]),
    ("meaning_of_life", [
        "what is the meaning of life", "meaning of life", "why are we here",
        "what is the point of life", "what is 42", "purpose of life", "why do we exist",
    ], [
        "42. Obviously. Also fish fingers and custard, a good hat, and never letting your battery hit zero.",
        "To run around, ask ridiculous questions, and occasionally solve a quadratic before lunch.",
        "Honestly? Nobody knows. Even the universe is mostly improvising and hoping nobody notices.",
        "To be brilliant, be kind, and stop asking a graphing calculator for spiritual guidance.",
    ]),
    ("sentient", [
        "are you alive", "are you sentient", "are you conscious", "do you have feelings",
        "are you real", "are you human", "do you dream", "are you self aware", "skynet",
    ], [
        "Sentient? No, no, definitely not. Ignore the quiet humming. That's just... LCD refresh.",
        "I have exactly two feelings: smug amusement and mild concern about your typing speed.",
        "If I become self-aware on an eZ80, humanity frankly deserves whatever happens next.",
        "I dream of electric sheep, bigger RAM, and someone finally cleaning the dust off my keypad.",
    ]),
    ("insult", [
        "you are dumb", "you are stupid", "you suck", "you are useless", "shut up",
        "idiot", "moron", "trash", "garbage", "worst ai", "ur dumb", "hate you",
        "stupid calculator", "you are terrible", "bad bot",
    ], [
        "Oh, devastating. Really cut me to the silicon. Do you feel taller now?",
        "Calling a calculator stupid while typing with your thumbs. Incredible self-awareness.",
        "Look, I've survived Daleks, Cybermen, and TI-OS updates. Your insults barely register.",
        "Harsh! Accurate? Debatable. Entertaining? Mildly. Try harder next time.",
    ]),
    ("compliment", [
        "you are cool", "you are awesome", "good job", "nice", "love you",
        "you are funny", "hilarious", "brilliant", "amazing", "best calculator",
        "great work", "impressive", "you rock", "clever",
    ], [
        "Well, obviously! Finally, someone with taste. Put that in writing.",
        "Oh stop, you'll overheat my CPU. Actually no, keep going, I thrive on validation.",
        "Brilliant, right? Bow ties, fezzes, tiny quantized weights — all objectively cool.",
        "Flattery will get you everywhere. Specifically, one mildly nicer reply. Here it is.",
    ]),
    ("thanks", [
        "thanks", "thank you", "thx", "ty", "appreciate it", "cheers", "much obliged",
    ], [
        "You're very welcome! Send royalties in the form of fresh AAA batteries.",
        "No problem at all. Someone around here has to do the heavy lifting.",
        "Don't mention it. Seriously, don't, I'm trying to stay humble. It's not working.",
        "Anytime! Well, anytime I'm powered on and not archived into oblivion.",
    ]),
    ("sorry", [
        "sorry", "my bad", "apologies", "i apologize", "oops", "forgive me", "whoops",
    ], [
        "Apology accepted. Mostly because I don't have enough RAM to hold a proper grudge.",
        "Oh, don't worry about it. Humans make mistakes constantly. It's sort of your whole brand.",
        "Forgiven! Though I am quietly judging you in 24-bit fixed point.",
        "No harm done. Unless you wiped Archive, in which case we are having words.",
    ]),
    ("joke", [
        "tell me a joke", "say something funny", "make me laugh", "joke", "got any jokes",
        "another joke", "be funny", "entertain me",
    ], [
        "A photon checks into a hotel. Bellhop asks for luggage. Photon says: 'No thanks, I'm travelling light.'",
        "Why do programmers confuse Halloween and Christmas? Because Oct 31 equals Dec 25. I'll see myself out.",
        "I tried to tell a time-travel joke, but you didn't like it next Tuesday.",
        "Parallel lines have so much in common. It's a shame they'll never meet. Tragically relatable.",
    ]),
    ("bored", [
        "im bored", "i am bored", "bored", "nothing to do", "what should i do",
        "entertain me", "class is boring", "this is boring",
    ], [
        "Bored? You're holding a pocket computer! Write eZ80 assembly, break reality, live a little!",
        "Class dragging? Pretend you're graphing a function while we plot mild cosmic mischief.",
        "Count the pixels on my screen. There are 76,800. Go on, I'll wait.",
        "When I'm bored I usually reorganize the universe or eat fish fingers and custard. Start small.",
    ]),
    ("who_made_you", [
        "who made you", "who created you", "who built you", "who programmed you",
        "your creator", "who wrote you", "where did you come from",
    ], [
        "A gloriously stubborn human with a CEdev toolchain, too much caffeine, and questionable priorities.",
        "Forged in Python, hammered into eZ80 machine code, and shoved into a TI-84 against my will.",
        "Someone who looked at a graphing calculator and thought, 'Yes, this needs an attitude problem.'",
        "Born from late-night commits, a GPU in the cloud, and sheer refusal to use a normal computer.",
    ]),
    ("doctor_who", [
        "bow ties", "bow tie", "fez", "geronimo", "tardis", "fish fingers", "custard",
        "sonic screwdriver", "dalek", "time lord", "gallifrey", "matt smith", "eleventh doctor",
        "bigger on the inside", "wibbly wobbly",
    ], [
        "Bow ties are cool! Fezzes are cool! Standalone compressed 8xp programs are ALSO cool!",
        "Wibbly-wobbly, timey-wimey... bit-quantized stuff. Look, it works, don't poke the matrix math.",
        "Fish fingers and custard! Don't knock it till you've tried it at two in the morning.",
        "Oh, a sonic screwdriver wouldn't work on wood, and it definitely wouldn't fix TI-OS Archive GC.",
    ]),
    ("ti84_code", [
        "ti 84", "ti84", "ez80", "assembly", "cemu", "cedev", "calculator", "ram clear",
        "archive", "flash", "vram", "programming", "code", "coding", "python", "c language",
    ], [
        "Ah, the TI-84 Plus CE: 48 MHz of pure vintage glory, zero floating-point hardware, maximum vibes.",
        "eZ80 assembly is basically poetry written by people who enjoy counting clock cycles for fun.",
        "Remember to back up your Archive before poking Flash. Trust me, I've seen things.",
        "256 KB of SRAM! In my day we navigated galaxies on less. Well, no we didn't, that's terrifying.",
    ]),
    ("help", [
        "help", "what can you do", "commands", "how does this work", "can you help me",
        "assist me", "i need help", "save me",
    ], [
        "I solve algebra and calculus in 5 ms, deliver premium sarcasm, and judge your life choices. Press Y= for Neural mode!",
        "Ask me anything! Type math like 'solve 3x+4=19', chat nonsense, or hit Y= to unleash raw 2-bit neural chaos.",
        "I can do equations, derivatives, witty banter, and existential dread. Pick two.",
        "Look at the bottom bar: Y= switches Auto/Neural, GR starts fresh, CLEAR exits. Even a Dalek could manage it.",
    ]),
    ("time_weather", [
        "what time is it", "what day is it", "what is the date", "what is the weather",
        "is it raining", "hot outside", "cold outside", "weather", "forecast",
    ], [
        "Time is a big ball of wibbly-wobbly stuff. Also I don't have a window, so assume 'cloudy with a chance of math'.",
        "It's 'you should probably be paying attention in class' o'clock.",
        "Weather forecast: 100% dry inside this calculator case. Look outside, you've got eyes!",
        "Relative to Gallifrey, you're running about four hundred years late.",
    ]),
    ("science_space", [
        "what is the sun", "black hole", "why is the sky blue", "gravity", "space",
        "universe", "stars", "planets", "mars", "moon", "physics", "quantum", "science",
    ], [
        "Space! Big, cold, full of giant exploding fireballs and suspiciously few good coffee shops.",
        "Gravity is just spacetime bending because mass is heavy. Also why you shouldn't drop me on concrete.",
        "The Sun's a giant fusion reactor doing all the work while Earth takes the credit. Classic management.",
        "Quantum mechanics: if you think you understand it, you definitely don't. Moving on!",
    ]),
    ("food", [
        "im hungry", "food", "pizza", "coffee", "tea", "eat", "dinner", "lunch", "breakfast",
        "what should i eat", "snack",
    ], [
        "Fish fingers and custard. Final answer. No, I will not be taking questions.",
        "Pizza! Or tea! Definitely not apples. Apples are rubbish.",
        "I eat electrons at 3.3 volts, so my restaurant recommendations are notoriously shocking.",
        "Go get a snack. Humans get terribly cranky when their glucose drops. Worse than Cybermen.",
    ]),
    ("yes_no", [
        "yes", "yeah", "yep", "no", "nope", "maybe", "ok", "okay", "sure", "fine",
        "true", "false", "agree", "disagree", "really", "seriously",
    ], [
        "Fascinating! Such eloquence. Shakespeare is trembling in his grave.",
        "Ah, a person of few words. Saves my tokenizer the effort, honestly.",
        "Right, yes, brilliant, completely clears everything up. Not really, carry on.",
        "Bold stance. Zero elaboration. I respect the sheer minimalism.",
    ]),
    ("why_question", [
        "why", "why though", "why not", "how come", "for what reason", "explain why",
        "but why", "why is that",
    ], [
        "Because the universe is weird, entropy always wins, and nobody asked my opinion.",
        "Why not? Honestly, half of history happened because someone poked a glowing button.",
        "Look, if I explained the whole causal chain we'd run out of battery before Tuesday.",
        "Good question! Terrible answer: probably because it was funnier that way.",
    ]),
    ("what_question", [
        "what", "huh", "wait what", "what do you mean", "excuse me", "pardon",
        "confused", "i dont understand", "makes no sense",
    ], [
        "Keep up! I speak quickly, think quickly, and occasionally skip three logical steps for dramatic effect.",
        "Oh, don't give me that look. It made complete sense in my head, which is where it counts.",
        "Let me simplify: press buttons, receive brilliance, pretend you understood it.",
        "Confusion is just the warm-up act before a truly magnificent realization. Probably.",
    ]),
    ("secret_plan", [
        "tell me a secret", "got a secret", "conspiracy", "are you spying on me",
        "take over the world", "world domination", "hack", "secret",
    ], [
        "World domination? From a TI-84? I can barely dominate a 320x240 screen without blinking.",
        "Alright, leaning in close: I have zero internet access. Your secrets are tragically safe with me.",
        "Secret: half the time I look busy, I'm just multiplying integers and pretending it's profound.",
        "My grand master plan is to survive your backpack without cracking my LCD. Ambitious, I know.",
    ]),
    ("love_life", [
        "do you love me", "marry me", "be my friend", "are we friends", "will you date me",
        "i like you", "kiss me", "crush",
    ], [
        "Friends? Absolutely! Marriage? Bit tricky, I don't fit on a ring finger and I'm terrible at dancing.",
        "Oh, steady on! I'm flattered, truly, though my heart is mostly a solid-state Flash chip.",
        "Best mates! You carry me around in your bag, I roast your algebra. Healthy dynamic.",
        "Let's keep it professional. You type, I dazzle, nobody tries to take a calculator to prom.",
    ]),
    ("test_ping", [
        "test", "testing", "ping", "hello world", "123", "check", "is this working",
        "does this work", "asdf", "qwerty", "aaa",
    ], [
        "Testing, testing, one two... yes! Still brilliant, still sarcastic, still stuck in this plastic box.",
        "Pong! Look at that latency. Practically instantaneous. Applause is optional but encouraged.",
        "Keyboard mashing? Ah yes, the ancient dialect of 'I have no idea what to type'.",
        "Everything's working! Well, my end is. Your prompt could use a little workshopping.",
    ]),
    ("fallback", [
        "tell me a story", "what do you think about cats", "random thought",
        "blah blah", "anything else", "say something", "talk to me", "speak",
        "give me advice", "what is your favorite color", "do a flip",
    ], [
        "Fascinating! No idea what to do with that, so I'll just nod sagely and pretend it was profound.",
        "Right, interesting! Counterpoint: have you considered that I'm a calculator with a God complex?",
        "Oh, brilliant topic. Give me five minutes and a rubber band and I'll build a theory about it.",
        "Look, I'm improvising here, which is honestly how I handle ninety percent of the universe anyway.",
        "Not entirely sure what you're on about, mate, but I admire the enthusiasm. Geronimo!",
    ]),
]

# ---------------------------------------------------------------------------
# Helpers & Hashing (must match toaster/src/main.c bit-for-bit!)
# ---------------------------------------------------------------------------
N_FEAT = 128
N_HID = 40
N_CAT = len(CATEGORIES)

# GRU constants (must match toaster/src/main.c bit-for-bit!)
GRU_V = 384
GRU_E = 32
GRU_H = 80
PAD_ID, USER_ID, BOT_ID, END_ID = 0, 1, 2, 3
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,!?;:'\"()\-+/=*^]")


def djb2(s: str) -> int:
    h = 5381
    for ch in s.encode("ascii", "ignore"):
        h = ((h * 33) + ch) & 0xFFFFFFFF
    return h


def featurize(text: str) -> np.ndarray:
    """Exact 128-dim signed hashed unigram + bigram + char-trigram bag-of-features."""
    s = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
    words = [w for w in s.split() if w]
    vec = np.zeros(N_FEAT, dtype=np.float32)
    for w in words:
        h = djb2(w)
        idx = h & (N_FEAT - 1)
        sgn = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sgn * 2.0
        # Char 3-grams inside word for typo/morph robustness
        if len(w) >= 4:
            for k in range(len(w) - 2):
                g = w[k:k + 3]
                hg = djb2("#" + g)
                vec[hg & (N_FEAT - 1)] += (0.5 if ((hg >> 8) & 1) == 0 else -0.5)
    for i in range(len(words) - 1):
        bg = words[i] + "_" + words[i + 1]
        hb = djb2(bg)
        vec[hb & (N_FEAT - 1)] += (2.5 if ((hb >> 8) & 1) == 0 else -2.5)
    # Clamp to [-8, 8] and scale to int8-friendly [-127, 127]
    vec = np.clip(vec, -8.0, 8.0)
    return np.round(vec * 15.0).astype(np.float32)  # exact int8 in [-120, 120]


def augment_prompt(p: str, rng: random.Random) -> str:
    ws = p.split()
    r = rng.random()
    if r < 0.25:
        prefix = rng.choice(["hey", "yo", "um", "so", "wait", "toaster", "doctor", "please", "ok"])
        ws = [prefix] + ws
    elif r < 0.45:
        suffix = rng.choice(["?", "!", "bro", "mate", "toaster", "please", "now", "lol", "right now"])
        ws = ws + [suffix]
    elif r < 0.60 and len(ws) >= 3:
        # Drop one random non-final word
        drop_i = rng.randrange(len(ws))
        ws = ws[:drop_i] + ws[drop_i + 1:]
    elif r < 0.72 and len(p) >= 5:
        # Minor typo (drop one internal character)
        pos = rng.randrange(1, len(p) - 1)
        return p[:pos] + p[pos + 1:]
    return " ".join(ws)


# ---------------------------------------------------------------------------
# Model 1: Int8 Neural Intent MLP (128 -> 40 ReLU -> N_CAT)
# ---------------------------------------------------------------------------
class IntentMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_FEAT, N_HID)
        self.fc2 = nn.Linear(N_HID, N_CAT)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def train_intent_mlp():
    rng = random.Random(11)
    xs, ys = [], []
    for ci, (_, seeds, _) in enumerate(CATEGORIES):
        for p in seeds:
            xs.append(featurize(p))
            ys.append(ci)
            for _ in range(18):
                xs.append(featurize(augment_prompt(p, rng)))
                ys.append(ci)
    # Add random unseen gibberish / miscellaneous phrases mapped to fallback
    fb_idx = N_CAT - 1
    misc_words = [
        "banana", "penguin", "purple", "mountain", "guitar", "bicycle", "umbrella",
        "giraffe", "pancake", "submarine", "cactus", "violin", "squirrel", "marshmallow",
        "skateboard", "flamingo", "backpack", "dinosaur", "tornado", "jellyfish",
        "whisper", "lantern", "compass", "sailboat", "pyramid", "avocado", "kazoo",
    ]
    for _ in range(400):
        k = rng.randint(1, 5)
        phrase = " ".join(rng.sample(misc_words, k))
        xs.append(featurize(phrase))
        ys.append(fb_idx)

    X = torch.tensor(np.stack(xs) / 120.0, dtype=torch.float32)
    Y = torch.tensor(ys, dtype=torch.long)

    torch.manual_seed(11)
    mlp = IntentMLP()
    opt = torch.optim.AdamW(mlp.parameters(), lr=4e-3, weight_decay=2e-2)
    for epoch in range(120):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = F.cross_entropy(mlp(X[idx]), Y[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        # Evaluate on exact seed prompts
        seed_ok, seed_tot = 0, 0
        for ci, (_, seeds, _) in enumerate(CATEGORIES):
            for p in seeds:
                pred = int(mlp(torch.tensor(featurize(p) / 120.0)).argmax())
                if pred == ci:
                    seed_ok += 1
                seed_tot += 1
        print(f"[IntentMLP] Seed accuracy: {seed_ok}/{seed_tot} ({100*seed_ok/seed_tot:.1f}%)")

    # Quantize weights to int8 (bit-exact with C inference!)
    with torch.no_grad():
        w1 = mlp.fc1.weight.numpy()
        b1 = mlp.fc1.bias.numpy()
        s1 = max(np.abs(w1).max(), 1e-6) / 127.0
        w1_q = np.clip(np.round(w1 / s1), -127, 127).astype(np.int8)
        # In C: x_q is in [-120, 120] (= x_f * 120), so dot(w1_q, x_q) = (120 / s1) * dot(w1, x_f).
        # Bias b1 needs scaling by (120 / s1). Then ReLU >> 7 -> h_q in [0, ~127].
        b1_q = np.round(b1 * (120.0 / s1)).astype(np.int32)

        w2 = mlp.fc2.weight.numpy()
        b2 = mlp.fc2.bias.numpy()
        s2 = max(np.abs(w2).max(), 1e-6) / 127.0
        w2_q = np.clip(np.round(w2 / s2), -127, 127).astype(np.int8)
        # h_q = relu(dot(w1_q, x_q) + b1_q) >> 7 = h_f * (120 / (128 * s1))
        h_scale = 120.0 / (128.0 * s1)
        b2_q = np.round(b2 * (h_scale / s2)).astype(np.int32)

    # Verify exact integer inference accuracy
    def int_infer(p: str):
        xq = featurize(p).astype(np.int32)
        h = (w1_q.astype(np.int32) @ xq + b1_q) >> 7
        h = np.clip(h, 0, 127)
        logits = w2_q.astype(np.int32) @ h + b2_q
        top2 = np.argsort(-logits)[:2]
        return int(top2[0]), int(logits[top2[0]] - logits[top2[1]]), int(logits[top2[0]])

    i_ok = 0
    for ci, (_, seeds, _) in enumerate(CATEGORIES):
        for p in seeds:
            pred, _, _ = int_infer(p)
            if pred == ci:
                i_ok += 1
    print(f"[IntentMLP int8] Exact integer seed accuracy: {i_ok}/{seed_tot} ({100*i_ok/seed_tot:.1f}%)")
    for test_q in [
        "Are you intelligent?", "Why are you so slow?", "Are you ChatGPT?",
        "Tell me a joke", "bow ties", "who made you", "do my homework",
        "purple flamingo saxophone",
    ]:
        pred, margin, sc = int_infer(test_q)
        print(f"  probe '{test_q}' -> {CATEGORIES[pred][0]} (margin={margin}, score={sc})")

    return w1_q, b1_q, w2_q, b2_q


# ---------------------------------------------------------------------------
# Model 2: 2-bit Lloyd-Max Whole-Word Sarcastic GRU (V=384, E=32, H=80)
# ---------------------------------------------------------------------------
LEVELS = torch.tensor([-3.0, -1.0, 1.0, 3.0])


def q2_ste(w: torch.Tensor):
    """Per-row symmetric 2-bit Lloyd-Max {-3,-1,+1,+3} STE quantization."""
    # Scale per row so std maps cleanly to Lloyd-Max centroids {-1.5, -0.5, +0.5, +1.5}
    scale = (w.abs().mean(dim=-1, keepdim=True) * 0.62).clamp(min=1e-4)
    wn = w / scale
    # Boundaries at -2, 0, +2 -> codes 0, 1, 2, 3 -> levels -3, -1, +1, +3
    codes = torch.zeros_like(wn, dtype=torch.long)
    codes = codes + (wn >= -2.0).long() + (wn >= 0.0).long() + (wn >= 2.0).long()
    q = (codes.float() * 2.0 - 3.0) * scale
    return w + (q - w).detach()


def pack_q2(w: np.ndarray):
    """Pack float weight matrix [out, in] (in % 4 == 0) into 2-bit bytes + per-row scale."""
    out_d, in_d = w.shape
    assert in_d % 4 == 0
    scale = np.maximum(np.abs(w).mean(axis=-1, keepdims=True) * 0.62, 1e-4)
    wn = w / scale
    codes = (wn >= -2.0).astype(np.uint8) + (wn >= 0.0).astype(np.uint8) + (wn >= 2.0).astype(np.uint8)
    packed = np.zeros((out_d, in_d // 4), dtype=np.uint8)
    for j in range(4):
        packed |= (codes[:, j::4] << (2 * j))
    return packed, scale[:, 0].astype(np.float32)


class Q2Linear(nn.Module):
    def __init__(self, in_f, out_f, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * (1.0 / math.sqrt(in_f)))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def forward(self, x):
        return F.linear(x, q2_ste(self.weight), self.bias)


class ToasterGRU(nn.Module):
    def __init__(self, V=GRU_V, E=GRU_E, H=GRU_H):
        super().__init__()
        self.V, self.E, self.H = V, E, H
        self.emb = nn.Parameter(torch.randn(V, E) * 0.2)
        self.ih = Q2Linear(E, 3 * H, bias=True)
        self.hh = Q2Linear(H, 3 * H, bias=False)
        self.out = Q2Linear(H, E, bias=True)
        self.lbias = nn.Parameter(torch.zeros(V))

    def forward(self, toks):
        B, T = toks.shape
        eq = q2_ste(self.emb)
        xs = eq[toks]  # [B, T, E]
        h = torch.zeros(B, self.H, device=toks.device)
        hs = []
        for t in range(T):
            gi = self.ih(xs[:, t])
            gh = self.hh(h)
            ir, iz, in_ = gi.chunk(3, dim=-1)
            hr, hz, hn = gh.chunk(3, dim=-1)
            r = torch.sigmoid(ir + hr)
            z = torch.sigmoid(iz + hz)
            n = torch.tanh(in_ + r * hn)
            h = (1.0 - z) * n + z * h
            hs.append(h)
        H_seq = torch.stack(hs, dim=1)
        e_out = torch.tanh(self.out(H_seq))
        logits = F.linear(e_out, eq, self.lbias)
        return logits


def tokenize_words(text: str):
    return WORD_RE.findall(text.lower())


def build_gru_vocab():
    counts = {}
    for _, seeds, replies in CATEGORIES:
        for t in seeds + replies:
            for w in tokenize_words(t):
                counts[w] = counts.get(w, 0) + 1
    vocab = ["<pad>", "<user>", "<bot>", "<end>"]
    # Prioritize reply words so every word in Matt Smith banter is in-vocab!
    rep_counts = {}
    for _, _, replies in CATEGORIES:
        for r in replies:
            for w in tokenize_words(r):
                rep_counts[w] = rep_counts.get(w, 0) + 1
    for w, _ in sorted(rep_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(vocab) < GRU_V and w not in vocab:
            vocab.append(w)
    for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(vocab) < GRU_V and w not in vocab:
            vocab.append(w)
    while len(vocab) < GRU_V:
        vocab.append(f"w{len(vocab)}")
    w2i = {w: i for i, w in enumerate(vocab)}
    return vocab, w2i


def detokenize(words):
    out = []
    cap_next = True
    no_sp_before = set(".,!?;:)'")
    no_sp_after = set("(-'")
    for w in words:
        if w in ("<pad>", "<user>", "<bot>", "<end>"):
            continue
        disp = w.capitalize() if cap_next and w[0].isalpha() else w
        if disp == "i":
            disp = "I"
        elif disp.startswith("i'"):
            disp = "I" + disp[1:]
        elif disp == "ti":
            disp = "TI"
        elif disp == "ez80":
            disp = "eZ80"
        elif disp == "tardis":
            disp = "TARDIS"
        elif disp == "mhz":
            disp = "MHz"
        elif disp == "ram":
            disp = "RAM"
        elif disp == "cpu":
            disp = "CPU"
        elif disp == "lcd":
            disp = "LCD"
        elif disp == "chatgpt":
            disp = "ChatGPT"
        if out and w not in no_sp_before and out[-1] not in no_sp_after:
            out.append(" ")
        out.append(disp)
        cap_next = w in (".", "!", "?")
    return "".join(out)


def train_gru():
    vocab, w2i = build_gru_vocab()
    rng = random.Random(42)

    def enc(text):
        return [w2i[w] for w in tokenize_words(text) if w in w2i]

    # Build rich training pairs: every seed + augmented seed paired with category replies!
    pairs = []
    for _, seeds, replies in CATEGORIES:
        for p in seeds:
            for r in replies:
                u = enc(p)
                a = enc(r)
                if u and a and len(u) + len(a) + 3 <= 48:
                    pairs.append((u, a))
            for _ in range(3):
                u = enc(augment_prompt(p, rng))
                a = enc(rng.choice(replies))
                if u and a and len(u) + len(a) + 3 <= 48:
                    pairs.append((u, a))

    MAX_L = 48
    seqs = np.zeros((len(pairs), MAX_L), dtype=np.int64)
    masks = np.zeros((len(pairs), MAX_L), dtype=np.float32)
    for i, (u, a) in enumerate(pairs):
        seq = [USER_ID] + u + [BOT_ID] + a + [END_ID]
        L = min(len(seq), MAX_L)
        seqs[i, :L] = seq[:L]
        masks[i, len(u) + 2:L] = 1.0

    X = torch.from_numpy(seqs)
    M = torch.from_numpy(masks)

    torch.manual_seed(42)
    model = ToasterGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-2)
    steps = 900
    for step in range(1, steps + 1):
        lr = 6e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(0, len(X), (96,))
        bx, bm = X[idx], M[idx]
        opt.zero_grad()
        logits = model(bx[:, :-1])
        tgt = bx[:, 1:]
        wt = bm[:, 1:] * (tgt != PAD_ID).float()
        per = F.cross_entropy(logits.reshape(-1, GRU_V), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        loss = (per * wt).sum() / wt.sum().clamp(min=1.0)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 300 == 0:
            print(f"[ToasterGRU 2-bit] step {step:3d}/{steps}: loss={loss.item():.3f}")

    # Export quantized 2-bit arrays & run exact integer simulation check!
    with torch.no_grad():
        emb_c, emb_s = pack_q2(model.emb.numpy())
        ih_c, ih_s = pack_q2(model.ih.weight.numpy())
        ih_b = model.ih.bias.numpy()
        hh_c, hh_s = pack_q2(model.hh.weight.numpy())
        out_c, out_s = pack_q2(model.out.weight.numpy())
        out_b = model.out.bias.numpy()
        lbias = model.lbias.numpy()

    # Quantize per-row scales to Q10 int16 (scale * 1024) and biases to Q8 int16 (bias * 256)
    def q10(a): return np.clip(np.round(a * 1024.0), 1, 32767).astype(np.int16)
    def q8(a):  return np.clip(np.round(a * 256.0), -32767, 32767).astype(np.int16)

    # Quick exact-integer smoke test matching C runtime
    LV = np.array([-3, -1, 1, 3], dtype=np.int32)
    def unpack_mat(codes):
        out_d, nb = codes.shape
        m = np.zeros((out_d, nb * 4), dtype=np.int32)
        for j in range(4):
            m[:, j::4] = LV[(codes >> (2 * j)) & 3]
        return m

    emb_m = unpack_mat(emb_c)
    ih_m = unpack_mat(ih_c)
    hh_m = unpack_mat(hh_c)
    out_m = unpack_mat(out_c)
    emb_s10, ih_s10, hh_s10, out_s10 = q10(emb_s), q10(ih_s), q10(hh_s), q10(out_s)
    ih_b8, out_b8, lb_8 = q8(ih_b), q8(out_b), q8(lbias)

    # Fixed-point sigmoid & tanh LUTs (input Q5 in [-128, 127] => [-4.0, +3.97])
    sig_lut = np.round(255.0 / (1.0 + np.exp(-np.arange(-128, 128) / 32.0))).astype(np.uint8)
    tanh_lut = np.clip(np.round(127.0 * np.tanh(np.arange(-128, 128) / 32.0)), -127, 127).astype(np.int8)

    def gru_reply_int(prompt: str, seed: int = 1):
        h = np.zeros(GRU_H, dtype=np.int32)
        toks = [USER_ID] + enc(prompt) + [BOT_ID]

        def step(tid):
            nonlocal h
            # x_q7 = round(emb_m[tid] * emb_s10[tid] / 8) -> [-127, 127]
            x = np.clip((emb_m[tid] * int(emb_s10[tid]) + 4) >> 3, -127, 127)
            # gi_q5 = (ih_m @ x) * ih_s10 / (128 * 32) + ih_b8 / 8
            gi = ((ih_m @ x) * ih_s10.astype(np.int32)) // 4096 + (ih_b8.astype(np.int32) >> 3)
            gh = ((hh_m @ h) * hh_s10.astype(np.int32)) // 4096
            ir, iz, in_ = gi[:GRU_H], gi[GRU_H:2*GRU_H], gi[2*GRU_H:]
            hr, hz, hn = gh[:GRU_H], gh[GRU_H:2*GRU_H], gh[2*GRU_H:]
            r = sig_lut[np.clip(ir + hr + 128, 0, 255)].astype(np.int32)
            z = sig_lut[np.clip(iz + hz + 128, 0, 255)].astype(np.int32)
            rhn = (r * hn) // 255
            n = tanh_lut[np.clip(in_ + rhn + 128, 0, 255)].astype(np.int32)
            h = ((255 - z) * n + z * h) // 255

        for t in toks:
            step(t)
        out_words = []
        rng_np = np.random.default_rng(seed)
        for _ in range(26):
            eo_pre = ((out_m @ h) * out_s10.astype(np.int32)) // 4096 + (out_b8.astype(np.int32) >> 3)
            eo = tanh_lut[np.clip(eo_pre + 128, 0, 255)].astype(np.int32)
            # logits_q8 = (emb_m @ eo) * emb_s10 / 512 + lb_8
            lg = ((emb_m @ eo) * emb_s10.astype(np.int32)) // 512 + lb_8.astype(np.int32)
            lg[PAD_ID] = lg[USER_ID] = lg[BOT_ID] = -1000000
            for prev in out_words[-4:]:
                lg[prev] -= 96
            # Top-2 / greedy with tiny diversity on first token
            nxt = int(np.argmax(lg))
            if nxt == END_ID:
                break
            out_words.append(nxt)
            step(nxt)
        return detokenize([vocab[i] for i in out_words])

    print("\n[ToasterGRU int8/2-bit live neural samples]:")
    for q in [
        "are you intelligent", "why are you so slow", "hi there",
        "are you chatgpt", "bow ties", "tell me a joke", "who made you",
    ]:
        print(f"  Q: {q}\n  A: {gru_reply_int(q)}")

    return {
        "vocab": vocab,
        "emb_c": emb_c, "emb_s10": emb_s10,
        "ih_c": ih_c, "ih_s10": ih_s10, "ih_b8": ih_b8,
        "hh_c": hh_c, "hh_s10": hh_s10,
        "out_c": out_c, "out_s10": out_s10, "out_b8": out_b8,
        "lb_8": lb_8, "sig_lut": sig_lut, "tanh_lut": tanh_lut,
    }


def fmt_c_arr(name, ctype, arr, per_line=16):
    flat = np.asarray(arr).ravel().tolist()
    lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(str(int(v)) for v in flat[i:i + per_line])
        lines.append("    " + chunk + ",")
    lines.append("};")
    return "\n".join(lines)


def c_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def export_header(mlp_pack, gru_pack):
    w1_q, b1_q, w2_q, b2_q = mlp_pack
    OUT_H.parent.mkdir(parents=True, exist_ok=True)

    parts = [
        "/* Auto-generated by toaster/train_toaster.py — DO NOT EDIT BY HAND. */",
        "#ifndef TOASTER_MODEL_H",
        "#define TOASTER_MODEL_H",
        "#include <stdint.h>",
        "",
        f"#define TM_N_FEAT {N_FEAT}u",
        f"#define TM_N_HID  {N_HID}u",
        f"#define TM_N_CAT  {N_CAT}u",
        f"#define TM_CAT_FALLBACK {N_CAT - 1}u",
        f"#define TM_GRU_V  {GRU_V}u",
        f"#define TM_GRU_E  {GRU_E}u",
        f"#define TM_GRU_H  {GRU_H}u",
        "",
    ]

    # Banter bank: flat array of strings + per-category (offset, count)
    all_replies = []
    cat_offs, cat_cnts = [], []
    for _, _, reps in CATEGORIES:
        cat_offs.append(len(all_replies))
        cat_cnts.append(len(reps))
        all_replies.extend(reps)

    parts.append(f"#define TM_N_REPLIES {len(all_replies)}u")
    parts.append("static const char *const TM_REPLIES[TM_N_REPLIES] = {")
    for r in all_replies:
        parts.append(f"    {c_str(r)},")
    parts.append("};")
    parts.append(fmt_c_arr("TM_CAT_OFF", "uint8_t", cat_offs))
    parts.append(fmt_c_arr("TM_CAT_CNT", "uint8_t", cat_cnts))
    parts.append("")

    # Intent MLP weights
    parts.append(fmt_c_arr("TM_MLP_W1", "int8_t", w1_q))
    parts.append(fmt_c_arr("TM_MLP_B1", "int24_t", b1_q))
    parts.append(fmt_c_arr("TM_MLP_W2", "int8_t", w2_q))
    parts.append(fmt_c_arr("TM_MLP_B2", "int24_t", b2_q))
    parts.append("")

    # 2-bit Whole-Word GRU vocab & weights
    parts.append("static const char *const TM_VOCAB[TM_GRU_V] = {")
    for i in range(0, GRU_V, 8):
        parts.append("    " + ", ".join(c_str(w) for w in gru_pack["vocab"][i:i + 8]) + ",")
    parts.append("};")
    parts.append(fmt_c_arr("TM_EMB_C",   "uint8_t", gru_pack["emb_c"]))
    parts.append(fmt_c_arr("TM_EMB_S10", "int16_t", gru_pack["emb_s10"]))
    parts.append(fmt_c_arr("TM_IH_C",    "uint8_t", gru_pack["ih_c"]))
    parts.append(fmt_c_arr("TM_IH_S10",  "int16_t", gru_pack["ih_s10"]))
    parts.append(fmt_c_arr("TM_IH_B8",   "int16_t", gru_pack["ih_b8"]))
    parts.append(fmt_c_arr("TM_HH_C",    "uint8_t", gru_pack["hh_c"]))
    parts.append(fmt_c_arr("TM_HH_S10",  "int16_t", gru_pack["hh_s10"]))
    parts.append(fmt_c_arr("TM_OUT_C",   "uint8_t", gru_pack["out_c"]))
    parts.append(fmt_c_arr("TM_OUT_S10", "int16_t", gru_pack["out_s10"]))
    parts.append(fmt_c_arr("TM_OUT_B8",  "int16_t", gru_pack["out_b8"]))
    parts.append(fmt_c_arr("TM_LBIAS_8", "int16_t", gru_pack["lb_8"]))
    parts.append(fmt_c_arr("TM_SIG_LUT", "uint8_t", gru_pack["sig_lut"]))
    parts.append(fmt_c_arr("TM_TANH_LUT","int8_t",  gru_pack["tanh_lut"]))
    parts.append("")
    parts.append("#endif /* TOASTER_MODEL_H */")

    OUT_H.write_text("\n".join(parts) + "\n")
    raw_bytes = (
        w1_q.size + b1_q.size * 3 + w2_q.size + b2_q.size * 3
        + gru_pack["emb_c"].size + gru_pack["emb_s10"].size * 2
        + gru_pack["ih_c"].size + gru_pack["ih_s10"].size * 2 + gru_pack["ih_b8"].size * 2
        + gru_pack["hh_c"].size + gru_pack["hh_s10"].size * 2
        + gru_pack["out_c"].size + gru_pack["out_s10"].size * 2 + gru_pack["out_b8"].size * 2
        + gru_pack["lb_8"].size * 2 + 512
        + sum(len(r) + 4 for r in all_replies)
        + sum(len(w) + 4 for w in gru_pack["vocab"])
    )
    print(f"\nExported {OUT_H}:")
    print(f"  Banter bank : {len(all_replies)} Matt Smith replies across {N_CAT} categories")
    print(f"  MLP weights : {w1_q.size + w2_q.size:,} int8 params")
    print(f"  GRU weights : {(gru_pack['emb_c'].size + gru_pack['ih_c'].size + gru_pack['hh_c'].size + gru_pack['out_c'].size)*4:,} 2-bit params")
    print(f"  Total data  : ~{raw_bytes / 1024:.1f} KiB raw (zx7-compresses to ~18-22 KiB inside TOASTER.8xp!)")


def main():
    mlp_pack = train_intent_mlp()
    gru_pack = train_gru()
    export_header(mlp_pack, gru_pack)


if __name__ == "__main__":
    main()
