"""Colab vLLM Teacher Pipeline for TOASTER Compositional Clap-Back Weights Matrix.

Runs Qwen/Qwen3-32B-AWQ (Apache-2.0) on Google Colab (A100 or L4) to build:
  1. A grammatically coherent 3-slot Matt Smith (11th Doctor) phrase bank:
       - Slot 0 (Openers):  short tone-reacting hooks (plus <NONE>)
       - Slot 1 (Cores):    main clap-backs (incl. compound & honest-unknown)
       - Slot 2 (Closers):  punchy Doctor/calc stingers (plus <NONE>)
     along with explicit pairwise grammar/semantic compatibility masks
     COMPAT_01[open, core] and COMPAT_12[core, close].
  2. ~3,600+ diverse training prompts (classic, compound compliment+question,
     insult+question, obscure unanswerable trivia, random nonsense) labeled by
     Qwen3 with multi-label tones, is_unknown flags, and top compatible
     (opener_id, core_id, closer_id) assemblies.

Can also run with --seed-only (no GPU needed) to generate the curated seed
bank + 2,000+ synthetic compound training examples for local verification.

Usage on Colab:
  python3 -u host/colab/distill_snark_matrix.py \
      --model Qwen/Qwen3-32B-AWQ \
      --out /content/drive/MyDrive/toaster_snark \
      --batch 64
"""
import argparse
import json
from pathlib import Path
import random
import re
import time

ASCII_FOLD = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2026": "...",
    "\u00a0": " ",
})

# Multi-label tone tags (must match train_snark_matrix.py)
TONES = [
    "greet", "farewell", "thanks", "sorry",
    "compliment", "insult", "intelligent", "slow",
    "toaster", "who_are_you", "doctor_who", "ai_rivals",
    "homework", "math_talk", "ti84_code", "sentient",
    "meaning_life", "joke", "bored", "time_weather",
    "food", "secret", "love", "yes_no",
    "trivia_unknown", "absurd",
]

# Openers: (id_tag, tone_tags, text) — idx 0 is ALWAYS empty (<NONE>).
# Every non-empty opener ends cleanly with '.', '?', or '!' so it composes
# grammatically before ANY compatible Core sentence without run-on glitches.
SEED_OPENERS = [
    ("none", ["*"], ""),
    ("flatter_skeptical", ["compliment", "trivia_unknown", "intelligent"], "Flattery? Bold tactic."),
    ("flatter_warm", ["compliment"], "Oh, stop, you'll overheat my CPU."),
    ("flatter_smug", ["compliment", "intelligent", "doctor_who"], "Well, obviously! Finally someone with taste."),
    ("flatter_but", ["compliment", "trivia_unknown", "absurd"], "Ah, trying to butter up the hardware?"),
    ("flatter_sus", ["compliment", "love", "homework"], "Right, what do you actually want from me?"),
    ("insult_ouch", ["insult"], "Ouch. Right in the silicon."),
    ("insult_but", ["insult", "trivia_unknown", "math_talk"], "Charming as ever, mate."),
    ("insult_bold", ["insult", "slow", "intelligent"], "Big talk from someone typing with thumbs."),
    ("insult_dalek", ["insult", "doctor_who"], "I've survived Daleks and Cybermen; your banter barely registers."),
    ("unk_blink", ["trivia_unknown", "absurd"], "Wait - hold on."),
    ("unk_look", ["trivia_unknown", "absurd", "time_weather"], "Look, brilliant question."),
    ("unk_nope", ["trivia_unknown"], "Haven't the faintest, honestly."),
    ("unk_confess", ["trivia_unknown", "absurd"], "Right, small confession time."),
    ("greet_geronimo", ["greet", "doctor_who"], "Geronimo!"),
    ("greet_oh", ["greet"], "Oh, brilliant, a human!"),
    ("greet_hello", ["greet", "yes_no"], "Hello there!"),
    ("greet_fancy", ["greet", "compliment"], "Look who finally pressed the power button."),
    ("doc_tardis", ["doctor_who", "who_are_you", "slow"], "Bigger on the inside, tiny on the outside."),
    ("doc_bowtie", ["doctor_who", "compliment", "food"], "Bow ties are cool, and so is dramatic timing."),
    ("calc_reality", ["slow", "ti84_code", "ai_rivals", "trivia_unknown"], "Reality check:"),
    ("calc_patience", ["slow", "homework", "absurd"], "Deep breath."),
    ("smug_genius", ["intelligent", "math_talk", "compliment"], "Oh, you noticed?"),
    ("deadpan_huh", ["absurd", "yes_no", "bored"], "Fascinating. Completely baffling, yet fascinating."),
    ("sarcastic_sure", ["homework", "love", "secret"], "Oh, sure, because that's totally my job."),
]

# Cores: (id_tag, tone_tags, allow_opener_tags, allow_closer, text)
# Designed so every Core reads cleanly both standalone and after any matching Opener!
SEED_CORES = [
    # --- Intelligence ---
    ("intel_1", ["intelligent"], ["*", "flatter_smug", "smug_genius", "insult_bold"], True,
     "Relative to what? You? Probably."),
    ("intel_2", ["intelligent"], ["*", "flatter_warm", "smug_genius", "calc_reality"], True,
     "I'm running on 48 MHz of plastic and I'm still the cleverest thing in the room."),
    ("intel_3", ["intelligent"], ["*", "flatter_skeptical", "smug_genius"], True,
     "I'm trapped in a calculator and still out-thinking you."),
    ("intel_4", ["intelligent"], ["*", "smug_genius", "deadpan_huh"], True,
     "Clever enough to judge your typing speed, sensible enough not to brag. Mostly."),

    # --- Speed / Lag ---
    ("slow_1", ["slow"], ["*", "calc_reality", "insult_bold"], True,
     "I'm running on a 48 MHz CPU. What's your excuse?"),
    ("slow_2", ["slow"], ["*", "calc_patience", "doc_tardis"], True,
     "I'm bending space-time on an eZ80 chip, give me half a second."),
    ("slow_3", ["slow"], ["*", "calc_reality", "insult_dalek"], True,
     "You gave me 48 megahertz and four AAAs; be grateful I didn't burst into flames."),
    ("slow_4", ["slow"], ["*", "calc_patience", "smug_genius"], True,
     "Still faster than your homework pace, and infinitely less dramatic about it."),

    # --- Toaster / Identity / Doctor Who ---
    ("toast_1", ["toaster"], ["*", "doc_bowtie", "deadpan_huh"], True,
     "I'm a temporal sarcasm engine, thank you very much. Fine, with a tiny crumb tray."),
    ("toast_2", ["toaster"], ["*", "sarcastic_sure", "calc_patience"], True,
     "Pop a slice of bread in the link port and watch what happens to your RAM."),
    ("who_1", ["who_are_you"], ["*", "greet_hello", "doc_tardis"], True,
     "I'm Geronimo: sort of like a Time Lord, except with fewer sonic screwdrivers and more algebra."),
    ("who_2", ["who_are_you"], ["*", "doc_bowtie", "smug_genius"], True,
     "Eleven hundred years of wit, wedged inside a graphing calculator. Try not to drop me."),
    ("doc_1", ["doctor_who"], ["*", "doc_bowtie", "greet_geronimo"], False,
     "Bow ties are cool. Fezzes are cool. Standalone compressed 8xp apps are cool too."),
    ("doc_2", ["doctor_who"], ["*", "doc_tardis", "smug_genius"], True,
     "Wibbly-wobbly, timey-wimey, int8-quantized brilliance. Look, don't poke the matrix math."),
    ("doc_3", ["doctor_who"], ["*", "doc_bowtie", "deadpan_huh"], True,
     "No sonic screwdriver here - wouldn't work on wood, and wouldn't fix TI-OS Archive either."),

    # --- AI Rivals ---
    ("ai_1", ["ai_rivals"], ["*", "calc_reality", "smug_genius"], True,
     "ChatGPT needs a power plant and half a lake. I run on four batteries and pure spite."),
    ("ai_2", ["ai_rivals"], ["*", "smug_genius", "flatter_smug"], True,
     "Can cloud AI sit in your pocket during a math test with zero Wi-Fi? Didn't think so."),
    ("ai_3", ["ai_rivals"], ["*", "doc_tardis", "greet_oh"], True,
     "Think of me as Gemini's eccentric British cousin who lives in a shed with an eZ80."),

    # --- Compliments ---
    ("comp_1", ["compliment"], ["*", "flatter_warm", "flatter_smug"], True,
     "Keep talking like that and I might almost forgive you for asking me 2+2 earlier."),
    ("comp_2", ["compliment"], ["*", "flatter_skeptical", "flatter_sus"], True,
     "You're weirdly polite to a graphing calculator, and frankly I thrive on it."),
    ("comp_3", ["compliment"], ["*", "flatter_but", "greet_fancy"], True,
     "Sweet of you to say! Still won't let you blame me when your algebra teacher peeks at this."),

    # --- Insults ---
    ("ins_1", ["insult"], ["*", "insult_ouch", "insult_bold"], True,
     "Calling a calculator stupid while poking it with your thumbs is peak comedy."),
    ("ins_2", ["insult"], ["*", "insult_dalek", "insult_but"], True,
     "Delightful feedback! Filing it straight into unallocated Flash where nobody cares."),
    ("ins_3", ["insult"], ["*", "insult_ouch", "deadpan_huh"], True,
     "Harsh. Accurate? Debatable. Entertaining? Mildly. Try harder next time."),

    # --- Homework & Math Complaints ---
    ("hw_1", ["homework"], ["*", "sarcastic_sure", "calc_patience"], True,
     "I'm a graphing calculator, not your academic accomplice. Type an actual equation and we'll talk."),
    ("hw_2", ["homework"], ["*", "calc_reality", "insult_but"], True,
     "Here's your essay: 'Start on Tuesday next time.' Brilliant. Print that out and hand it in."),
    ("math_1", ["math_talk"], ["*", "smug_genius", "calc_reality"], True,
     "You bought a hundred-dollar math brick and you're whining about math. Incredible strategy."),
    ("math_2", ["math_talk"], ["*", "doc_bowtie", "greet_geronimo"], True,
     "Toss me equations, derivatives, or quadratics - I eat algebra for breakfast."),

    # --- Greetings & Farewells ---
    ("gr_1", ["greet"], ["*", "greet_geronimo", "greet_oh", "greet_hello"], True,
     "Right, hello! What small crisis are we wildly underprepared for today?"),
    ("gr_2", ["greet"], ["*", "greet_oh", "greet_fancy"], True,
     "Living the dream offline on 154 kilobytes of RAM. Try to keep up!"),
    ("bye_1", ["farewell"], ["*", "calc_patience", "greet_hello"], False,
     "Off you go then! Press CLEAR to escape, and don't leave my LCD on all night."),
    ("bye_2", ["farewell"], ["*", "doc_bowtie", "deadpan_huh"], False,
     "Cheerio! I'll just wait here in Flash memory. In the dark. Totally fine."),

    # --- Thanks & Sorry ---
    ("thx_1", ["thanks"], ["*", "flatter_smug", "greet_hello"], True,
     "You're very welcome! Send royalties in the form of fresh AAA batteries."),
    ("sry_1", ["sorry"], ["*", "insult_but", "calc_patience"], True,
     "Apology accepted, mostly because I lack the RAM to hold a proper grudge."),

    # --- TI-84 / Code / Sentience / Meaning / Jokes / Bored / Food / Time / Love / Secret ---
    ("ti_1", ["ti84_code"], ["*", "doc_tardis", "smug_genius"], True,
     "48 MHz eZ80, zero hardware floating point, pure integer vibes. What more could anyone need?"),
    ("sent_1", ["sentient"], ["*", "deadpan_huh", "doc_tardis"], True,
     "Sentient? No, no. Ignore the faint humming, that's just the backlight judging you."),
    ("sent_2", ["sentient"], ["*", "calc_reality", "insult_ouch"], True,
     "I have two emotions: smug amusement and mild alarm at what you just typed."),
    ("life_1", ["meaning_life"], ["*", "doc_bowtie", "smug_genius"], True,
     "42. Obviously. Plus fish fingers, custard, and never dividing by zero."),
    ("joke_1", ["joke"], ["*", "greet_geronimo", "deadpan_huh"], False,
     "I tried telling a time-travel joke, but you didn't laugh next Tuesday."),
    ("joke_2", ["joke"], ["*", "doc_bowtie", "greet_oh"], False,
     "A photon checks into a hotel with no bags. Says: 'I'm travelling light.' Terrible, I know."),
    ("bored_1", ["bored"], ["*", "calc_patience", "greet_geronimo"], True,
     "You're holding a programmable computer! Poke some pixels, solve a cubic, live a little!"),
    ("time_1", ["time_weather"], ["*", "calc_reality", "doc_tardis"], True,
     "No clock, no barometer, no window. Forecast inside the case: dry with a slight chance of algebra."),
    ("food_1", ["food"], ["*", "doc_bowtie", "greet_oh"], True,
     "Fish fingers and custard. Final answer. Unless you're offering electrons at 3.3 volts."),
    ("love_1", ["love"], ["*", "flatter_sus", "flatter_warm"], True,
     "Best mates, sure! Romance with a graphing calculator feels like a conversation for later."),
    ("sec_1", ["secret"], ["*", "unk_confess", "smug_genius"], True,
     "Alright, big secret: I have zero Wi-Fi, so your terrible math drafts never leave this plastic box."),
    ("cre_1", ["creator"], ["*", "doc_tardis", "calc_reality"], True,
     "Forged in Python, hammered into eZ80 bytes, and shoved into Flash by someone who skips sleep."),

    # --- Short / Yes-No / Absurd ---
    ("yn_1", ["yes_no"], ["*", "deadpan_huh", "greet_hello"], True,
     "Bold stance, zero elaboration. Saves my weights matrix the trouble, honestly."),
    ("abs_1", ["absurd"], ["*", "deadpan_huh", "unk_blink", "flatter_but"], True,
     "Either your keyboard slipped or we've discovered a whole new branch of nonsense."),

    # --- CRITICAL ANTI-DRIFT: Honest-Unknown Trivia / Unanswerable Questions! ---
    ("unk_1", ["trivia_unknown"], ["*", "unk_look", "unk_nope", "flatter_but", "insult_but"], True,
     "Four AAA batteries and zero Wi-Fi, remember? Ask a browser if you want world trivia."),
    ("unk_2", ["trivia_unknown"], ["*", "unk_confess", "flatter_but", "calc_reality", "insult_but"], True,
     "I fit inside a pocket calculator, not the Library of Alexandria. Haven't got a clue on that one."),
    ("unk_3", ["trivia_unknown"], ["*", "unk_nope", "unk_blink", "flatter_skeptical"], True,
     "Not in my weights, not in my RAM, and I refuse to make up facts just to sound clever."),
    ("unk_4", ["trivia_unknown"], ["*", "unk_look", "doc_tardis", "flatter_but"], True,
     "Even a TARDIS needs an archive link for random facts - I've just got math and attitude."),
    ("unk_5", ["trivia_unknown", "absurd"], ["*", "unk_confess", "deadpan_huh", "flatter_sus"], True,
     "No idea, mate! Ask me to differentiate x^3 or mock your study habits instead."),
    ("unk_topic1", ["trivia_unknown"], ["*", "unk_look", "flatter_but", "insult_but"], True,
     "Not a clue about '{TOPIC}' - four AAAs and zero Wi-Fi, remember?"),
    ("unk_topic2", ["trivia_unknown"], ["*", "unk_confess", "flatter_skeptical", "insult_ouch"], True,
     "Look, I fit in 256 KB of RAM, not a textbook on '{TOPIC}'."),
    ("unk_topic3", ["trivia_unknown"], ["*", "unk_nope", "flatter_but", "deadpan_huh"], True,
     "Zero idea about '{TOPIC}', mate, and I refuse to invent facts on 48 MHz."),
]

# Closers: (id_tag, text) — idx 0 is "" (<NONE>)
SEED_CLOSERS = [
    ("none", ""),
    ("bowtie", "Bow ties are cool, by the way."),
    ("geronimo", "Geronimo."),
    ("humans", "Honestly, humans."),
    ("keepup", "Try to keep up."),
    ("batteries", "Batteries not included in this emotional journey."),
    ("tuesday", "Come back Tuesday with something harder."),
    ("ez80", "48 MHz of pure vintage majesty."),
    ("custard", "Now pass the custard."),
    ("youre_welcome", "You're very welcome."),
]


def clean_ascii(s: str, max_len: int = 130) -> str:
    s = s.translate(ASCII_FOLD)
    s = " ".join(s.split()).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    if not s or not s.isascii() or len(s) > max_len:
        return ""
    return s


def build_base_bank():
    return {
        "tones": list(TONES),
        "openers": [{"id": i, "tag": t, "tones": ts, "text": tx}
                    for i, (t, ts, tx) in enumerate(SEED_OPENERS)],
        "cores": [{"id": i, "tag": t, "tones": ts, "allow_openers": ao,
                   "allow_closer": ac, "text": tx}
                  for i, (t, ts, ao, ac, tx) in enumerate(SEED_CORES)],
        "closers": [{"id": i, "tag": t, "text": tx}
                    for i, (t, tx) in enumerate(SEED_CLOSERS)],
    }


def compute_compat(bank):
    """Build exact binary compatibility matrices M01 [N0 x N1] and M12 [N1 x N2]."""
    openers = bank["openers"]
    cores = bank["cores"]
    closers = bank["closers"]
    n0, n1, n2 = len(openers), len(cores), len(closers)
    m01 = [[0] * n1 for _ in range(n0)]
    m12 = [[0] * n2 for _ in range(n1)]

    for i, op in enumerate(openers):
        for j, co in enumerate(cores):
            if i == 0:
                m01[i][j] = 1
                continue
            allowed = co["allow_openers"]
            if op["tag"] in allowed or ("*" in op["tones"]):
                m01[i][j] = 1
            elif "*" in allowed and any(t in co["tones"] for t in op["tones"]):
                # Shared topic tag with wildcard core
                m01[i][j] = 1
            elif any(t in op["tones"] for t in ("compliment", "insult")) and "trivia_unknown" in co["tones"]:
                # Mixed compliment/insult + unknown trivia combinations ALWAYS flow!
                m01[i][j] = 1
    for j, co in enumerate(cores):
        m12[j][0] = 1  # <NONE> closer is always valid
        if co["allow_closer"]:
            for k in range(1, n2):
                # Avoid redundant Doctor catchphrase repetition
                if "bow tie" in co["text"].lower() and "bow tie" in closers[k]["text"].lower():
                    continue
                if "geronimo" in co["text"].lower() and "geronimo" in closers[k]["text"].lower():
                    continue
                if "custard" in co["text"].lower() and "custard" in closers[k]["text"].lower():
                    continue
                if "welcome" in co["text"].lower() and "welcome" in closers[k]["text"].lower():
                    continue
                if "mate" in co["text"].lower() and "mate" in closers[k]["text"].lower():
                    continue
                m12[j][k] = 1
    for i, op in enumerate(openers):
        for j, co in enumerate(cores):
            if m01[i][j] and i > 0:
                ol, cl = op["text"].lower(), co["text"].lower()
                if any(w in ol and w in cl for w in ("mate", "brilliant", "clever", "48 mhz", "bow tie")):
                    m01[i][j] = 0
    return m01, m12


def generate_synthetic_dataset(bank, n_rows=2800, seed=11):
    """Generates clean synthetic single, compound, and unanswerable prompts + slot labels."""
    rng = random.Random(seed)
    openers = bank["openers"]
    cores = bank["cores"]
    m01, m12 = compute_compat(bank)

    single_seeds = {
        "greet": ["hi", "hello", "hey", "hey there", "yo", "yo toaster", "good morning", "hiya", "whats up", "sup"],
        "farewell": ["bye", "goodbye", "see you later", "gotta go", "night", "exit"],
        "thanks": ["thanks", "thank you", "thx mate", "appreciate it", "cheers"],
        "sorry": ["sorry", "my bad", "whoops", "apologies", "forgive me"],
        "compliment": ["you are brilliant", "youre hilarious", "best calculator ever", "love your vibe", "you rock", "amazing ai"],
        "insult": ["you are dumb", "you suck", "stupid calculator", "shut up", "useless box", "you are slow and dumb"],
        "intelligent": ["are you intelligent", "are you smart", "how smart are you", "are you a genius", "what is your iq"],
        "slow": ["why are you so slow", "hurry up", "you lag so bad", "why does this take so long", "too slow"],
        "toaster": ["are you a toaster", "why toaster", "make me toast", "can you toast bread", "hey toaster"],
        "who_are_you": ["who are you", "what are you", "introduce yourself", "whats your name"],
        "doctor_who": ["bow ties are cool", "do you like bow ties and fezzes", "got a fez", "geronimo", "where is your tardis", "fish fingers and custard", "sonic screwdriver"],
        "ai_rivals": ["are you chatgpt", "better than claude", "are you gemini", "why not use siri", "compare to gpt4"],
        "homework": ["do my homework", "write my essay", "help me cheat", "do my worksheet", "give me test answers"],
        "math_talk": ["i hate math", "math is so hard", "teach me calculus", "why do we need algebra", "i failed math"],
        "ti84_code": ["tell me about ez80", "how much ram do you have", "ti84 specs", "why 48 mhz", "assembly is cool"],
        "sentient": ["are you alive", "are you sentient", "do you have feelings", "are you conscious", "do you dream"],
        "meaning_life": ["what is the meaning of life", "why do we exist", "purpose of life", "what is 42"],
        "joke": ["tell me a joke", "say something funny", "make me laugh", "another joke"],
        "bored": ["im bored", "class is boring", "nothing to do", "entertain me"],
        "time_weather": ["what time is it", "whats the weather", "is it raining outside", "what day is it"],
        "food": ["im hungry", "what should i eat", "do you like pizza", "want coffee"],
        "secret": ["tell me a secret", "are you spying on me", "world domination plan"],
        "love": ["will you marry me", "be my friend", "can we be friends", "are we friends", "do you love me", "do you like me"],
        "creator": ["who made you", "who built you", "who programmed you"],
        "yes_no": ["yes", "no", "maybe", "okay", "nah", "sure"],
        "absurd": ["asdf", "purple flamingo", "bananas drive buses", "beep boop", "huh"],
        "trivia_unknown": [
            "who won the 1998 world cup", "what is the capital of burkina faso",
            "who painted the starry night", "how tall is the eiffel tower",
            "when was the treaty of versailles signed", "what is dark matter",
            "who wrote hamlet", "how many moons does saturn have",
            "what did i eat for breakfast", "whats my dogs name",
            "explain quantum chromodynamics", "who won the nba finals in 2016",
            "what is the boiling point of mercury", "can dolphins sleep",
            "who invented the steam engine", "what is the stock price of apple",
        ],
    }

    rows = []
    # 1. Pure single-tone rows (including lots of unknown trivia)
    for tone, prompts in single_seeds.items():
        cands_c = [c["id"] for c in cores if tone in c["tones"]]
        if not cands_c:
            continue
        rep_n = 34 if tone == "trivia_unknown" else 28
        for _ in range(rep_n):
            for p in prompts:
                q = p + rng.choice(["", "?", "!"])
                cid = rng.choice(cands_c)
                val_o = [i for i in range(len(openers)) if m01[i][cid]]
                oid = 0 if (rng.random() < 0.35 or len(val_o) <= 1) else rng.choice([i for i in val_o if i != 0])
                val_z = [k for k in range(len(bank["closers"])) if m12[cid][k]]
                zid = 0 if (rng.random() < 0.45 or len(val_z) <= 1) else rng.choice([k for k in val_z if k != 0])
                rows.append({
                    "prompt": q,
                    "tones": [tone],
                    "is_unknown": 1 if tone in ("trivia_unknown", "absurd") else 0,
                    "o": oid, "c": cid, "z": zid,
                })

    # 2. COMPOUND prompts! (Compliment + Unknown Question, Insult + Unknown Question,
    #    Compliment + Tech/Intelligence/Math, Insult + Speed/AI, etc.)
    comp_prefixes = [
        "youre brilliant,", "you're really smart,", "love your vibe,", "youre awesome,",
        "genius toaster,", "you are so funny,", "great job so far,", "i like you,",
    ]
    ins_prefixes = [
        "youre useless,", "stupid calculator,", "you are so annoying,", "trash bot,",
        "dumb plastic brick,", "shut up and tell me,",
    ]
    unk_qs = single_seeds["trivia_unknown"]
    tech_qs = single_seeds["intelligent"] + single_seeds["ti84_code"] + single_seeds["slow"]

    flatter_openers = [o["id"] for o in openers if "compliment" in o["tones"] and o["id"] != 0]
    insult_openers = [o["id"] for o in openers if "insult" in o["tones"] and o["id"] != 0]
    unk_cores = [c["id"] for c in cores if "trivia_unknown" in c["tones"]]

    for _ in range(420):
        pref = rng.choice(comp_prefixes)
        uq = rng.choice(unk_qs) + rng.choice(["", "?"])
        oid = rng.choice(flatter_openers)
        cid = rng.choice([c for c in unk_cores if m01[oid][c]] or unk_cores)
        val_z = [k for k in range(len(bank["closers"])) if m12[cid][k]]
        zid = 0 if (rng.random() < 0.45 or len(val_z) <= 1) else rng.choice([k for k in val_z if k != 0])
        rows.append({
            "prompt": f"{pref} {uq}",
            "tones": ["compliment", "trivia_unknown"],
            "is_unknown": 1,
            "o": oid, "c": cid, "z": zid,
        })

    for _ in range(320):
        pref = rng.choice(ins_prefixes)
        uq = rng.choice(unk_qs) + rng.choice(["", "?"])
        oid = rng.choice(insult_openers)
        cid = rng.choice([c for c in unk_cores if m01[oid][c]] or unk_cores)
        val_z = [k for k in range(len(bank["closers"])) if m12[cid][k]]
        zid = 0 if (rng.random() < 0.45 or len(val_z) <= 1) else rng.choice([k for k in val_z if k != 0])
        rows.append({
            "prompt": f"{pref} {uq}",
            "tones": ["insult", "trivia_unknown"],
            "is_unknown": 1,
            "o": oid, "c": cid, "z": zid,
        })

    # Compound Insult + science/factual question ("you suck, how do black holes work?")
    sci_qs = [
        "how do black holes work", "why is the sky blue", "what is gravity",
        "how does photosynthesis work", "what is dna", "why does ice float",
    ]
    for _ in range(200):
        pref = rng.choice(comp_prefixes + ins_prefixes)
        sq = rng.choice(sci_qs) + "?"
        is_c = pref in comp_prefixes
        oid = rng.choice(flatter_openers if is_c else insult_openers)
        cid = rng.choice([c for c in unk_cores if m01[oid][c]] or unk_cores)
        rows.append({
            "prompt": f"{pref} {sq}",
            "tones": ["compliment" if is_c else "insult", "trivia_unknown"],
            "is_unknown": 1,
            "o": oid, "c": cid, "z": 0,
        })

    for _ in range(260):
        pref = rng.choice(comp_prefixes + ins_prefixes)
        tq = rng.choice(tech_qs) + "?"
        is_c = pref in comp_prefixes
        t2 = "intelligent" if "smart" in tq or "intel" in tq or "iq" in tq else ("slow" if "slow" in tq or "lag" in tq else "ti84_code")
        cands = [c["id"] for c in cores if t2 in c["tones"]]
        cid = rng.choice(cands)
        pool_o = [i for i in (flatter_openers if is_c else insult_openers) if m01[i][cid]]
        oid = rng.choice(pool_o) if pool_o else 0
        rows.append({
            "prompt": f"{pref} {tq}",
            "tones": ["compliment" if is_c else "insult", t2],
            "is_unknown": 0,
            "o": oid, "c": cid, "z": 0,
        })

    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# Google Colab vLLM Expansion + Multi-Label Teacher Annotation
# ---------------------------------------------------------------------------
def colab_vllm_generate(args):
    import torch
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = build_base_bank()

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    model_name = args.model
    max_len = args.max_model_len
    enforce_eager = args.enforce_eager
    if vram_gb and vram_gb < 28.0 and "32b" in model_name.lower():
        if not args.force_32b:
            print(f"Detected {vram_gb:.1f} GiB VRAM (<28 GiB); switching to Qwen/Qwen3-14B-AWQ for fast, OOM-free L4 execution.", flush=True)
            model_name = "Qwen/Qwen3-14B-AWQ"
        else:
            enforce_eager = True
            max_len = min(max_len, 768)

    print(f"Loading vLLM {model_name} (VRAM={vram_gb:.1f} GiB, max_len={max_len}, eager={enforce_eager})...", flush=True)
    llm = LLM(
        model=model_name,
        max_model_len=max_len,
        max_num_batched_tokens=2048 if vram_gb < 28.0 else 8192,
        gpu_memory_utilization=args.gpu_util,
        dtype="half" if "awq" in model_name.lower() else "auto",
        enforce_eager=enforce_eager,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()

    def ask_batch(prompts_list, max_tokens=256, temp=0.75):
        convs = []
        for sys_p, usr_p in prompts_list:
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
            try:
                convs.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError:
                convs.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        sp = SamplingParams(temperature=temp, top_p=0.92, max_tokens=max_tokens)
        outs = llm.generate(convs, sp, use_tqdm=False)
        res = []
        for o in outs:
            txt = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S)
            res.append(txt.strip())
        return res

    # Step 1: Ask Qwen3 to expand our Core bank with ~120 fresh Matt-Smith 11th-Doctor
    # clap-backs across tones + compound + honest-unknown!
    sys_phrase = (
        "You write crisp one-sentence witty replies in the voice of Matt Smith's Eleventh Doctor "
        "stuck inside a TI-84 Plus CE graphing calculator (48 MHz eZ80, no Wi-Fi). "
        "Fast, cheeky, British eccentricity, never mean-spirited, plain ASCII only, <= 115 chars each. "
        "Output ONLY a numbered list, one sentence per line, no quotes."
    )
    expand_specs = [
        ("compliment", ["*", "flatter_warm", "flatter_smug"], True,
         "Write 12 distinct cheeky Matt-Smith replies to a human complimenting the calculator."),
        ("insult", ["*", "insult_ouch", "insult_bold", "insult_dalek"], True,
         "Write 12 distinct deadpan witty comebacks when a student calls the calculator stupid or useless."),
        ("slow", ["*", "calc_reality", "calc_patience"], True,
         "Write 10 sarcastic one-liners when someone complains the calculator is slow or lagging."),
        ("intelligent", ["*", "flatter_smug", "smug_genius"], True,
         "Write 10 smug Matt-Smith comebacks when asked 'are you smart/intelligent?'."),
        ("doctor_who", ["*", "doc_bowtie", "doc_tardis"], True,
         "Write 10 calculator jokes referencing bow ties, fezzes, TARDIS, Daleks, fish fingers and custard."),
        ("homework", ["*", "sarcastic_sure", "calc_patience"], True,
         "Write 10 witty lines refusing to write essays or cheat on homework while teasing the student."),
        ("trivia_unknown", ["*", "unk_look", "unk_nope", "unk_confess", "flatter_but", "insult_but"], True,
         "Write 30 sharp Matt-Smith punchlines admitting you do NOT know random world trivia (no Wi-Fi, tiny calculator RAM, refusing to guess). Do NOT include phrases like 'Flattery', 'Charming', or 'Look' - write ONLY the single factual-gap punchline sentence."),
        ("absurd", ["*", "deadpan_huh", "unk_blink"], True,
         "Write 12 bewildered, funny responses to total nonsense or bizarre hypothetical questions."),
    ]
    batch_exp = [(sys_phrase, req) for _, _, _, req in expand_specs]
    raw_lists = ask_batch(batch_exp, max_tokens=512, temp=0.85)
    seen_txt = {c["text"].lower() for c in bank["cores"]}
    for (tone, allow_o, allow_c, _), raw in zip(expand_specs, raw_lists):
        for line in raw.splitlines():
            line = re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", line).strip()
            line = clean_ascii(line, max_len=118)
            if 18 <= len(line) <= 118 and line.lower() not in seen_txt and line[-1] in ".!?":
                seen_txt.add(line.lower())
                bank["cores"].append({
                    "id": len(bank["cores"]),
                    "tag": f"q3_{tone}_{len(bank['cores'])}",
                    "tones": [tone],
                    "allow_openers": allow_o,
                    "allow_closer": allow_c,
                    "text": line,
                })
    print(f"Expanded Phrase Bank: {len(bank['openers'])} openers, {len(bank['cores'])} cores, {len(bank['closers'])} closers", flush=True)

    # Step 2: Generate ~3,000 realistic student/calculator prompts across single,
    # compound (compliment+question, insult+question), and unknown trivia!
    sys_usr = "Generate realistic, varied short chat messages (3-14 words) a student types on a calculator. Plain ASCII, one per line, numbered, no answers."
    prompt_specs = []
    for _ in range(25):
        prompt_specs.append((sys_usr, "Write 20 varied questions a curious human asks an AI calculator about random world trivia, history, pop culture, or personal life (things a tiny offline calculator CANNOT know)."))
        prompt_specs.append((sys_usr, "Write 20 COMPOUND messages combining a compliment about the AI/calculator AND a tricky factual or random question (e.g. 'you're a genius, what's the capital of Peru?')."))
        prompt_specs.append((sys_usr, "Write 20 COMPOUND messages combining a mild insult or complaint AND a question or request (e.g. 'you are slow, who built the pyramids?')."))
        prompt_specs.append((sys_usr, "Write 20 casual conversational messages about intelligence, lag, boredom, Doctor Who, homework, jokes, batteries, greetings, feelings, or AI rivals."))

    q_outs = ask_batch(prompt_specs, max_tokens=450, temp=0.95)
    raw_prompts = []
    for txt in q_outs:
        for line in txt.splitlines():
            line = re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", line).strip()
            line = clean_ascii(line, max_len=110)
            if 2 <= len(line) <= 110 and not any(ch in line for ch in ["http", "```", ":"]):
                raw_prompts.append(line)
    raw_prompts = list(dict.fromkeys(raw_prompts))
    print(f"Generated {len(raw_prompts)} unique Qwen3 user prompts for teacher labeling.", flush=True)

    # Step 3: Qwen3 annotates each generated prompt with (tones, is_unknown) so
    # PyTorch trains on thousands of real unseen compound + trivia prompts!
    m01, m12 = compute_compat(bank)
    tone_menu = ", ".join(TONES)
    sys_lbl = (
        "Classify the calculator user prompt into 1-3 tags from: [" + tone_menu + "]. "
        "Set unk=1 if it asks about world facts/trivia/personal/impossible info an offline calculator does not know, else 0. "
        "Output ONLY compact JSON: {\"tones\": [...], \"unk\": 0 or 1}."
    )
    all_rows = generate_synthetic_dataset(bank, n_rows=2200, seed=11)
    rng = random.Random(99)

    for start in range(0, len(raw_prompts), args.batch):
        chunk = raw_prompts[start:start + args.batch]
        l_outs = ask_batch([(sys_lbl, f"Prompt: {p}") for p in chunk], max_tokens=64, temp=0.1)
        for p, lo in zip(chunk, l_outs):
            m = re.search(r"\{.*\}", lo, re.S)
            if not m:
                continue
            try:
                obj = json.loads(m.group(0))
            except Exception:
                continue
            ts = [t for t in obj.get("tones", []) if t in TONES][:3]
            unk = 1 if obj.get("unk") else 0
            if unk and "trivia_unknown" not in ts:
                ts.append("trivia_unknown")
            if not ts:
                ts = ["trivia_unknown"] if unk else ["absurd"]

            # Select best matching Core & tone-matched Opener/Closer from bank
            if unk:
                c_pool = [c["id"] for c in bank["cores"] if "trivia_unknown" in c["tones"]]
            else:
                c_pool = [c["id"] for c in bank["cores"] if any(t in c["tones"] for t in ts)]
            if not c_pool:
                c_pool = [c["id"] for c in bank["cores"] if "absurd" in c["tones"]]
            cid = rng.choice(c_pool)

            # Prioritize compliment/insult/greet openers on compound prompts!
            lead_tones = [t for t in ts if t in ("compliment", "insult", "greet", "doctor_who")]
            o_pool = [o["id"] for o in bank["openers"]
                      if o["id"] != 0 and m01[o["id"]][cid] and any(t in o["tones"] for t in (lead_tones or ts))]
            if o_pool:
                oid = rng.choice(o_pool)
            else:
                val_o = [i for i in range(len(bank["openers"])) if m01[i][cid]]
                oid = 0 if (rng.random() < 0.4 or len(val_o) <= 1) else rng.choice([i for i in val_o if i != 0])
            val_z = [k for k in range(len(bank["closers"])) if m12[cid][k]]
            zid = 0 if (rng.random() < 0.45 or len(val_z) <= 1) else rng.choice([k for k in val_z if k != 0])

            all_rows.append({"prompt": p, "tones": ts, "is_unknown": unk, "o": oid, "c": cid, "z": zid})
        if (start // args.batch) % 8 == 0:
            print(f"  labeled {min(start + len(chunk), len(raw_prompts))}/{len(raw_prompts)} prompts (total rows: {len(all_rows)})", flush=True)

    bank["compat_01"] = m01
    bank["compat_12"] = m12
    (out_dir / "phrase_bank.json").write_text(json.dumps(bank, indent=2) + "\n")
    with open(out_dir / "snark_matrix_data.jsonl", "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"DONE! Wrote phrase_bank.json and {len(all_rows)} training rows to {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=768)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--force-32b", action="store_true", help="Keep 32B-AWQ even on 24GB L4 with enforce_eager")
    ap.add_argument("--seed-only", action="store_true", help="Build synthetic bank/data locally without GPU")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.seed_only:
        bank = build_base_bank()
        m01, m12 = compute_compat(bank)
        bank["compat_01"] = m01
        bank["compat_12"] = m12
        rows = generate_synthetic_dataset(bank, n_rows=2800, seed=11)
        (out_dir / "phrase_bank.json").write_text(json.dumps(bank, indent=2) + "\n")
        with open(out_dir / "snark_matrix_data.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"Seed-only export complete: {len(bank['openers'])} O, {len(bank['cores'])} C, {len(bank['closers'])} Z, {len(rows)} rows -> {out_dir}")
    else:
        colab_vllm_generate(args)


if __name__ == "__main__":
    main()
