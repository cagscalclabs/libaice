"""Convert open conversation datasets into the language pack corpus.

Usage: .venv/bin/python -I host/lm/opencorpus.py [--soda N] [--out DIR]

Sources, pinned in host/open by revision:
  SODA (allenai/soda, CC BY 4.0): everyday two-person conversations. The
    first speaker becomes the user, the second the bot.
  smol-smoltalk (HuggingFaceTB/smol-smoltalk, Apache-2.0): assistant chat.
    Single exchanges only; the reply is cut at the last sentence end within
    MAX characters, and replies with code, lists or tables are skipped.

Writes DIR/dialogues.jsonl with keys "lang|soda|i" and "lang|smoltalk|i", the
format host/lm/train_lm.py reads. Every turn is at most MAX characters.
"""
import argparse
import json
from pathlib import Path
import random
import re
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).parents[1] / "open"
SODA = ROOT / "soda" / "train.parquet"
SMOL = sorted((ROOT / "smol-smoltalk" / "data").glob("train-*.parquet"))
MAX = 300
SEED = 84
SKIP = re.compile(r"```|^\s*(?:[-*#|]|\d+[.)])\s", re.M)
FOLD = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})
IFEVAL = re.compile(
    r"your (?:response|answer|reply|output) (?:should|must) (?:contain|include|have|be|not)|"
    r"at least \d+ (?:sentences?|words?|paragraphs?|letters?|sections?|bullet)|"
    r"at most \d+ (?:sentences?|words?|paragraphs?|letters?)|"
    r"(?:do not|don't|never) (?:include|use|mention|contain) (?:the word|any|the letter|commas?)|"
    r"word count|double angular|wrapped in|all capital letters|all lowercase|"
    r"highlighted section|postscript|placeholder|json format|bullet points?|"
    r"end your (?:response|answer|reply) with|start your (?:response|answer|reply) with|"
    r"repeat the request|keywords?.*(?:times|twice|once)|without using any commas?|"
    r"must contain a title|in your response,? (?:the word|make sure)", re.I)
SODA_NOISE = re.compile(r",\s+[A-Z][a-z]{2,}\b|\b(?:sweetie|honey|darling|babe)\b")
RIDDLE_SPAM = re.compile(
    r"(?:snail.{0,50}well|bat and (?:a )?ball.{0,50}\$?1\.10|two coins.{0,50}30 cents)", re.I)
ROLEPLAY = re.compile(
    r"(?:^(?:you are|you're|assume you are|act as|pretend (?:you are|to be)|"
    r"imagine you are|you will (?:be|act)|you have been hired as|you work as|"
    r"as an? (?:expert|experienced|seasoned|retired|old|young|friendly|professional|senior))|"
    r"\b(?:play the (?:role|part) of|take on the role|roleplay as|in character as)\b)", re.I)
META_TASK = re.compile(
    r"^(?:translate|produce a|write a (?:short |brief |poem|story|essay|email|letter)|"
    r"rewrite|change the point of view|replace complex|in addition to the original|"
    r"question:|given the (?:following|text|passage)|classify|extract|summarize the following|"
    r"assume the role|use an alternative word|edit this|proofread|paraphrase)", re.I)
EZ80_BAD = re.compile(
    r"\b(?:MOV|MVI|eax|rax|x86|ADC|analog)\b|1-msec|LD\s+SP\s*,\s*IX|\.ez80|"
    r"CPL.*zero|zero.*CPL|caller-saved.*restored by", re.I)
COMMON_CAPS = frozenset({
    "I", "I'm", "I've", "I'll", "I'd", "TI", "CE", "RAM", "VRAM", "ROM", "OS", "USB",
    "CPU", "GPU", "LCD", "DNA", "RNA", "ATP", "CO2", "H2O", "O2", "LED", "API", "ASCII",
    "HTML", "CSS", "SQL", "JSON", "HTTP", "URL", "IP", "AI", "ML", "C", "C++", "BASIC",
    "ADL", "LD", "ADD", "SUB", "SBC", "CP", "JP", "JR", "CALL", "RET", "DJNZ", "MLT",
    "LDIR", "LDDR", "EXX", "LEA", "PEA", "PUSH", "POP", "CPL", "AND", "OR", "XOR",
    "INC", "DEC", "SLA", "SRA", "SRL", "BC", "DE", "HL", "IX", "IY", "SP", "AF",
    "CEmu", "CEdev", "AppVar", "AppVars", "LibLoad", "Cemetech", "Earth", "Sun", "Moon",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "English", "Math", "Science", "Newton", "Ohm", "Bayes", "Taylor", "Pythagorean",
})
PREAMBLE = re.compile(
    r"^(?:to solve|let's break|let's analyze|let us|here is|here are|here's|"
    r"sure[,!.\s]|certainly[,!.\s]|of course[,!.\s]|below is|the following|"
    r"great question|that's a great|i'd be happy|i can certainly|absolutely[,!.\s]|"
    r"to find|to determine|to calculate|to answer|step 1|first,?\s+let's|no problem[,!.\s])", re.I)
LEADIN = re.compile(
    r"(?:[:;,\-]|\b(?:as follows|the following|include|includes|including|steps below|"
    r"listed below|for example|such as|like this|namely))\W*$", re.I)
ABBREV_END = re.compile(r"\b(?:e\.g|i\.e|vs|mr|mrs|ms|dr|prof|etc|no|fig|st|inc|ltd)\.$", re.I)


def clean(text):
    return " ".join(text.split())


def shorten(text):
    """Whole sentences from the start, up to MAX characters, or None."""
    if SKIP.search(text):
        return None
    text = clean(text)
    if len(text) <= MAX:
        return text
    cut = max(text.rfind(p, 0, MAX) for p in (". ", "! ", "? "))
    return text[:cut + 1] if cut >= 40 else None


def soda(limit, rng):
    table = pq.read_table(SODA, columns=["dialogue", "speakers"])
    dialogues = table.column("dialogue").to_pylist()
    speakers = table.column("speakers").to_pylist()
    order = list(range(len(dialogues)))
    rng.shuffle(order)
    n = 0
    for i in order:
        turns, who = dialogues[i], speakers[i]
        # Two people taking strict turns, starting with the user.
        if len(turns) < 2 or len(set(who)) != 2 or any(a == b for a, b in zip(who, who[1:])):
            continue
        turns = [clean(t) for t in turns[:len(turns) // 2 * 2]]
        if any(not t or len(t) > MAX for t in turns):
            continue
        yield f"lang|soda|{i}", turns
        n += 1
        if n >= limit:
            return


def smoltalk(shards=None):
    for f in SMOL[:shards]:
        rows = pq.read_table(f, columns=["messages"]).column(0).to_pylist()
        for i, messages in enumerate(rows):
            m = [x for x in messages if x["role"] != "system"]
            if len(m) < 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
                continue
            user, reply = clean(m[0]["content"]), shorten(m[1]["content"])
            if not reply or not user or len(user) > MAX:
                continue
            yield f"lang|smoltalk|{f.stem}|{i}", [user, reply]


def clean_ascii(text):
    return " ".join(text.translate(FOLD).split())


def norm_prefix(text, width=60):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())[:width]


def soda_clean(limit, rng):
    if limit <= 0:
        return
    table = pq.read_table(SODA, columns=["dialogue", "speakers"])
    dialogues = table.column("dialogue").to_pylist()
    speakers = table.column("speakers").to_pylist()
    order = list(range(len(dialogues)))
    rng.shuffle(order)
    seen = set()
    n = 0
    for i in order:
        turns, who = dialogues[i], speakers[i]
        if len(turns) < 2 or len(set(who)) != 2 or any(a == b for a, b in zip(who, who[1:])):
            continue
        turns = [clean_ascii(t) for t in turns[:min(len(turns) // 2 * 2, 6)]]
        if any(not t or len(t) > MAX or not t.isascii() or SODA_NOISE.search(t) for t in turns):
            continue
        p = norm_prefix(turns[0])
        if not p or p in seen:
            continue
        seen.add(p)
        yield f"lang|soda|{i}", turns
        n += 1
        if n >= limit:
            return


def smoltalk_clean(shards=None, max_turns=6):
    """Complete, deduplicated, ASCII smol-smoltalk exchanges (up to max_turns),
    without mid-explanation truncation and without IFEval constraint templates."""
    seen = set()
    for f in SMOL[:shards]:
        rows = pq.read_table(f, columns=["messages"]).column(0).to_pylist()
        for i, messages in enumerate(rows):
            m = [x for x in messages if x["role"] != "system"]
            if len(m) < 2:
                continue
            turns = []
            for idx in range(0, min(len(m) // 2 * 2, max_turns), 2):
                u, a = m[idx], m[idx + 1]
                if u["role"] != "user" or a["role"] != "assistant":
                    break
                uc, ac = u["content"], a["content"]
                if SKIP.search(uc) or SKIP.search(ac) or IFEVAL.search(uc):
                    break
                uc, ac = clean_ascii(uc), clean_ascii(ac)
                if not uc or not ac or len(uc) > MAX or len(ac) > MAX:
                    break
                if not uc.isascii() or not ac.isascii():
                    break
                turns.extend([uc, ac])
            if not turns:
                continue
            p = norm_prefix(turns[0])
            # If a multi-turn chat opens with a duplicate short greeting (e.g. "Hi"),
            # strip the boilerplate greeting turn so the real follow-up exchange survives.
            while p in seen and len(turns) >= 4 and len(p) <= 24:
                turns = turns[2:]
                p = norm_prefix(turns[0])
            if not p or p in seen:
                continue
            seen.add(p)
            yield f"lang|smoltalk|{f.stem}|{i}", turns


def smart_shorten(raw, max_raw=1000):
    """Return a clean complete reply <= MAX chars, or extract the first 1-3
    complete self-contained sentences from a reply up to max_raw chars.
    Rejects code/lists, generic preambles, dangling lead-ins, and unbalanced
    quotes/parentheses."""
    if SKIP.search(raw):
        return None
    # Prefer the complete opening paragraph if multi-paragraph and self-contained.
    paras = [clean_ascii(p) for p in re.split(r"\n\s*\n", raw) if p.strip()]
    full = clean_ascii(raw)
    if not full or not full.isascii():
        return None
    if len(full) <= MAX:
        return full
    if len(full) > max_raw:
        return None
    if paras and 50 <= len(paras[0]) <= MAX and paras[0][-1] in ".!?":
        kept = paras[0]
    else:
        cut = max(full.rfind(p, 0, MAX) for p in (". ", "! ", "? "))
        if cut < 50:
            return None
        kept = full[:cut + 1].strip()
    if len(kept) < 50 or len(kept) > MAX:
        return None
    if PREAMBLE.search(kept) or LEADIN.search(kept) or ABBREV_END.search(kept):
        return None
    if kept.count('"') % 2 == 1 or kept.count("(") != kept.count(")"):
        return None
    return kept


def smoltalk_clean_v2(shards=None, max_turns=6, max_raw=1200):
    """Expanded clean smol-smoltalk corpus: keeps all native complete <=300-char
    single & multi-turn exchanges plus smart-shortened self-contained replies
    from 301..max_raw chars, with strict deduplication and IFEval/riddle/roleplay filtering."""
    seen_norm = set()
    seen_raw = set()
    for f in SMOL[:shards]:
        rows = pq.read_table(f, columns=["messages"]).column(0).to_pylist()
        for i, messages in enumerate(rows):
            m = [x for x in messages if x["role"] != "system"]
            if len(m) < 2:
                continue
            turns = []
            for idx in range(0, min(len(m) // 2 * 2, max_turns), 2):
                u, a = m[idx], m[idx + 1]
                if u["role"] != "user" or a["role"] != "assistant":
                    break
                uc, ac_raw = u["content"], a["content"]
                if (SKIP.search(uc) or IFEVAL.search(uc) or RIDDLE_SPAM.search(uc)
                        or RIDDLE_SPAM.search(ac_raw) or (idx == 0 and ROLEPLAY.search(uc))):
                    break
                uc = clean_ascii(uc)
                if not uc or len(uc) > MAX or not uc.isascii():
                    break
                ac = smart_shorten(ac_raw, max_raw=max_raw)
                if not ac:
                    break
                turns.extend([uc, ac])
                # Stop extending turns if this reply was shortened so later turns
                # never reference omitted text.
                if len(clean_ascii(ac_raw)) > MAX:
                    break
            if not turns:
                continue
            p = norm_prefix(turns[0])
            r = turns[0].lower()[:60]
            while (p in seen_norm or r in seen_raw) and len(turns) >= 4 and len(p) <= 24:
                turns = turns[2:]
                p = norm_prefix(turns[0])
                r = turns[0].lower()[:60]
            if not p or p in seen_norm or r in seen_raw:
                continue
            seen_norm.add(p)
            seen_raw.add(r)
            yield f"lang|smoltalk|{f.stem}|{i}", turns


def _everyday_chat_rows():
    """Curated, low-entropy everyday calculator chat, greetings, study support,
    and hint-first homework coaching dialogues (balanced so copy_gate does not
    over-fire on casual openers)."""
    rng = random.Random(SEED + 303)
    greetings_u = [
        "hi", "hi there", "hey", "hey there", "hello", "hello there", "yo",
        "good morning", "good afternoon", "good evening", "hiya", "sup",
        "hi how are you", "hello how are you doing", "hey what is up",
    ]
    greetings_a = [
        "Hi! How can I help you today?",
        "Hello! What are you working on today?",
        "Hey there! What would you like to study or ask about?",
        "Hi! I am ready to help with math, science, or eZ80 questions.",
        "Hello! Feel free to ask a question whenever you are ready.",
        "Hey! I am doing well. What can I help you with?",
    ]
    follow_ok_u = [
        "just wanted to say hi", "nothing much yet", "im studying for math",
        "i have science homework", "working on a calculator program",
        "can you help me study?", "what can you help with?",
    ]
    follow_ok_a = [
        "Sounds good! Ask anytime you want to review a concept or practice a problem.",
        "Nice! Tell me which topic you are studying and we can go through it together.",
        "Sure! I can explain math, science, eZ80 assembly, and calculator security, or coach you through problems.",
        "Awesome! Share what topic you are on and I will keep explanations short and clear.",
    ]
    weekend_u = [
        "how was your weekend?", "how is your day going?", "how are you doing today?",
        "did you have a good weekend?", "how is it going?", "are you having a good day?",
        "what have you been up to?", "how are things?",
    ]
    weekend_a = [
        "It is going well, thanks for asking! How was yours?",
        "Doing great and ready to help! How has your day been so far?",
        "Pretty quiet on a calculator, which means plenty of energy to help you study. How are you?",
        "All good here! Did you get some rest, or are you catching up on schoolwork?",
    ]
    stress_u = [
        "i feel really stressed about school", "school is stressing me out",
        "i have a big test tomorrow and i am nervous", "i am overwhelmed with homework",
        "i feel burnt out from studying", "math class is really hard right now",
        "i am worried i will fail my exam", "i have too much to study tonight",
        "i feel so behind in class", "finals are stressing me out",
    ]
    stress_a = [
        "That sounds really tough. Take a deep breath and pick just one small topic to start with.",
        "It is completely normal to feel stressed before a big test. Want to break your study list into small steps?",
        "Take it one piece at a time so it feels manageable. Which subject is weighing on you most right now?",
        "You do not have to finish everything at once. Tell me one concept you want to review first.",
    ]
    stress_f_u = [
        "probably math", "i have a science quiz", "where should i start?",
        "thanks that helps a bit", "okay lets start with equations",
    ]
    stress_f_a = [
        "Good choice. Start with the definitions and one practice problem to build momentum.",
        "Review the main terms first, then test yourself without looking at notes. Which term feels fuzzier?",
        "Glad to help! Pick one question you got stuck on and tell me what you notice first.",
    ]
    thanks_u = [
        "thanks", "thank you", "thanks a lot", "that makes sense thanks",
        "got it thanks", "ok cool", "awesome thank you", "appreciate it",
        "bye", "see ya", "goodbye", "gotta go", "talk later",
    ]
    thanks_a = [
        "You are welcome! Let me know if anything else comes up.",
        "Glad that helped! Good luck with your work.",
        "Anytime! Come back whenever you have another question.",
        "See you later! Good luck studying.",
    ]
    hw_u = [
        "just tell me the answer to 3x+4=19", "solve 2x - 5 = 11 for me",
        "what is x in 4x + 7 = 23?", "give me the answer to 5x - 10 = 15",
        "can you solve 3x - 9 = 12 for me?", "just give me the answer to 6x + 2 = 20",
        "solve 7x + 1 = 22", "tell me what x equals in 2x + 8 = 18",
        "is x = 4 the right answer for 3x + 2 = 14?", "check if x = 6 is right for 2x - 3 = 9",
        "just tell me which choice is right", "do my math homework for me",
        "give me the first step to solve 4x - 8 = 12", "what is the derivative of x^3 + 5x for my homework?",
        "solve this quadratic x^2 - 5x + 6 = 0 for me",
    ]
    hw_a = [
        "I will not give the final answer, since working it out helps it stick. Which variable are you trying to isolate, and what operation undoes the constant term?",
        "Let us work it through instead of jumping to the answer. What is currently attached to x, and which inverse operation removes the constant first?",
        "Try reasoning it out step by step: what do you want alone on one side, and how can you undo the addition or subtraction while keeping both sides balanced?",
        "You can check your own answer by plugging your value back into the original equation and seeing if both sides match. What happens when you substitute it?",
        "I cannot pick the answer for you, but think about which rule applies to this problem first. What part of the expression tells you which rule to use?",
    ]
    hw_f_u = [
        "i want to isolate x", "should i undo the constant first?",
        "i tried plugging it in", "i am still stuck", "can you just give a small hint?",
    ]
    hw_f_a = [
        "Right idea! Apply the same inverse operation to both sides to keep the equation balanced, then check what is left with x.",
        "Good start! Once the constant term is gone, think about which operation undoes the coefficient multiplying x.",
        "Nice check! If both sides simplify to the same number, your value works; if not, trace back which step changed the balance.",
    ]

    rows = []
    idx = 0
    # Generate varied 2-turn and 4-turn everyday chat dialogues
    for u in greetings_u:
        for a in greetings_a:
            rows.append((f"core|chat|greet|{idx}", [u, a]))
            idx += 1
            if idx % 2 == 0:
                fu, fa = rng.choice(follow_ok_u), rng.choice(follow_ok_a)
                rows.append((f"core|chat|greet_mt|{idx}", [u, a, fu, fa]))
                idx += 1
    for u in weekend_u:
        for a in weekend_a:
            rows.append((f"core|chat|smalltalk|{idx}", [u, a]))
            idx += 1
    for u in stress_u:
        for a in stress_a:
            rows.append((f"core|chat|stress|{idx}", [u, a]))
            idx += 1
            if idx % 2 == 0:
                fu, fa = rng.choice(stress_f_u), rng.choice(stress_f_a)
                rows.append((f"core|chat|stress_mt|{idx}", [u, a, fu, fa]))
                idx += 1
    for u in thanks_u:
        for a in thanks_a:
            rows.append((f"core|chat|wrap|{idx}", [u, a]))
            idx += 1
    for u in hw_u:
        for a in hw_a:
            rows.append((f"core|tutor|hint|{idx}", [u, a]))
            idx += 1
            if idx % 2 == 0:
                fu, fa = rng.choice(hw_f_u), rng.choice(hw_f_a)
                rows.append((f"core|tutor|hint_mt|{idx}", [u, a, fu, fa]))
                idx += 1
    return rows


def _build_rag_rows():
    """Deterministically generate ~18 varied RAG-conditioned dialogues per card
    from host/lm/fact_cards.py in train_lm.py's exact format:
        {"key": "<subj>|fact|<card_id>|<v>", "fact": card.text, "value": [u, a, ...]}
    """
    import fact_cards
    rng = random.Random(SEED + 404)

    def pick_topic_phrase(card):
        # Pick primary keyword(s) for natural student questions
        kws = [w for w, _ in card.keywords]
        return kws[0], (kws[1] if len(kws) > 1 else kws[0])

    # Subject-aware natural question templates
    q_templates = {
        "ez80": [
            "what does {k1} do in ez80?",
            "how does {k1} work on the ti-84 plus ce?",
            "can you explain {k1} in ez80 assembly?",
            "quick question about {k1} and {k2}",
            "what should i know about {k1}?",
            "help me understand {k1} on the ce",
            "explain {k1} simply",
            "how do i use {k1} correctly?",
            "tell me about {k1} in assembly",
            "what happens with {k1} on ez80?",
            "why is {k1} important for {k2}?",
            "remind me how {k1} works",
            "i forgot what {k1} does",
            "what is the rule for {k1}?",
            "give me a short summary of {k1}",
            "how does the ce handle {k1}?",
            "can you clarify {k1}?",
            "notes on {k1} please",
        ],
        "math": [
            "what is {k1}?",
            "can you explain {k1} in math?",
            "how does {k1} work?",
            "what does {k1} mean?",
            "help me understand {k1}",
            "give me a quick definition of {k1}",
            "how do you use {k1}?",
            "explain {k1} simply",
            "remind me about {k1} and {k2}",
            "i forgot what {k1} is",
            "quick summary of {k1} please",
            "can you review {k1} with me?",
            "what is the key idea behind {k1}?",
            "tell me about {k1}",
            "how do i recognize {k1}?",
            "what rule applies to {k1}?",
            "explain {k1} for my math class",
            "short explanation of {k1}",
        ],
        "science": [
            "what is {k1}?",
            "how does {k1} work?",
            "can you explain {k1} in science?",
            "why is {k1} important?",
            "help me understand {k1}",
            "what does {k1} mean?",
            "explain {k1} simply",
            "remind me about {k1} and {k2}",
            "quick summary of {k1} please",
            "i am studying {k1} for science",
            "tell me about {k1}",
            "what happens with {k1}?",
            "how does {k1} relate to {k2}?",
            "give me a short explanation of {k1}",
            "can you review {k1}?",
            "i forgot how {k1} works",
            "why does {k1} happen?",
            "explain {k1} for my quiz",
        ],
        "blue": [
            "how do i stay safe with {k1} on my calculator?",
            "what should i know about {k1} on the ti-84 ce?",
            "explain {k1} for calculator security",
            "how does {k1} affect my calculator?",
            "what are the risks with {k1}?",
            "help me understand {k1} and {k2}",
            "can you explain {k1}?",
            "how do i handle {k1} safely?",
            "remind me about {k1}",
            "is {k1} risky on a ti-84 ce?",
            "quick advice on {k1}",
            "tell me about {k1} in defensive security",
            "what is the best practice for {k1}?",
            "short summary of {k1}",
            "what happens with {k1}?",
            "how can i protect my calculator from {k1}?",
            "explain {k1} simply",
            "i have a question about {k1}",
        ],
        "red": [
            "how do i approach {k1} in authorized ce testing?",
            "explain {k1} for calculator security testing",
            "what should i look for with {k1}?",
            "how does {k1} work on ti-84 ce programs?",
            "help me understand {k1} and {k2}",
            "can you explain {k1}?",
            "what is the safe way to do {k1}?",
            "quick summary of {k1} for security research",
            "remind me about {k1}",
            "what matters most when doing {k1}?",
            "tell me about {k1}",
            "how do researchers handle {k1}?",
            "explain {k1} simply",
            "best practices for {k1}",
            "what causes issues with {k1}?",
            "short overview of {k1}",
            "how should i document or test {k1}?",
            "i have a question about {k1}",
        ],
    }

    # Natural grounded reply wrappers that keep the card's exact verified fact crisp
    reply_leads = [
        "{fact}",
        "{fact}",
        "{fact}",
        "In short, {fact_low}",
        "Here is the key point: {fact_low}",
        "Put simply, {fact_low}",
        "Remember that {fact_low}",
    ]
    follow_pairs = [
        ("thanks that makes sense", "You are welcome! Ask if you want to review another topic."),
        ("got it thanks", "Glad that helped! Let me know what you want to check next."),
        ("can you recap that briefly?", "Sure: {fact}"),
        ("ok cool", "Anytime! Tell me when you are ready for the next question."),
    ]

    # Special hint-card student prompts so hint-first tutoring triggers cleanly
    hint_prompts = {
        "math_hint_solve": [
            "just tell me the answer to 3x+4=19", "solve 2x - 5 = 11 for me",
            "solve 5x + 3 = 28", "give me the answer to 4x - 7 = 9",
            "what is x in 6x + 2 = 20?", "can you solve 3x - 8 = 10 for me?",
            "do my algebra homework problem 2x + 9 = 17", "tell me the answer to 7x - 14 = 0",
            "just solve 8x + 4 = 20", "help me solve 9x - 3 = 24, just the answer",
            "what is the solution to 5x - 15 = 10?", "give me x for 2x + 6 = 16",
            "solve this equation 4x + 12 = 32 for me", "answer 3x - 6 = 15 please",
            "can you tell me the answer to x/2 + 5 = 9?", "just give me the result of 6x - 12 = 18",
            "solve 10x + 5 = 45 right now", "what does x equal in 3x + 9 = 30?",
        ],
        "math_hint_check": [
            "is x = 5 correct for 3x + 4 = 19?", "can you confirm my answer x = 8?",
            "did i get the right answer?", "check if my solution is right",
            "am i right that x = 3?", "verify my answer for this equation",
            "is my answer wrong or right?", "confirm whether 12 is correct",
            "tell me if x = 4 works", "check my math answer please",
            "is y = 7 the right answer?", "did i solve this correctly?",
            "can you verify if my result is correct?", "am i wrong if i got x = 6?",
            "check if 9 is right", "confirm my homework answer",
            "tell me if my answer is right", "is 15 correct?",
        ],
        "math_hint_choice": [
            "which multiple choice option is right?", "pick the right choice for this quiz",
            "is choice a or b correct on my test?", "which option should i pick?",
            "help me pick the right multiple choice answer", "is c the right option?",
            "tell me which choice is correct", "which test option is best?",
            "choose between a, b, and c for me", "pick the right answer on this quiz",
            "which multiple choice answer is true?", "tell me whether a or d is right",
            "help with this multiple choice question", "what option is right?",
            "is option b right?", "which choice fits best?",
            "pick the correct quiz option", "tell me the right choice",
        ],
        "math_hint_stuck": [
            "i am totally stuck on this math problem", "i feel confused and lost on this problem",
            "can you give me a hint? i am stuck", "i do not know where to start on this problem",
            "i am confused about this homework problem", "give me a small hint please",
            "i am lost on this math question", "stuck on this problem, help",
            "i cannot figure out how to start this problem", "confused and stuck, any hint?",
            "this problem has me totally lost", "need a hint for my math problem",
            "i am really confused on how to begin", "stuck again on this problem",
            "can i get a gentle hint?", "i feel lost trying to set this up",
            "help me get unstuck on this problem", "i am confused where to start",
        ],
    }

    rows = []
    for card in fact_cards.CARDS:
        k1, k2 = pick_topic_phrase(card)
        qs = hint_prompts.get(card.card_id) or [t.format(k1=k1, k2=k2) for t in q_templates[card.subject]]
        fact = card.text
        # Lowercase leading char only if not an acronym/proper noun (e.g. DJNZ, VRAM, TI-84, ADL, Ohm's, Newton's, Bayes', DNA, I)
        first_tok = fact.split()[0]
        keep_cap = (first_tok.isupper() or first_tok.startswith(("TI-", "CE", "eZ", "DNA", "RAM", "VRAM", "Ohm", "Newton", "Bayes", "Taylor", "Pythagorean", "L'Hopital", "Earth", "I ")))
        fact_low = fact if keep_cap else (fact[0].lower() + fact[1:])
        for v_idx, q in enumerate(qs):
            lead = rng.choice(reply_leads)
            a = lead.format(fact=fact, fact_low=fact_low)
            if len(a) > MAX:
                a = fact
            turns = [q, a]
            if v_idx % 3 == 0:
                fu, fa = rng.choice(follow_pairs)
                fa = fa.format(fact=fact)
                if len(fa) <= MAX:
                    turns.extend([fu, fa])
            rows.append(dict(key=f"{card.subject}|fact|{card.card_id}|{v_idx}", fact=fact, value=turns))
    return rows


def build_clean_v3(out_dir):
    """Build low-entropy, balanced, RAG-aware calculator-assistant corpus in out_dir:
      - dialogues.jsonl: ~6K-9K simple-English Q&A (lang) + clean core chat/greetings/tutoring (core)
      - rag_dialogues.jsonl: ~2,070 verified fact/hint card dialogues across all 115 cards
      - distilled_clean.jsonl (+ distilled/dialogues.jsonl): non-#, hallucination-filtered distilled rows
    """
    from collections import Counter
    if str(Path(__file__).parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).parent))
    import fact_cards

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dist_dir = out / "distilled"
    dist_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load clean non-# distilled rows (read-only from host/distill/out/full/dialogues.jsonl)
    dist_src = Path(__file__).parents[1] / "distill" / "out" / "full" / "dialogues.jsonl"
    dist_rows = []
    dist_counts = Counter()
    ez80_dropped = 0
    for line in open(dist_src):
        row = json.loads(line)
        subj = row["key"].split("|")[0]
        turns = row["value"]
        if any("#" in t for t in turns):
            continue
        if any(not t or len(t) > MAX or not t.isascii() for t in turns):
            continue
        if subj == "ez80" and any(EZ80_BAD.search(t) for t in turns):
            ez80_dropped += 1
            continue
        dist_rows.append(row)
        dist_counts[subj] += 1

    for p in (out / "distilled_clean.jsonl", dist_dir / "dialogues.jsonl"):
        with open(p, "w") as fh:
            for r in dist_rows:
                fh.write(json.dumps(r) + "\n")

    # 2. Build common + study vocabulary from clean_v2 + distilled + fact_cards
    v2_path = ROOT / "clean_v2" / "dialogues.jsonl"
    v2_rows = [json.loads(l) for l in open(v2_path)]
    word_freq = Counter()
    for r in v2_rows:
        for t in r["value"]:
            word_freq.update(re.findall(r"[a-z]{3,}", t.lower()))
    common_vocab = {w for w, _ in word_freq.most_common(3000)}
    for r in dist_rows:
        for t in r["value"]:
            common_vocab.update(re.findall(r"[a-z]{3,}", t.lower()))
    for c in fact_cards.CARDS:
        common_vocab.update(re.findall(r"[a-z]{3,}", c.text.lower()))
        common_vocab.update(w for w, _ in c.keywords)

    # 3. Filter clean_v2 to low-entropy, simple-English everyday/study Q&A
    simple_rows = []
    for r in v2_rows:
        turns = r["value"]
        if META_TASK.search(turns[0]):
            continue
        if any(len(t) > 180 for t in turns[0::2]):
            continue
        if any(len(t) < 25 or len(t) > 220 for t in turns[1::2]):
            continue
        words = re.findall(r"[a-z]{3,}", " ".join(turns).lower())
        if len(words) < 6:
            continue
        cov = sum(1 for w in words if w in common_vocab) / len(words)
        if cov < 0.88:
            continue
        # Filter high proper-noun density (obscure people/places trivia)
        mid_caps = 0
        for t in turns:
            for m in re.finditer(r"(?<=[a-z0-9,]\s)([A-Z][a-zA-Z0-9'-]+)", t):
                if m.group(1) not in COMMON_CAPS and m.group(1).lower() not in common_vocab:
                    mid_caps += 1
        if mid_caps > 1:
            continue
        simple_rows.append(r)

    # 4. Combine simple_rows (lang) + clean distilled core + curated everyday chat/greetings/tutoring (core)
    core_dist = [r for r in dist_rows if r["key"].split("|")[0] == "core"]
    chat_rows = [dict(key=k, value=v) for k, v in _everyday_chat_rows()]
    main_rows = simple_rows + core_dist + chat_rows
    with open(out / "dialogues.jsonl", "w") as fh:
        for r in main_rows:
            fh.write(json.dumps(r) + "\n")

    # 5. Generate RAG-conditioned dialogues from fact_cards.py
    rag_rows = _build_rag_rows()
    with open(out / "rag_dialogues.jsonl", "w") as fh:
        for r in rag_rows:
            fh.write(json.dumps(r) + "\n")

    print({
        "simple_smoltalk": len(simple_rows),
        "core_distilled": len(core_dist),
        "core_chat_curated": len(chat_rows),
        "main_dialogues": len(main_rows),
        "rag_dialogues": len(rag_rows),
        "distilled_clean": len(dist_rows),
        "ez80_halluc_dropped": ez80_dropped,
        "distilled_by_subj": dict(dist_counts),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true",
                    help="build clean deduplicated multi-turn corpus (default --soda 0, no truncation)")
    ap.add_argument("--clean-v2", action="store_true",
                    help="expanded clean corpus with smart sentence shortening (default --soda 0)")
    ap.add_argument("--clean-v3", action="store_true",
                    help="low-entropy calculator-assistant corpus + RAG fact-card dialogues")
    ap.add_argument("--max-raw", type=int, default=1200,
                    help="max raw reply chars eligible for smart shortening in --clean-v2")
    ap.add_argument("--soda", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shards", type=int, help="smol-smoltalk train shards to use (default all)")
    args = ap.parse_args()
    if args.clean_v3:
        build_clean_v3(args.out or str(ROOT / "clean_v3"))
        return
    is_clean = args.clean or args.clean_v2
    if args.soda is None:
        args.soda = 0 if is_clean else 250000
    if args.out is None:
        args.out = str(ROOT / ("clean_v2" if args.clean_v2 else "clean" if args.clean else "lang"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    counts = {}
    if args.clean_v2:
        sources = (soda_clean(args.soda, rng), smoltalk_clean_v2(args.shards, max_raw=args.max_raw))
    elif args.clean:
        sources = (soda_clean(args.soda, rng), smoltalk_clean(args.shards))
    else:
        sources = (soda(args.soda, rng), smoltalk(args.shards))
    with open(out / "dialogues.jsonl", "w") as fh:
        for source in sources:
            for key, turns in source:
                fh.write(json.dumps(dict(key=key, value=turns)) + "\n")
                name = key.split("|")[1]
                counts[name] = counts.get(name, 0) + 1
    print(counts)


if __name__ == "__main__":
    main()
