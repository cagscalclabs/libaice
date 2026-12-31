#!/usr/bin/env python3
"""Generate individual subfield & character LAIP v4 AppVar packs (.8xg) for libaice.

Packs:
  - SNARK   : Matt Smith 11th-Doctor sarcastic calculator persona (from training/data/snark/)
  - ALGEBRA : Algebra (linear/quadratic equations, factoring, polynomials)
  - GEOM    : Geometry (proofs, triangles, circles, area/volume)
  - TRIG    : Trigonometry (unit circle, identities, law of sines/cosines)
  - CALC    : Calculus (limits, derivatives, integrals, Taylor series)
  - STATS   : Probability & Statistics (Bayes, mean/std dev, distributions)
  - PHYSICS : Physics (mechanics, E&M, waves, thermodynamics, astrophysics)
  - CHEM    : Chemistry (atomic structure, bonding, stoichiometry, acids/bases)
  - BIOLOGY : Biology (cells, DNA/genetics, metabolism, evolution, ecology)
  - CLANG   : C Programming & CEdev toolchain (pointers, structs, fileioc, graphx)
  - EZ80    : eZ80 Assembly & TI-84+ CE hardware (ADL mode, registers, VRAM)
  - CYBER   : Cybersecurity (memory safety, fuzzing, cryptography, web/appsec)

Modes:
  1) Local (default): Extracts subfield-matched Q&A from data/v5_qwen3/verified_dialogues.jsonl.xz
     + host/lm/fact_cards.py + curated subfield cards and trains HyperNet on CPU/GPU.
  2) Colab Qwen3 vLLM (--vllm): Expands each subfield with dozens/hundreds of Qwen3 Q&A pairs,
     producing rich multi-AppVar chained .8xg packs!
"""
import argparse
import json
import lzma
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "host" / "lm"))

import fact_cards  # noqa: E402
import converter as pack_builder  # noqa: E402

CURATED = {
    "ALGEBRA": [
        ("what is a function", "A function assigns each input x in its domain to exactly one output f(x) in its range, passing the vertical line test."),
        ("what is the quadratic formula", "For ax^2 + bx + c = 0, x = (-b +/- sqrt(b^2 - 4ac)) / (2a); the discriminant b^2 - 4ac counts real roots."),
        ("what is slope intercept form", "y = m*x + b, where m is slope (rise over run) and b is the y-intercept (0, b)."),
        ("how do you factor difference of squares", "a^2 - b^2 factors cleanly as (a - b)(a + b)."),
        ("what is a logarithm", "log_b(x) = y means b^y = x: a logarithm returns the exponent needed for base b to reach x."),
        ("what is an eigenvalue", "An eigenvalue lambda scales a nonzero eigenvector v under matrix A so A*v = lambda*v; solve det(A - lambda*I) = 0."),
        ("how do you solve systems of equations", "Solve systems via substitution, elimination (adding scaled equations to cancel a variable), or Gaussian row reduction."),
        ("what are exponent rules", "x^a * x^b = x^(a+b), (x^a)^b = x^(ab), x^(-a) = 1/x^a, and x^0 = 1 for x != 0."),
    ],
    "GEOM": [
        ("what is the pythagorean theorem", "In a right triangle with legs a, b and hypotenuse c: a^2 + b^2 = c^2."),
        ("what are triangle congruence rules", "Two triangles are congruent by SSS, SAS, ASA, AAS, or HL (for right triangles); AAA only proves similarity."),
        ("what is the sum of angles in a triangle", "Interior angles of any Euclidean triangle sum to 180 degrees (pi radians)."),
        ("what is the area and circumference of a circle", "For radius r: circumference C = 2*pi*r and area A = pi*r^2."),
        ("what is the volume of a sphere and cylinder", "Sphere volume is (4/3)*pi*r^3; cylinder volume is pi*r^2*h."),
        ("what are complementary vs supplementary angles", "Complementary angles sum to 90 degrees; supplementary angles sum to 180 degrees."),
        ("what is the distance formula", "Distance between (x1, y1) and (x2, y2) is sqrt((x2 - x1)^2 + (y2 - y1)^2), from the Pythagorean theorem."),
        ("what is a tangent line to a circle", "A tangent line touches a circle at exactly one point and is perpendicular to the radius drawn to that point."),
    ],
    "TRIG": [
        ("what is soh cah toa", "In a right triangle: sin = opposite/hypotenuse, cos = adjacent/hypotenuse, tan = opposite/adjacent."),
        ("what is the pythagorean trig identity", "sin^2(x) + cos^2(x) = 1 for all angles x; dividing by cos^2 gives tan^2(x) + 1 = sec^2(x)."),
        ("how do you convert degrees to radians", "Multiply degrees by pi/180 to get radians (180 deg = pi rad, 90 deg = pi/2, 30 deg = pi/6)."),
        ("what is the law of cosines", "c^2 = a^2 + b^2 - 2*a*b*cos(C), generalizing the Pythagorean theorem to any triangle."),
        ("what is the law of sines", "In any triangle, sin(A)/a = sin(B)/b = sin(C)/c."),
        ("what are double angle identities", "sin(2x) = 2*sin(x)*cos(x) and cos(2x) = cos^2(x) - sin^2(x) = 1 - 2*sin^2(x)."),
        ("what are exact sin cos values for 30 45 60", "sin(30)=1/2, sin(45)=sqrt(2)/2, sin(60)=sqrt(3)/2; cos reverses those values."),
        ("what is the unit circle", "On the unit circle x^2 + y^2 = 1 at angle theta, the point coordinates are (cos(theta), sin(theta))."),
    ],
    "CALC": [
        ("what is a derivative", "The derivative f'(x) measures the instantaneous rate of change (tangent slope) lim_{h->0} (f(x+h)-f(x))/h."),
        ("what is the power rule", "Power rule: d/dx [x^n] = n * x^(n-1)."),
        ("what is the product and quotient rule", "Product: (fg)' = f'g + fg'. Quotient: (f/g)' = (f'g - fg') / g^2."),
        ("what is the chain rule", "Chain rule: d/dx [f(g(x))] = f'(g(x)) * g'(x) - differentiate outer, multiply by inner derivative."),
        ("what is the fundamental theorem of calculus", "If F'(x) = f(x), then the definite integral of f(x) from a to b equals F(b) - F(a)."),
        ("when do you use integration by parts", "Use u dv = uv - v du for products like x*e^x, x*sin(x), or ln(x); pick u using LIATE."),
        ("what is lhopitals rule", "If lim f(x)/g(x) gives 0/0 or inf/inf, take lim f'(x)/g'(x) when that limit exists."),
        ("what is a taylor series", "A Taylor series approximates smooth f(x) around a using sum_{n>=0} f^(n)(a)/n! * (x-a)^n."),
    ],
    "STATS": [
        ("what is bayes theorem", "Bayes' theorem updates probability given evidence: P(A|B) = P(B|A) * P(A) / P(B)."),
        ("what is standard deviation vs variance", "Variance is the average squared deviation from the mean; standard deviation is its square root in original units."),
        ("what is conditional probability", "P(A|B) = P(A and B) / P(B) is the probability of A given that B occurred."),
        ("what is the normal distribution empirical rule", "In a normal distribution, ~68% lies within 1 SD of the mean, ~95% within 2 SD, and ~99.7% within 3 SD."),
        ("what is the central limit theorem", "Sample means of i.i.d. random variables approach a normal distribution as sample size n grows, regardless of population shape."),
        ("what is a p value", "A p-value is the probability of observing data at least as extreme as yours assuming the null hypothesis is true."),
        ("what is expected value", "Expected value E[X] is the probability-weighted average sum(x * P(X=x))."),
        ("what is permutation vs combination", "Permutations count ordered arrangements nPr = n!/(n-r)!; combinations ignore order nCr = n!/(r!(n-r)!)."),
    ],
    "PHYSICS": [
        ("what is newtons second law", "Newton's second law states F = m*a: net force equals mass times acceleration."),
        ("what is conservation of momentum", "Total linear momentum p = m*v of an isolated system remains constant in collisions and interactions."),
        ("what is kinetic vs potential energy", "Kinetic energy is KE = (1/2)*m*v^2; gravitational potential energy near Earth is PE = m*g*h."),
        ("what is ohms law", "Ohm's law relates voltage, current, and resistance: V = I * R, and electrical power is P = V * I."),
        ("why is the sky blue", "Air molecules scatter shorter blue wavelengths of sunlight much more strongly than red wavelengths (Rayleigh scattering)."),
        ("what is a black hole", "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, escapes past its event horizon."),
        ("how does the sun make energy", "The Sun fuses hydrogen nuclei into helium in its core, releasing nuclear binding energy (E = mc^2)."),
        ("what is doppler effect", "Wave frequency increases when source and observer approach and decreases when they move apart."),
    ],
    "CHEM": [
        ("why does ice float", "Freezing locks water molecules into an open hexagonal crystal lattice, making solid ice ~9% less dense than liquid water."),
        ("what is covalent vs ionic bonding", "Covalent bonds share electron pairs between atoms; ionic bonds transfer electrons to form oppositely charged ions."),
        ("what is ph scale", "pH = -log10([H+]) measures acidity from 0 (acidic) through 7 (neutral water) to 14 (basic/alkaline)."),
        ("what is a mole and avogadros number", "One mole equals 6.022e23 particles (Avogadro's number), linking atomic mass units to grams per mole."),
        ("what is the ideal gas law", "PV = nRT relates pressure P, volume V, moles n, gas constant R, and Kelvin temperature T."),
        ("what is oxidation vs reduction", "OIL RIG: Oxidation Is Loss of electrons (higher oxidation state); Reduction Is Gain of electrons."),
        ("what is le chateliers principle", "When a system at equilibrium is disturbed by concentration, pressure, or temperature change, it shifts to oppose the change."),
        ("what determines atomic number and isotopes", "Protons define atomic number (the element); isotopes of the same element differ in neutron count."),
    ],
    "BIOLOGY": [
        ("what is photosynthesis", "Plants use chlorophyll to convert sunlight, CO2, and water into glucose and oxygen in chloroplasts."),
        ("what is cellular respiration", "Cells oxidize glucose with O2 in mitochondria to produce ATP, CO2, and water."),
        ("what is dna vs rna", "DNA is double-stranded with deoxyribose and A-T/C-G bases for long-term storage; RNA is single-stranded with ribose and U instead of T."),
        ("what is mitosis vs meiosis", "Mitosis yields 2 genetically identical diploid cells for growth; meiosis yields 4 haploid gametes with genetic recombination."),
        ("what is natural selection", "Heritable traits that improve survival and reproduction become more common in a population over generations."),
        ("what do ribosomes do", "Ribosomes read mRNA codons and assemble amino acids into proteins (translation)."),
        ("what is osmosis", "Osmosis is passive diffusion of water across a semipermeable membrane toward higher solute concentration."),
        ("what is an enzyme", "An enzyme is a biological protein catalyst that lowers activation energy to speed up a specific biochemical reaction."),
    ],
    "CLANG": [
        ("what is a pointer in c", "A pointer stores a memory address (e.g. uint8_t *p = &x). Dereference with *p; on eZ80 ADL mode pointers are 24 bits (3 bytes)."),
        ("how big is int on ez80 ce", "In CEdev ADL mode, int and pointers are 24 bits (3 bytes, int24_t), short is 16 bits, and long is 32 bits."),
        ("how do i read an appvar in cedev", "Use fileioc: uint8_t h = ti_Open(\"NAME\", \"r\"); then ti_Read() or ti_GetDataPtr(h) for archived Flash pointers, and ti_Close(h)."),
        ("what is ti_GetDataPtr used for", "ti_GetDataPtr(h) returns a direct pointer to an open AppVar's payload in RAM or Flash archive without copying it."),
        ("how do i use 8bpp lcd mode on ti84 ce", "Set lcd_Control = (saved & ~0x0Eu) | 0x06u for 8bpp palettized VRAM at 0xD40000 (76,800 B), leaving 0xD52C00..0xD657FF free."),
        ("how do i prevent stack overflow in ez80 c", "Move large arrays (>256 B) out of local stack frames into static .bss globals, since TI-OS SPL stack is only ~4 KiB."),
        ("how do i make a libload library in cedev", "Write C sources with an exports.txt list and run ce-libify build --name MYLIB --depend fileioc to emit MYLIB.8xv and MYLIB.lib."),
        ("what is undefined behavior in c", "Operations with no standard guarantee: out-of-bounds access, signed overflow, null/dangling dereference, or use-after-free."),
        ("what is volatile in c", "volatile prevents compiler caching/reordering of loads and stores-required for hardware registers like 0xF20000 timers."),
        ("what is the difference between memcpy and memmove", "memcpy assumes non-overlapping buffers; memmove safely copies overlapping source and destination regions."),
    ],
    "EZ80": [
        ("what does djnz do", "In eZ80 assembly, DJNZ decrements B by 1 and jumps relative (-128..+127 B) if B != 0."),
        ("what is adl mode on ez80", "ADL=1 mode uses 24-bit addresses and 24-bit HL/DE/BC/IX/IY/SP registers across the TI-84+ CE's 16 MiB address space."),
        ("why does my ez80 asm crash on return", "Save/restore IX and IY if modified (TI-OS uses IY for system flags) and keep SP balanced on return."),
        ("where is vram on ti84 plus ce", "LCD VRAM spans 0xD40000..0xD657FF (153,600 B); in 8bpp mode, screen uses 0xD40000..0xD52BFF leaving 76,800 B free."),
        ("where is usermem on ti84 plus ce", "User programs load at userMem (0xD1A881); keep uncompressed binaries under ~61 KiB and archive large data in AppVars."),
        ("what are scratch registers in cedev abi", "AF, BC, DE, and HL are caller-saved scratch registers; IX is typically frame pointer and IY holds TI-OS flags."),
        ("what does lea do on ez80", "LEA reg, IX+d (or IY+d) computes a 24-bit address offset without modifying memory or flags."),
        ("how do interrupts and timers work on ce", "Hardware timers 1-3 at 0xF20000 count up/down at 32 KHz or 48 MHz CPU clock; use timer_GetSafe() for CPU-rate timers."),
    ],
    "CYBER": [
        ("what is a buffer overflow", "Writing past a buffer's bounds corrupts adjacent memory or return addresses; prevent with strict bounds checks and safe lengths."),
        ("what is fuzzing", "Fuzzing feeds mutated or malformed inputs to a parser or binary (in CEmu snapshots) to uncover crashes and edge-case bugs."),
        ("how do i test an untrusted 8xp safely", "Test untrusted .8xp/.8xv files in CEmu with saved snapshots first; TI-OS has no built-in exploit mitigation or permissions."),
        ("what is crc32 vs sha256", "CRC-32 detects accidental corruption quickly (not tamper-resistant); SHA-256 is a cryptographic hash resisting forgery."),
        ("what is sql injection", "SQL injection occurs when untrusted input alters query syntax; prevent it completely with parameterized prepared statements."),
        ("what is xss cross site scripting", "XSS injects attacker scripts into web pages; prevent with context-aware output encoding and strict Content Security Policy."),
        ("what is privilege escalation", "Privilege escalation exploits a bug or misconfiguration to obtain higher permissions than intended."),
        ("what is responsible disclosure", "Report vulnerabilities privately to maintainers with minimal proof-of-concept steps and agreed testing scope."),
    ],
}

SUBFIELD_META = {
    "ALGEBRA": {
        "title": "Algebra", "desc": "Equations, polynomials & matrices", "math_flag": True,
        "card_subj": ("math",),
        "kw_filter": ("algebra", "equation", "linear", "quadratic", "factor", "polynomial", "function", "matrix", "eigen", "logarithm", "slope", "variable", "exponent"),
        "vllm_topics": ["linear equations & inequalities", "quadratics & factoring", "exponents logarithms & functions", "systems & matrices/eigenvalues"],
    },
    "GEOM": {
        "title": "Geometry", "desc": "Proofs, triangles, circles & volume", "math_flag": False,
        "card_subj": ("math",),
        "kw_filter": ("geometry", "triangle", "circle", "angle", "pythagorean", "area", "volume", "perimeter", "congruent", "polygon", "parallel", "chord", "tangent"),
        "vllm_topics": ["triangle congruence & similarity", "circles tangents arcs & chords", "area surface area & 3D volumes", "coordinate geometry & proofs"],
    },
    "TRIG": {
        "title": "Trigonometry", "desc": "Unit circle, identities & laws", "math_flag": False,
        "card_subj": ("math",),
        "kw_filter": ("trig", "sine", "sin", "cosine", "cos", "tangent", "radian", "unit circle", "identity", "soh", "secant"),
        "vllm_topics": ["unit circle & radian measure", "trig identities & double angle", "law of sines & law of cosines", "inverse trig & graphing waves"],
    },
    "CALC": {
        "title": "Calculus", "desc": "Limits, derivatives & integrals", "math_flag": True,
        "card_subj": ("math",),
        "kw_filter": ("calculus", "limit", "derivative", "integral", "chain rule", "power rule", "taylor", "lhopital", "differential", "riemann", "slope"),
        "vllm_topics": ["limits & continuity", "derivatives product quotient chain rule", "integrals u-sub & by parts", "differential equations & Taylor series"],
    },
    "STATS": {
        "title": "Stats & Prob", "desc": "Bayes, variance & distributions", "math_flag": False,
        "card_subj": ("math",),
        "kw_filter": ("probability", "bayes", "mean", "median", "variance", "deviation", "distribution", "normal", "permutation", "combination", "dice", "p-value", "expected"),
        "vllm_topics": ["conditional probability & Bayes theorem", "permutations combinations & binomial", "mean variance standard deviation & z-score", "central limit theorem & hypothesis tests"],
    },
    "PHYSICS": {
        "title": "Physics", "desc": "Mechanics, E&M, waves & space", "math_flag": False,
        "card_subj": ("science",),
        "kw_filter": ("force", "newton", "mass", "velocity", "acceleration", "momentum", "energy", "gravity", "light", "wave", "electric", "ohm", "magnetic", "black hole", "sun", "quantum", "thermodynamic", "entropy", "doppler", "optics"),
        "vllm_topics": ["kinematics & Newton laws", "work energy & momentum", "electricity circuits & magnetism", "waves optics thermodynamics & astrophysics"],
    },
    "CHEM": {
        "title": "Chemistry", "desc": "Atoms, bonding, moles & pH", "math_flag": False,
        "card_subj": ("science",),
        "kw_filter": ("atom", "electron", "proton", "molecule", "bond", "ionic", "covalent", "acid", "base", "ph", "mole", "avogadro", "gas", "reaction", "oxidation", "reduction", "periodic", "ice", "water", "enthalpy"),
        "vllm_topics": ["atomic structure & periodic trends", "ionic covalent & intermolecular bonding", "stoichiometry moles & ideal gas law", "acids bases equilibrium & redox"],
    },
    "BIOLOGY": {
        "title": "Biology", "desc": "Cells, DNA, genetics & ecology", "math_flag": False,
        "card_subj": ("science",),
        "kw_filter": ("cell", "dna", "rna", "gene", "mitosis", "meiosis", "photosynthesis", "respiration", "protein", "ribosome", "enzyme", "evolution", "osmosis", "bacteria", "virus", "ecosystem", "organelle"),
        "vllm_topics": ["cell organelles & membrane transport", "photosynthesis & cellular respiration", "DNA replication transcription & translation", "mitosis meiosis genetics & evolution"],
    },
    "CLANG": {
        "title": "C & CEdev Dev", "desc": "C pointers, structs & CEdev", "math_flag": False,
        "card_subj": (),
        "kw_filter": ("pointer", "struct", "malloc", "fileioc", "graphx", "keypadc", "cedev", "volatile", "undefined"),
        "vllm_topics": ["C pointers arrays & pointer arithmetic", "C structs unions & memory layout", "CEdev fileioc AppVars & 8bpp VRAM", "C undefined behavior volatile & ce-libify"],
    },
    "EZ80": {
        "title": "eZ80 Assembly", "desc": "TI-84+ CE hardware & ASM", "math_flag": False,
        "card_subj": ("ez80",),
        "kw_filter": ("ez80", "djnz", "adl", "ix", "iy", "hl", "vram", "usermem", "interrupt", "timer", "register", "assembly", "ti-84"),
        "vllm_topics": ["eZ80 ADL mode 24-bit registers & instructions", "eZ80 loops DJNZ branches & stack ABI", "TI-84+ CE memory map Flash userMem VRAM", "TI-84+ CE LCD timers & keypad hardware"],
    },
    "CYBER": {
        "title": "Cybersecurity", "desc": "Defense, fuzzing & appsec", "math_flag": False,
        "card_subj": ("blue", "red"),
        "kw_filter": ("security", "overflow", "fuzz", "crc", "sha", "sql", "xss", "exploit", "snapshot", "cemu", "privilege", "hash", "crypto", "untrusted", "disclosure", "backup"),
        "vllm_topics": ["memory safety & buffer overflows", "fuzzing parsers & CEmu snapshot testing", "cryptography hashing & TLS", "web app security & responsible disclosure"],
    },
}


def load_subfield_qa(name: str, max_extra: int = 100):
    meta = SUBFIELD_META[name]
    pairs = list(CURATED[name])
    kws = meta["kw_filter"]
    want = set(meta["card_subj"])

    for card in fact_cards.CARDS:
        if card.subject in want:
            blob = (card.text + " " + " ".join(w for w, _ in card.keywords)).lower()
            if any(k in blob for k in kws):
                q = "what about " + " ".join(w for w, _ in card.keywords[:4])
                pairs.append((q, card.text))

    dlg_path = ROOT / "data" / "v5_qwen3" / "verified_dialogues.jsonl.xz"
    if dlg_path.exists() and want:
        added = 0
        with lzma.open(dlg_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip() or added >= max_extra:
                    continue
                row = json.loads(line)
                subj = row.get("key", "").split("|", 1)[0]
                if subj not in want:
                    continue
                vals = row.get("value", [])
                if len(vals) < 2:
                    continue
                q, a = vals[0].strip(), vals[1].strip()
                al = a.lower()
                if any(bad in al for bad in ("can't give", "cannot give", "i can't answer", "what do you think", "try breaking")):
                    continue
                blob = (row.get("key", "") + " " + q + " " + a).lower()
                if any(k in blob for k in kws) and 6 <= len(q) <= 120 and 15 <= len(a) <= 220:
                    pairs.append((q, a))
                    added += 1

    return pairs


def vllm_expand_subfield(llm, pack_name: str, topics: list[str], target_per_topic: int = 45):
    from vllm import SamplingParams
    prompts = [
        (
            f"<|im_start|>system\nYou generate concise factual flashcards/Q&A pairs for an offline TI-84+ CE subject pack ({pack_name}). "
            f"Output strictly JSON lines: {{\"q\": \"...\", \"a\": \"...\"}}. "
            f"Questions 4-12 words; answers 1-2 crisp sentences (<=180 plain ASCII chars, no refusals).<|im_end|>\n"
            f"<|im_start|>user\nGenerate {target_per_topic} distinct, accurate Q&A pairs covering: {t}.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        for t in topics
    ]
    sp = SamplingParams(temperature=0.75, top_p=0.92, max_tokens=1600)
    outs = llm.generate(prompts, sp)
    extra = []
    for o in outs:
        for line in o.outputs[0].text.splitlines():
            m = re.search(r"\{.*\}", line)
            if not m:
                continue
            try:
                obj = json.loads(m.group(0))
                q, a = str(obj.get("q", "")).strip(), str(obj.get("a", "")).strip()
                if 5 <= len(q) <= 120 and 15 <= len(a) <= 215:
                    extra.append((q, a))
            except Exception:
                pass
    return extra


def main():
    ap = argparse.ArgumentParser(description="Build subfield & character LAIP v4 AppVar packs (.8xg)")
    ap.add_argument("--out", default="training/out", help="Output directory for .8xg packs")
    ap.add_argument("--subjects", nargs="*", default=list(SUBFIELD_META.keys()),
                    help=f"Subfields to build ({' '.join(SUBFIELD_META.keys())})")
    ap.add_argument("--snark-bank", default="", help="Optional snark phrase_bank.json")
    ap.add_argument("--snark-data", default="", help="Optional snark_matrix_data.jsonl")
    ap.add_argument("--snark-ckpt", default="", help="Optional existing snark_matrix_ckpt.pt to pack directly")
    ap.add_argument("--vllm", action="store_true", help="Use Colab vLLM Qwen3 to expand each subfield pack")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--h-dim", type=int, default=24)
    ap.add_argument("--max-part-bytes", type=int, default=64000)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snark character pack
    if args.snark_ckpt:
        import torch
        ckpt = torch.load(args.snark_ckpt, map_location="cpu", weights_only=False)
        stream = pack_builder.serialize_stream(ckpt, "Snark (11th Doc)", "Sarcastic 48MHz Time Lord")
        xg, xvs = pack_builder.pack_laip4_chain(stream, "SNARK", out_dir, enable_math=True, max_part_bytes=args.max_part_bytes)
        print(f"[SNARK  ] packed from ckpt -> {xg} ({len(xvs)} AppVar(s), {len(stream):,} B stream)")
    elif args.snark_bank and args.snark_data:
        bank = json.loads(Path(args.snark_bank).read_text())
        rows = [json.loads(l) for l in Path(args.snark_data).read_text().splitlines() if l.strip()]
        ckpt = pack_builder.train_hypernet(bank, rows, epochs=max(args.epochs, 70), h_dim=args.h_dim)
        stream = pack_builder.serialize_stream(ckpt, "Snark (11th Doc)", "Sarcastic 48MHz Time Lord")
        xg, xvs = pack_builder.pack_laip4_chain(stream, "SNARK", out_dir, enable_math=True, max_part_bytes=args.max_part_bytes)
        print(f"[SNARK  ] trained & packed -> {xg} ({len(xvs)} AppVar(s), {len(stream):,} B stream)")

    llm = None
    if args.vllm:
        import torch
        from vllm import LLM
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0
        model_id = args.model
        if vram_gb < 28 and "32B" in model_id:
            model_id = "Qwen/Qwen3-14B-AWQ"
            print(f"[vLLM] GPU VRAM={vram_gb:.1f} GiB -> switching {args.model} -> {model_id}")
        llm = LLM(model=model_id, trust_remote_code=True, dtype="half", max_model_len=1536, gpu_memory_utilization=0.90)

    # 2. Individual subfield packs
    for name in args.subjects:
        meta = SUBFIELD_META[name]
        print(f"\n=== Building {name} ({meta['title']}) ===")
        pairs = load_subfield_qa(name)
        if llm is not None:
            v_pairs = vllm_expand_subfield(llm, name, meta["vllm_topics"])
            print(f"  vLLM distilled +{len(v_pairs)} Q&A pairs")
            pairs.extend(v_pairs)

        jsonl_tmp = tmp_dir / f"{name}.jsonl"
        with jsonl_tmp.open("w", encoding="utf-8") as f:
            for q, a in pairs:
                f.write(json.dumps({"prompt": q, "response": a}) + "\n")

        bank, rows = pack_builder.parse_user_dataset(jsonl_tmp, max_cores=1200, title=meta["title"])
        ckpt = pack_builder.train_hypernet(bank, rows, epochs=args.epochs, h_dim=args.h_dim)
        stream = pack_builder.serialize_stream(ckpt, meta["title"], meta["desc"])
        xg, xvs = pack_builder.pack_laip4_chain(
            stream, name, out_dir, enable_math=meta["math_flag"], max_part_bytes=args.max_part_bytes
        )
        print(f"[{name:7s}] {len(bank['cores'])} cores, {len(stream):,} B stream -> {xg} ({len(xvs)} AppVar(s): {', '.join(p.stem for p in xvs)})")


if __name__ == "__main__":
    main()
