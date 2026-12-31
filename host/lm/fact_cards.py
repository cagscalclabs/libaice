"""Curated, datasheet-verified fact and tutoring-hint cards for Tiny RAG (SEC_FACTS = 16).

Every card is plain printable ASCII, <= 120 chars, factually verified against
TI-84+ CE / eZ80 datasheets and standard high-school curricula.

Keyword hashing uses DJB2-16 (zero-multiply on eZ80):
    h = 5381
    for b in word.encode("ascii"):
        h = ((h * 33) + b) & 0xFFFF
"""
from collections import namedtuple
import re

Card = namedtuple("Card", ["subject", "card_id", "keywords", "text"])

WORD_RE = re.compile(r"[a-z0-9]{2,}")


def kw_hash16(word):
    """DJB2-16 hash over lowercase ASCII bytes."""
    h = 5381
    for b in word.lower().encode("ascii"):
        h = ((h * 33) + b) & 0xFFFF
    return h


def extract_word_hashes(text, limit=32):
    """Up to `limit` unique DJB2-16 hashes of [a-z0-9]{2,} words from normalized text."""
    seen = set()
    out = []
    for w in WORD_RE.findall(text.lower()):
        h = kw_hash16(w)
        if h not in seen:
            seen.add(h)
            out.append(h)
            if len(out) >= limit:
                break
    return out


def retrieve(prompt, cards=None, min_score=2):
    """Bit-exact reference retrieval matching intref.py and src/gen.inc (SEC_FACTS).

    Returns (index, card, score) or (None, None, 0) if no card reaches min_score.
    """
    if cards is None:
        cards = CARDS
    q_hashes = set(extract_word_hashes(prompt, limit=32))
    best_i, best_card, best_score = None, None, 0
    for i, card in enumerate(cards):
        score = 0
        for w, wt in card.keywords:
            if kw_hash16(w) in q_hashes:
                score += wt
        if score >= min_score and score > best_score:
            best_i, best_card, best_score = i, card, score
    return best_i, best_card, best_score


# ---------------------------------------------------------------------------
# 100 Verified Fact & Hint Cards (ez80: 30, math: 26, science: 24, blue: 10, red: 10)
# ---------------------------------------------------------------------------
CARDS = [
    # ==================== eZ80 / TI-84+ CE (30 cards) ====================
    Card(
        "ez80", "ez80_djnz",
        (("djnz", 3), ("loop", 1), ("loops", 1), ("decrement", 1), ("decrements", 1)),
        "DJNZ decrements B and jumps relative (-128 to +127 bytes) if B is not zero. It does not change flags.",
    ),
    Card(
        "ez80", "ez80_jp_jr",
        (("jp", 2), ("jr", 2), ("jump", 1), ("jumps", 1), ("relative", 1), ("absolute", 1), ("branch", 1)),
        "JR is a 2-byte relative jump (-128 to +127 bytes). JP is a 4-byte absolute jump to any 24-bit ADL address.",
    ),
    Card(
        "ez80", "ez80_call_ret_stack",
        (("ret", 2), ("return", 1), ("returns", 1), ("crash", 1), ("crashes", 1), ("push", 1), ("pop", 1), ("call", 1), ("stack", 1)),
        "In ADL mode CALL pushes a 3-byte return address and RET pops it. Every PUSH needs a matching POP or RET crashes.",
    ),
    Card(
        "ez80", "ez80_mlt",
        (("mlt", 3), ("multiply", 1), ("multiplies", 1), ("unsigned", 1), ("product", 1)),
        "MLT BC (also DE, HL, SP) multiplies the two low 8-bit halves as unsigned bytes into a 16-bit result in the pair.",
    ),
    Card(
        "ez80", "ez80_ldir",
        (("ldir", 3), ("lddr", 3), ("memcpy", 1), ("copy", 1), ("block", 1)),
        "LDIR copies BC bytes from (HL) to (DE) incrementing both. LDDR decrements. In ADL mode BC=0 copies 16 MB and crashes.",
    ),
    Card(
        "ez80", "ez80_adl_regs",
        (("adl", 2), ("register", 2), ("registers", 2), ("24bit", 2), ("bc", 1), ("de", 1), ("hl", 1)),
        "TI-84+ CE runs eZ80 at 48 MHz in ADL mode: BC, DE, HL, IX, IY and SP are 24-bit; A and F are 8-bit.",
    ),
    Card(
        "ez80", "ez80_iy_flags",
        (("iy", 2), ("d00080", 3), ("d00080h", 3), ("os", 1), ("flags", 1), ("preserve", 1)),
        "TI-OS uses IY as its flags pointer at D00080h. Save and restore IY before calling OS routines or returning to C.",
    ),
    Card(
        "ez80", "ez80_vram",
        (("vram", 3), ("d40000", 3), ("d40000h", 3), ("lcd", 2), ("screen", 1), ("pixel", 1), ("pixels", 1), ("draw", 1)),
        "VRAM starts at D40000h. The 320x240 LCD defaults to 16bpp (153600 bytes); writing past the end corrupts RAM.",
    ),
    Card(
        "ez80", "ez80_cedev_abi",
        (("cedev", 2), ("abi", 2), ("calling", 2), ("convention", 2), ("arguments", 1), ("sp", 1), ("clang", 1)),
        "CEdev pushes C args right-to-left in 3-byte slots (first at SP+3). Return in A (8b), HL (16/24b), E:UHL (32b). Keep IX.",
    ),
    Card(
        "ez80", "ez80_fileioc",
        (("fileioc", 3), ("getdataptr", 3), ("open", 1), ("read", 1), ("write", 1), ("appvar", 1), ("stale", 1)),
        "fileioc uses ti_Open, ti_Read, ti_Write, ti_GetDataPtr and ti_Close. Data pointers go stale if OS memory moves.",
    ),
    Card(
        "ez80", "ez80_keypadc",
        (("keypadc", 3), ("keypad", 2), ("scan", 1), ("kb", 2), ("f50010", 3), ("f50010h", 3), ("keys", 1), ("key", 1)),
        "The CE keypad matrix registers live at F50010h. In C, keypadc calls kb_Scan to update key group state.",
    ),
    Card(
        "ez80", "ez80_fasmg",
        (("fasmg", 3), ("assembler", 2), ("assemble", 2), ("libload", 2), ("toolchain", 1), ("build", 1)),
        "CEdev uses clang for C/C++ and fasmg with macros for assembly and LibLoad libraries (.8xv plus .lib descriptors).",
    ),
    Card(
        "ez80", "ez80_cemu",
        (("cemu", 3), ("debugger", 2), ("breakpoint", 2), ("breakpoints", 2), ("watchpoint", 2), ("emulator", 1), ("debug", 1)),
        "CEmu is a TI-84+ CE emulator with a debugger: breakpoints, watchpoints, memory/register views, and cycle counts.",
    ),
    Card(
        "ez80", "ez80_flags",
        (("flag", 2), ("flags", 2), ("carry", 2), ("zero", 1), ("parity", 2), ("overflow", 1), ("inc", 1), ("dec", 1)),
        "eZ80 flags are S (sign), Z (zero), H (half carry), P/V (parity/overflow), N (subtract), C (carry). 8-bit INC/DEC keep C.",
    ),
    Card(
        "ez80", "ez80_lea_pea",
        (("lea", 3), ("pea", 3), ("ix", 1), ("index", 1), ("offset", 1)),
        "LEA HL,IX+d computes an indexed 24-bit address into HL without modifying flags. PEA IX+d pushes that address.",
    ),
    Card(
        "ez80", "ez80_exx",
        (("exx", 3), ("shadow", 2), ("ex", 1), ("swap", 1), ("alternate", 1)),
        "EX AF,AF' and EXX swap A/F or BC/DE/HL with shadow registers in 1 cycle. Avoid them if TI-OS interrupts are enabled.",
    ),
    Card(
        "ez80", "ez80_usermem",
        (("usermem", 3), ("d1a881", 3), ("d1a881h", 3), ("ram", 1), ("flash", 1), ("archive", 1)),
        "TI-84+ CE has ~150 KB user RAM and ~3 MB archive flash. Assembly programs copy to userMem (D1A881h) to execute.",
    ),
    Card(
        "ez80", "ez80_archive_read",
        (("archived", 2), ("unarchive", 2), ("archive", 1), ("flash", 1), ("read", 1), ("write", 1)),
        "Archived AppVars can be read in place directly from flash memory, but must be unarchived into RAM before writing.",
    ),
    Card(
        "ez80", "ez80_ld24",
        (("ld", 2), ("load", 1), ("store", 1), ("pointer", 1), ("pointers", 1), ("addressing", 2)),
        "In ADL mode, 24-bit loads and stores like LD HL,(addr) and LD (HL),DE transfer three bytes in little-endian order.",
    ),
    Card(
        "ez80", "ez80_mnemonics",
        (("mnemonic", 2), ("mnemonics", 2), ("mov", 2), ("mvi", 2), ("x86", 2), ("instruction", 1), ("instructions", 1)),
        "The eZ80 uses Z80 mnemonics like LD, ADD, CP, JP, JR, CALL, RET and DJNZ. It has no MOV, MVI, or x86 instructions.",
    ),
    Card(
        "ez80", "ez80_bitops",
        (("cpl", 3), ("xor", 2), ("bitwise", 3), ("bit", 1), ("bits", 1), ("shift", 1), ("rotate", 2)),
        "AND/OR/XOR clear carry and set S, Z, P/V. CPL inverts all bits of A and sets H and N without changing Z or C.",
    ),
    Card(
        "ez80", "ez80_optimize",
        (("optimize", 2), ("optimization", 2), ("faster", 1), ("speed", 1), ("cycles", 2), ("unroll", 2), ("lut", 2)),
        "To optimize eZ80 code: count cycles in CEmu, keep hot values in registers, unroll loops, use LUTs, and prefer JR/DJNZ.",
    ),
    Card(
        "ez80", "ez80_signed_mlt",
        (("signed", 2), ("twos", 2), ("complement", 2), ("negative", 1), ("multiply", 1)),
        "Because MLT is unsigned, signed 8-bit multiplication subtracts the other operand from the high byte when an input < 0.",
    ),
    Card(
        "ez80", "ez80_cp",
        (("cp", 2), ("compare", 1), ("comparison", 1), ("branch", 1), ("equal", 1)),
        "CP subtracts an operand from A without changing A: Z=1 if equal, C=1 if A < operand (unsigned).",
    ),
    Card(
        "ez80", "ez80_shifts",
        (("sla", 3), ("sra", 3), ("srl", 3), ("rlca", 3), ("rrca", 3), ("shift", 1), ("shifts", 1)),
        "SLA shifts left into carry, SRL shifts right logically (0 into bit 7), and SRA shifts right arithmetically keeping sign.",
    ),
    Card(
        "ez80", "ez80_add_adc",
        (("add", 1), ("adc", 2), ("sbc", 2), ("sub", 2), ("arithmetic", 2)),
        "ADD/SUB ignore carry while ADC/SBC include it. In ADL mode, ADD HL,DE and SBC HL,BC operate on full 24-bit registers.",
    ),
    Card(
        "ez80", "ez80_stack_sp",
        (("sp", 2), ("stack", 2), ("push", 1), ("pop", 1), ("frame", 2)),
        "The eZ80 stack grows downward in RAM. In ADL mode PUSH/POP move 3 bytes; mismatched pushes corrupt the RET address.",
    ),
    Card(
        "ez80", "ez80_interrupts",
        (("interrupt", 2), ("interrupts", 2), ("di", 2), ("ei", 2), ("isr", 3)),
        "DI disables maskable interrupts and EI re-enables them. Preserve interrupt state and never corrupt IY during interrupts.",
    ),
    Card(
        "ez80", "ez80_ports",
        (("port", 2), ("ports", 2), ("in0", 3), ("out0", 3), ("mmio", 3), ("hardware", 1)),
        "eZ80 uses IN0/OUT0 for I/O ports and memory-mapped I/O (like LCD at E30000h and keypad at F50010h) for CE peripherals.",
    ),
    Card(
        "ez80", "ez80_cursor_ram",
        (("cursor", 2), ("e30800", 3), ("e30800h", 3), ("wait", 1), ("states", 1), ("lcd", 1)),
        "LCD cursor RAM at E30800h (1 KB) is fast scratch memory on CE. Disable the hardware cursor (E30C00h) before using it.",
    ),

    # ==================== High School Math (26 cards) ====================
    Card(
        "math", "math_function",
        (("function", 2), ("functions", 2), ("input", 1), ("output", 1), ("mapping", 2), ("vertical", 1)),
        "A function is a rule assigning every input in its domain to exactly one output in its range (passes vertical line test).",
    ),
    Card(
        "math", "math_slope",
        (("slope", 2), ("slopes", 2), ("line", 1), ("rise", 1), ("run", 1), ("steepness", 2), ("gradient", 2)),
        "Slope measures a line's rate of change: rise over run, m = (y2 - y1) / (x2 - x1). Positive slopes rise left to right.",
    ),
    Card(
        "math", "math_prime",
        (("prime", 2), ("primes", 2), ("composite", 2), ("divisible", 1), ("factor", 1)),
        "A prime number is an integer greater than 1 whose only positive divisors are 1 and itself, such as 2, 3, 5, 7, and 11.",
    ),
    Card(
        "math", "math_linear",
        (("linear", 2), ("intercept", 2), ("equation", 1), ("equations", 1), ("mx", 2)),
        "A linear equation forms a straight line, often written y = mx + b where m is the slope and b is the y-intercept.",
    ),
    Card(
        "math", "math_quadratic",
        (("quadratic", 2), ("quadratics", 2), ("parabola", 2), ("discriminant", 2), ("vertex", 2)),
        "A quadratic ax^2 + bx + c = 0 graphs a parabola. Its roots come from x = (-b +- sqrt(b^2 - 4ac)) / (2a).",
    ),
    Card(
        "math", "math_factoring",
        (("factor", 2), ("factoring", 2), ("factors", 2), ("polynomial", 1), ("roots", 1)),
        "Factoring writes a polynomial as a product of simpler expressions, letting you find roots by setting each factor to 0.",
    ),
    Card(
        "math", "math_exponent",
        (("exponent", 2), ("exponents", 2), ("power", 1), ("powers", 1), ("radical", 2), ("radicals", 2)),
        "An exponent shows repeated multiplication: a^m * a^n = a^(m+n), (a^m)^n = a^(mn), and a^0 = 1 for nonzero a.",
    ),
    Card(
        "math", "math_log",
        (("logarithm", 3), ("logarithms", 3), ("log", 2), ("logs", 2), ("ln", 2)),
        "A logarithm is the inverse of exponentiation: log_b(x) = y means b^y = x. Common log uses base 10; ln uses base e.",
    ),
    Card(
        "math", "math_derivative",
        (("derivative", 2), ("derivatives", 2), ("differentiate", 2), ("tangent", 1), ("calculus", 2)),
        "A derivative gives the instantaneous rate of change (slope of the tangent line) of a function at a point.",
    ),
    Card(
        "math", "math_integral",
        (("integral", 2), ("integrals", 2), ("integrate", 2), ("antiderivative", 3), ("area", 1)),
        "An integral accumulates change and finds signed area under a curve; it is the inverse operation of differentiation.",
    ),
    Card(
        "math", "math_trig",
        (("sine", 2), ("cosine", 2), ("tangent", 2), ("sin", 2), ("cos", 2), ("tan", 2), ("trigonometry", 2), ("trig", 2)),
        "In a right triangle (SOH-CAH-TOA): sin = opposite/hypotenuse, cos = adjacent/hypotenuse, tan = opposite/adjacent.",
    ),
    Card(
        "math", "math_pythagorean",
        (("pythagorean", 3), ("hypotenuse", 2), ("triangle", 1), ("right", 1)),
        "Pythagorean theorem: a^2 + b^2 = c^2 for a right triangle, where c is the hypotenuse opposite the 90-degree angle.",
    ),
    Card(
        "math", "math_probability",
        (("probability", 2), ("odds", 2), ("chance", 1), ("random", 1), ("independent", 1)),
        "Probability equals favorable outcomes divided by total equally likely outcomes, always between 0 (impossible) and 1.",
    ),
    Card(
        "math", "math_mean_median",
        (("mean", 2), ("median", 2), ("mode", 2), ("average", 2), ("statistics", 2)),
        "Mean is the sum divided by count, median is the middle sorted value, and mode is the most frequent value in a dataset.",
    ),
    Card(
        "math", "math_stddev",
        (("deviation", 2), ("variance", 2), ("spread", 1), ("distribution", 2)),
        "Standard deviation measures how spread out data values are around the mean; larger values mean wider spread.",
    ),
    Card(
        "math", "math_systems",
        (("system", 1), ("systems", 2), ("substitution", 2), ("elimination", 2), ("intersect", 2)),
        "A system of equations can be solved by graphing intersections, substitution, or elimination to cancel one variable.",
    ),
    Card(
        "math", "math_fractions",
        (("fraction", 2), ("fractions", 2), ("ratio", 2), ("ratios", 2), ("percent", 2), ("percents", 2), ("denominator", 2)),
        "To add or subtract fractions, use a common denominator. To divide by a fraction, multiply by its reciprocal.",
    ),
    Card(
        "math", "math_inequality",
        (("inequality", 2), ("inequalities", 2), ("greater", 1), ("less", 1), ("flip", 1)),
        "Solve inequalities like equations, except multiplying or dividing both sides by a negative number flips the sign.",
    ),
    Card(
        "math", "math_sequence",
        (("sequence", 2), ("sequences", 2), ("series", 2), ("arithmetic", 1), ("geometric", 2)),
        "Arithmetic sequences add a constant difference d each step; geometric sequences multiply by a constant ratio r.",
    ),
    Card(
        "math", "math_domain_range",
        (("domain", 2), ("range", 2), ("asymptote", 2), ("undefined", 1)),
        "Domain is the set of valid inputs (avoid dividing by 0 or even roots of negatives); range is the set of outputs.",
    ),
    Card(
        "math", "math_ti84_graph",
        (("graph", 2), ("graphing", 2), ("ti84", 2), ("window", 1), ("trace", 1), ("zoom", 1)),
        "On a TI-84+ CE, press Y= to enter a function, WINDOW or ZOOM to set bounds, and GRAPH or 2nd CALC to find zeros.",
    ),
    Card(
        "math", "math_geometry_area",
        (("circle", 2), ("circumference", 3), ("radius", 2), ("diameter", 2), ("pi", 2)),
        "A circle of radius r has circumference C = 2*pi*r and area A = pi*r^2, where diameter d = 2r.",
    ),
    # Hint-first tutoring cards (4 cards)
    Card(
        "math", "math_hint_solve",
        (("solve", 2), ("answer", 1), ("tell", 1), ("isolate", 1), ("equation", 1), ("homework", 2)),
        "Try working it step by step: which variable are you trying to isolate, and what inverse operation undoes the constant?",
    ),
    Card(
        "math", "math_hint_check",
        (("check", 1), ("correct", 1), ("confirm", 2), ("right", 1), ("wrong", 1), ("verify", 1)),
        "You can check your answer yourself by plugging your value back into the original equation to see if both sides match.",
    ),
    Card(
        "math", "math_hint_choice",
        (("choice", 1), ("option", 1), ("multiple", 1), ("pick", 1), ("quiz", 1), ("test", 1)),
        "Compare each option against the key rule or definition first. Which choices can you rule out, and why?",
    ),
    Card(
        "math", "math_hint_stuck",
        (("stuck", 1), ("confused", 1), ("lost", 1), ("problem", 1), ("hint", 2)),
        "Start by listing what information is given, what you need to find, and one rule or formula that connects them.",
    ),

    # ==================== College Math: Calculus, Linear Algebra, Prob (15 cards) ====================
    Card(
        "math", "cmath_chain_rule",
        (("chain", 1), ("rule", 1), ("composite", 1), ("composition", 2), ("inner", 1), ("outer", 1)),
        "Chain rule differentiates compositions: d/dx f(g(x)) = f'(g(x)) * g'(x). Differentiate outer, keep inner, times inner'.",
    ),
    Card(
        "math", "cmath_product_quotient",
        (("product", 1), ("quotient", 3), ("differentiation", 2), ("fg", 2), ("rule", 1)),
        "Product rule: (fg)' = f'g + fg'. Quotient rule: (f/g)' = (f'g - fg') / g^2 (low d-high minus high d-low over low^2).",
    ),
    Card(
        "math", "cmath_usub",
        (("usub", 3), ("substitution", 1), ("antiderivative", 2), ("du", 2), ("change", 1)),
        "Use u-substitution to reverse the chain rule: pick u = g(x) so du = g'(x)dx simplifies the integral into u alone.",
    ),
    Card(
        "math", "cmath_ibp",
        (("parts", 1), ("integration", 1), ("ibp", 3), ("dv", 2), ("uv", 2), ("vdu", 3)),
        "Integration by parts reverses the product rule: integral u dv = u*v - integral v du. Pick u using LIATE.",
    ),
    Card(
        "math", "cmath_lhopital",
        (("lhopital", 3), ("hopital", 3), ("indeterminate", 3), ("limit", 2), ("limits", 2)),
        "L'Hopital's rule applies to 0/0 or inf/inf limits: lim f(x)/g(x) = lim f'(x)/g'(x) when the new limit exists.",
    ),
    Card(
        "math", "cmath_series_tests",
        (("converge", 2), ("converges", 2), ("convergence", 2), ("diverge", 2), ("divergence", 2), ("comparison", 2)),
        "Ratio test checks L = lim |a_(n+1)/a_n| (L<1 converges, L>1 diverges). Comparison bounds terms by a known series.",
    ),
    Card(
        "math", "cmath_taylor",
        (("taylor", 3), ("maclaurin", 3), ("polynomial", 1), ("approximation", 2), ("power", 1)),
        "Taylor series expands f(x) around a as sum f^(n)(a)/n! * (x-a)^n. Maclaurin series is the special case centered at 0.",
    ),
    Card(
        "math", "cmath_eigen",
        (("eigenvalue", 3), ("eigenvalues", 3), ("eigenvector", 3), ("eigenvectors", 3), ("characteristic", 2)),
        "Eigenvector v != 0 satisfies Av = lambda*v. Find eigenvalues from det(A - lambda*I) = 0, then solve (A - lambda*I)v = 0.",
    ),
    Card(
        "math", "cmath_determinant",
        (("determinant", 3), ("det", 2), ("invertible", 3), ("singular", 3), ("inverse", 2), ("matrix", 2)),
        "A square matrix A is invertible iff det(A) != 0 (equivalently full rank, trivial null space, and no 0 eigenvalue).",
    ),
    Card(
        "math", "cmath_rref_rank",
        (("rref", 3), ("gaussian", 3), ("rank", 2), ("pivots", 3), ("pivot", 2), ("nullspace", 3)),
        "Row reduction (RREF) finds pivot columns. Rank is the pivot count; rank + nullity equals the number of columns.",
    ),
    Card(
        "math", "cmath_dot_cross",
        (("dot", 1), ("cross", 1), ("product", 1), ("orthogonal", 3), ("perpendicular", 2), ("vector", 2), ("vectors", 2)),
        "Dot product u.v = |u||v|cos(theta) is 0 if orthogonal. Cross product u x v is perpendicular to both, area |u||v|sin.",
    ),
    Card(
        "math", "cmath_bayes",
        (("bayes", 3), ("bayesian", 3), ("conditional", 2), ("posterior", 3), ("prior", 2)),
        "Bayes' theorem updates probabilities: P(A|B) = P(B|A)*P(A) / P(B), relating posterior to likelihood and prior.",
    ),
    Card(
        "math", "cmath_partial_grad",
        (("partial", 2), ("gradient", 2), ("multivariable", 3), ("directional", 2), ("steepest", 2)),
        "A partial derivative holds other variables constant. The gradient vector points in the direction of steepest ascent.",
    ),
    Card(
        "math", "cmath_ode_sep",
        (("differential", 2), ("ode", 3), ("separable", 3), ("integrating", 2), ("dy", 2)),
        "Solve a separable ODE dy/dx = g(x)h(y) by separating dy/h(y) = g(x)dx and integrating both sides plus a constant C.",
    ),
    Card(
        "math", "cmath_ftc",
        (("ftc", 3), ("fundamental", 2), ("definite", 2), ("bounds", 1), ("theorem", 1)),
        "Fundamental Theorem of Calculus: d/dx integral_a^x f(t)dt = f(x), and integral_a^b f(x)dx = F(b) - F(a) where F'=f.",
    ),

    # ==================== High School Science (24 cards) ====================
    Card(
        "science", "sci_ice_floats",
        (("ice", 2), ("float", 1), ("floats", 1), ("water", 1), ("freeze", 2), ("frozen", 2), ("buoyancy", 2)),
        "Ice floats because hydrogen bonds form an open lattice when water freezes, making ice less dense than liquid water.",
    ),
    Card(
        "science", "sci_sinkhole",
        (("sinkhole", 3), ("sinkholes", 3), ("limestone", 2), ("karst", 3), ("groundwater", 2)),
        "A sinkhole is a ground depression or hole formed when acidic groundwater slowly dissolves underground limestone rock.",
    ),
    Card(
        "science", "sci_photosynthesis",
        (("photosynthesis", 3), ("plants", 2), ("plant", 2), ("green", 2), ("chlorophyll", 3), ("leaves", 2)),
        "Plants look green because chlorophyll absorbs red and blue light for photosynthesis and reflects green wavelengths.",
    ),
    Card(
        "science", "sci_newton",
        (("newton", 2), ("newtons", 2), ("inertia", 3), ("force", 2), ("forces", 2), ("acceleration", 2), ("motion", 1)),
        "Newton's laws: 1st is inertia, 2nd is F = m*a, and 3rd says every action force has an equal and opposite reaction.",
    ),
    Card(
        "science", "sci_energy",
        (("kinetic", 2), ("potential", 1), ("energy", 2), ("conservation", 2), ("joule", 2), ("work", 1)),
        "Kinetic energy is motion (1/2 mv^2) and potential energy is stored position (mgh). Total energy is conserved.",
    ),
    Card(
        "science", "sci_ohm",
        (("ohm", 3), ("ohms", 1), ("voltage", 2), ("current", 1), ("resistance", 2), ("circuit", 2), ("circuits", 2)),
        "Ohm's law relates voltage, current, and resistance as V = I * R, where V is volts, I is amps, and R is ohms.",
    ),
    Card(
        "science", "sci_series_parallel",
        (("series", 1), ("parallel", 2), ("resistor", 2), ("resistors", 2), ("circuit", 1)),
        "In a series circuit, current is the same everywhere and resistances add. In parallel, voltage is shared across branches.",
    ),
    Card(
        "science", "sci_waves",
        (("wave", 2), ("waves", 2), ("wavelength", 3), ("frequency", 2), ("amplitude", 2), ("hertz", 2)),
        "Wave speed equals frequency times wavelength (v = f * lambda). Higher frequency means shorter wavelength at fixed speed.",
    ),
    Card(
        "science", "sci_light",
        (("light", 2), ("refraction", 3), ("reflection", 2), ("prism", 2), ("spectrum", 2), ("photon", 2)),
        "Light is an electromagnetic wave at ~3e8 m/s in vacuum. Refraction bends light when its speed changes between media.",
    ),
    Card(
        "science", "sci_sound",
        (("sound", 1), ("wave", 1), ("pitch", 2), ("decibel", 3), ("echo", 2), ("vibrations", 2), ("vacuum", 1)),
        "Sound is a mechanical wave needing a medium (air, water, solid). Pitch depends on frequency and loudness on amplitude.",
    ),
    Card(
        "science", "sci_atom",
        (("atom", 2), ("atoms", 2), ("proton", 2), ("protons", 2), ("neutron", 2), ("electron", 2), ("electrons", 2), ("nucleus", 2)),
        "An atom has protons (+) and neutrons (0) in its nucleus, surrounded by negatively charged electrons in orbitals.",
    ),
    Card(
        "science", "sci_periodic",
        (("periodic", 2), ("element", 2), ("elements", 2), ("valence", 3), ("isotope", 3), ("atomic", 2)),
        "The periodic table orders elements by atomic number (protons). Elements in the same column share valence electrons.",
    ),
    Card(
        "science", "sci_bonding",
        (("ionic", 3), ("covalent", 3), ("bond", 2), ("bonds", 2), ("bonding", 2), ("molecule", 2)),
        "Ionic bonds transfer electrons between metals and nonmetals; covalent bonds share electron pairs between nonmetals.",
    ),
    Card(
        "science", "sci_reactions",
        (("reaction", 2), ("reactions", 2), ("chemical", 2), ("catalyst", 3), ("endothermic", 1), ("exothermic", 3)),
        "Chemical reactions rearrange atoms while conserving mass. Exothermic releases heat; endothermic absorbs heat.",
    ),
    Card(
        "science", "sci_ph",
        (("ph", 3), ("acid", 2), ("acids", 2), ("base", 2), ("bases", 2), ("alkaline", 2), ("neutral", 1)),
        "The pH scale runs 0 to 14: below 7 is acidic (more H+), 7 is neutral (pure water), and above 7 is basic.",
    ),
    Card(
        "science", "sci_cell",
        (("cell", 2), ("cells", 2), ("mitochondria", 3), ("organelle", 3), ("membrane", 2), ("ribosome", 3)),
        "Cells are the basic units of life. The membrane controls transport, the nucleus holds DNA, and mitochondria make ATP.",
    ),
    Card(
        "science", "sci_dna",
        (("dna", 3), ("rna", 3), ("gene", 2), ("genes", 2), ("genetics", 2), ("chromosome", 2), ("allele", 3)),
        "DNA is a double helix of base pairs (A-T, C-G) that stores genetic instructions for building proteins via RNA.",
    ),
    Card(
        "science", "sci_mitosis",
        (("mitosis", 3), ("meiosis", 3), ("division", 1), ("gamete", 3)),
        "Mitosis divides one cell into two identical diploid body cells; meiosis makes four genetically unique haploid gametes.",
    ),
    Card(
        "science", "sci_evolution",
        (("evolution", 3), ("selection", 2), ("adaptation", 2), ("mutation", 2), ("species", 2)),
        "Natural selection favors heritable traits that improve survival and reproduction, gradually changing populations.",
    ),
    Card(
        "science", "sci_ecosystem",
        (("ecosystem", 3), ("food", 1), ("producer", 2), ("consumer", 2), ("decomposer", 3), ("ecology", 3)),
        "In an ecosystem, producers capture energy, consumers eat other organisms, and decomposers recycle nutrients.",
    ),
    Card(
        "science", "sci_gravity",
        (("gravity", 2), ("orbit", 2), ("orbits", 2), ("planet", 2), ("planets", 2), ("mass", 1), ("weight", 1)),
        "Gravity attracts all masses (F = G*m1*m2/r^2). Mass is constant matter; weight is gravitational force on that mass.",
    ),
    Card(
        "science", "sci_tectonics",
        (("earthquake", 2), ("earthquakes", 2), ("volcano", 2), ("tectonic", 3), ("plates", 2), ("mantle", 2)),
        "Earth's crust consists of moving tectonic plates; earthquakes and volcanoes cluster where plates collide or slide.",
    ),
    Card(
        "science", "sci_states",
        (("solid", 2), ("liquid", 2), ("gas", 2), ("plasma", 2), ("evaporation", 3), ("condensation", 3), ("density", 2)),
        "Solids keep shape and volume, liquids flow with fixed volume, and gases expand to fill space. Density = mass / volume.",
    ),
    Card(
        "science", "sci_method",
        (("hypothesis", 3), ("experiment", 2), ("control", 1), ("scientific", 2), ("observation", 2)),
        "The scientific method tests a falsifiable hypothesis with controlled experiments, changing one variable at a time.",
    ),

    # ==================== Defensive CE Security / Blue (10 cards) ====================
    Card(
        "blue", "blue_safe_game",
        (("safe", 1), ("trustworthy", 2), ("trust", 2), ("game", 1), ("download", 1), ("downloaded", 1), ("cemetech", 2), ("trusted", 1)),
        "Check if a CE program is from Cemetech or ticalc.org with source code, verify its SHA-256 hash, and test in CEmu first.",
    ),
    Card(
        "blue", "blue_malware_signs",
        (("malicious", 2), ("malware", 2), ("virus", 2), ("suspicious", 2), ("bad", 1), ("signs", 1)),
        "CE malware signs: deleting or hiding variables, unexpected archive writes, installing hooks, or tiny fetch loaders.",
    ),
    Card(
        "blue", "blue_hooks",
        (("hook", 2), ("hooks", 2), ("persistence", 3), ("persist", 2), ("survive", 1)),
        "TI-OS hooks run code on key presses or home-screen events and can persist after exit. A RAM clear removes most hooks.",
    ),
    Card(
        "blue", "blue_ram_reset",
        (("reset", 2), ("clear", 1), ("recovery", 2), ("wipe", 2), ("archive", 1)),
        "A RAM clear (2nd MEM Reset RAM) deletes unarchived variables but keeps archive. A full reset erases archive too.",
    ),
    Card(
        "blue", "blue_cemu_test",
        (("sandbox", 2), ("snapshot", 2), ("snapshots", 2), ("untrusted", 2), ("emulator", 1), ("unknown", 1)),
        "Test unknown CE programs in CEmu using a saved snapshot. Compare variables, RAM, and archive before and after.",
    ),
    Card(
        "blue", "blue_usb_share",
        (("usb", 2), ("cable", 2), ("transfer", 2), ("transfers", 2), ("share", 1), ("sharing", 1)),
        "Only connect your CE to trusted computers and cables: anyone with USB access can read, delete, or send variables.",
    ),
    Card(
        "blue", "blue_os_artifice",
        (("artifice", 3), ("jailbreak", 3), ("55", 1), ("update", 2), ("updates", 2), ("blocked", 1)),
        "TI-OS 5.5+ blocks assembly programs. Jailbreaks like arTIfiCE re-enable assembly, which also re-enables full RAM risk.",
    ),
    Card(
        "blue", "blue_backup_hash",
        (("backup", 2), ("backups", 2), ("sha256", 3), ("hash", 2), ("hashes", 2), ("checksum", 2)),
        "Back up with TI Connect CE before testing. Compute SHA-256 on a computer (shasum -a 256 / sha256sum / certutil).",
    ),
    Card(
        "blue", "blue_no_sandbox",
        (("antivirus", 3), ("password", 2), ("passwords", 2), ("permission", 1), ("permissions", 1), ("unsigned", 2)),
        "TI-84+ CE has no passwords, user accounts, or antivirus. Assembly has full RAM/archive access; programs are unsigned.",
    ),
    Card(
        "blue", "blue_incident",
        (("incident", 3), ("infected", 2), ("misbehaves", 2), ("compromised", 2), ("restore", 1)),
        "If a CE program misbehaves: stop running it, do not share it, note what changed, restore from backup, and report it.",
    ),

    # ==================== Authorized Security Testing / Red (10 cards) ====================
    Card(
        "red", "red_fuzz_appvar",
        (("fuzz", 3), ("fuzzing", 3), ("fuzzer", 3), ("parser", 2), ("appvar", 2), ("appvars", 2), ("malformed", 2)),
        "Fuzz an AppVar parser by generating malformed files, running scripted CEmu autotester passes, and shrinking crashes.",
    ),
    Card(
        "red", "red_scope",
        (("authorized", 2), ("authorization", 2), ("permission", 2), ("scope", 2), ("legal", 2), ("rules", 1)),
        "Only test software with the owner's written permission and clear scope. Never test school or other people's calculators.",
    ),
    Card(
        "red", "red_surface",
        (("surface", 2), ("attack", 2), ("inputs", 1), ("entry", 1), ("boundaries", 2)),
        "CE attack surface includes AppVars, programs, lists, strings, text input, USB/serial data, and OS hook handlers.",
    ),
    Card(
        "red", "red_overflow",
        (("overflow", 2), ("buffer", 1), ("bounds", 2), ("nul", 2), ("terminator", 2), ("length", 1)),
        "Common CE bugs include fixed-buffer copies without length checks, missing NUL terminators, and untrusted header lengths.",
    ),
    Card(
        "red", "red_wrap_stale",
        (("wraparound", 3), ("stale", 2), ("corrupt", 2), ("corruption", 2), ("imbalance", 2)),
        "Watch for 24-bit pointer wraparound, stack imbalance before RET, and stale fileioc data pointers after OS memory moves.",
    ),
    Card(
        "red", "red_reversing",
        (("reverse", 2), ("reversing", 2), ("disassemble", 3), ("disassembler", 3), ("020104", 3), ("020104h", 3)),
        "Disassemble CE binaries in CEmu's debugger. Calls into the OS jump table near 020104h reveal which OS routines are used.",
    ),
    Card(
        "red", "red_lab",
        (("lab", 2), ("setup", 1), ("snapshots", 1), ("autotester", 3), ("testing", 1)),
        "Run security tests first in CEmu with clean snapshots and backups. Use physical CE hardware only to confirm findings.",
    ),
    Card(
        "red", "red_impact",
        (("impact", 2), ("poc", 3), ("exploit", 2), ("harmless", 2), ("prove", 1)),
        "Prove vulnerability impact safely with a controlled crash or harmless marker. Never destroy data or exceed agreed scope.",
    ),
    Card(
        "red", "red_disclosure",
        (("disclosure", 3), ("report", 1), ("reporting", 1), ("reproduce", 2), ("responsible", 2), ("bug", 1)),
        "Write clear bug reports with version, repro steps, impact, and fix. Notify the author privately before public release.",
    ),
    Card(
        "red", "red_triage",
        (("crash", 2), ("triage", 3), ("shrink", 2), ("minimize", 2), ("repro", 2)),
        "When a fuzzer hits a crash or reset in CEmu, inspect PC/SP/registers and shrink the input to the smallest reproducer.",
    ),
]


def verify():
    """Validate ASCII, length <= 120, keyword format, unique IDs, and 0 DJB2-16 collisions."""
    ids = set()
    hash_to_word = {}
    for c in CARDS:
        assert c.card_id not in ids, f"duplicate card_id {c.card_id}"
        ids.add(c.card_id)
        assert 1 <= len(c.text) <= 120, f"{c.card_id} too long: {len(c.text)}"
        assert c.text.isascii() and all(32 <= ord(ch) < 127 for ch in c.text), f"non-printable in {c.card_id}"
        seen_w = set()
        for w, wt in c.keywords:
            assert WORD_RE.fullmatch(w), f"bad keyword {w!r} in {c.card_id}"
            assert wt in (1, 2, 3), f"bad weight {wt} in {c.card_id}"
            assert w not in seen_w, f"dup keyword {w!r} in {c.card_id}"
            seen_w.add(w)
            h = kw_hash16(w)
            if h in hash_to_word and hash_to_word[h] != w:
                raise AssertionError(f"DJB2-16 collision: {w!r} vs {hash_to_word[h]!r} -> {h:#06x}")
            hash_to_word[h] = w
    return len(CARDS), len(hash_to_word)


if __name__ == "__main__":
    n_cards, n_kw = verify()
    print(f"fact_cards.py OK: {n_cards} cards, {n_kw} unique keywords, 0 DJB2-16 collisions")
    probes = [
        "hi there", "how was your weekend?", "i feel really stressed about school",
        "what is a function?", "what is the slope of a line?", "what does prime number mean?",
        "just tell me the answer to 3x+4=19", "solve 2x - 5 = 11 for me",
        "why does ice float on water?", "what is a sinkhole?", "why are plants green?",
        "what does djnz do?", "my program crashes when it returns",
        "what is the difference between jp and jr?",
        "is this game safe to run?", "how do i fuzz an appvar parser?",
    ]
    for p in probes:
        idx, card, score = retrieve(p)
        hit = f"{card.card_id} (score={score}): {card.text[:70]}" if card else "NONE"
        print(f"  {p:45s} -> {hit}")
