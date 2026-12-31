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
    Card(
        "math", "math_triangle_area",
        (("triangle", 2), ("area", 1), ("base", 1), ("height", 1), ("heron", 3)),
        "Triangle area is A = (1/2)*base*height. Sum of interior angles is 180 degrees (pi radians).",
    ),
    Card(
        "math", "math_volume_sphere",
        (("sphere", 3), ("cylinder", 2), ("cone", 2), ("volume", 2)),
        "Sphere: V=(4/3)pi*r^3, A=4*pi*r^2. Cylinder: V=pi*r^2*h. Cone: V=(1/3)pi*r^2*h.",
    ),
    Card(
        "math", "math_logarithms",
        (("log", 2), ("logarithm", 3), ("ln", 2), ("natural", 1), ("base", 1)),
        "y = log_b(x) means b^y = x. Rules: log(ab)=log a+log b, log(a/b)=log a-log b, log(a^k)=k*log a.",
    ),
    Card(
        "math", "math_complex",
        (("complex", 2), ("imag", 2), ("euler", 2), ("conjugate", 2)),
        "Complex numbers have form a + bi where i^2 = -1. Conjugate is a - bi; modulus is sqrt(a^2 + b^2).",
    ),
    Card(
        "math", "math_unit_circle",
        (("unit", 1), ("circle", 1), ("radian", 2), ("radians", 2), ("degrees", 2)),
        "Convert degrees to radians by multiplying by pi/180. On the unit circle, (x, y) = (cos theta, sin theta).",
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

    # ==================== General / Core Chat & Knowledge (AILANG SEC_FACTS) ====================
    # Everyday conversation & greetings
    Card(
        "core", "core_greet",
        (("hello", 2), ("hey", 2), ("hi", 2), ("greetings", 2), ("howdy", 2), ("yo", 2), ("sup", 2)),
        "Hey! I am libaice, running offline on your TI-84 Plus CE. Ask me math, science, eZ80, or general questions.",
    ),
    Card(
        "core", "core_howareyou",
        (("how", 1), ("are", 1), ("you", 1), ("day", 2), ("doing", 2), ("weekend", 2), ("going", 1)),
        "Doing great at 48 MHz! What would you like to chat about or solve today?",
    ),
    Card(
        "core", "core_who",
        (("who", 2), ("what", 1), ("you", 1), ("libaice", 3), ("yourself", 2), ("name", 2)),
        "I am libaice, an offline AI library written in eZ80 assembly for the TI-84 Plus CE. No internet required.",
    ),
    Card(
        "core", "core_capabilities",
        (("help", 2), ("can", 1), ("you", 1), ("do", 1), ("features", 2), ("commands", 2)),
        "I solve algebra/calculus/arithmetic instantly, answer science & eZ80 questions, and chat. Press Y= for subject packs.",
    ),
    Card(
        "core", "core_thanks",
        (("thanks", 2), ("thank", 2), ("thx", 2), ("appreciate", 2)),
        "You're welcome! Let me know if you have another question.",
    ),
    Card(
        "core", "core_bye",
        (("bye", 2), ("goodbye", 2), ("cya", 2), ("later", 2), ("gn", 2)),
        "See you later! Press CLEAR on an empty line whenever you want to exit.",
    ),
    Card(
        "core", "core_joke",
        (("joke", 3), ("funny", 2), ("laugh", 2), ("humor", 2)),
        "Why was 6 afraid of 7? Because 7, 8, 9! (And on an eZ80, 255 + 1 wraps back to 0.)",
    ),
    Card(
        "core", "core_stressed",
        (("stressed", 2), ("tired", 2), ("overwhelmed", 2), ("anxious", 2), ("exam", 1), ("school", 1)),
        "Take a quick breath and break the work into one small step at a time. Want to review a specific topic?",
    ),
    Card(
        "core", "core_bored",
        (("bored", 2), ("boring", 2), ("nothing", 1), ("fun", 2)),
        "Try asking me to factor a quadratic, compute a derivative, explain a black hole, or tell a joke!",
    ),
    Card(
        "core", "core_good_morning",
        (("morning", 2), ("afternoon", 2), ("evening", 2), ("night", 2), ("good", 1)),
        "Good to see you! Ready to help with questions, math, or studying whenever you are.",
    ),
    # Astronomy & Space
    Card(
        "core", "core_sun",
        (("sun", 2), ("sunlight", 2), ("star", 1), ("solar", 1)),
        "The Sun is a G-type main-sequence star at the center of our solar system, powered by fusing hydrogen into helium.",
    ),
    Card(
        "core", "core_moon",
        (("moon", 2), ("lunar", 2), ("tidal", 2), ("orbit", 1)),
        "The Moon is Earth's only natural satellite (~384,400 km away). Its gravity is the main driver of ocean tides.",
    ),
    Card(
        "core", "core_earth",
        (("earth", 2), ("planet", 1), ("world", 1), ("globe", 2)),
        "Earth is the third planet from the Sun, ~12,742 km wide, with liquid water, an oxygen-rich atmosphere, and 1 moon.",
    ),
    Card(
        "core", "core_planets",
        (("planets", 3), ("solar", 1), ("system", 1), ("mercury", 2), ("mars", 2), ("jupiter", 2), ("saturn", 2)),
        "The 8 planets from the Sun: Mercury, Venus, Earth, Mars (rocky), Jupiter, Saturn (gas giants), Uranus, Neptune (ice).",
    ),
    Card(
        "core", "core_mars",
        (("mars", 3), ("red", 1), ("planet", 1), ("rover", 2)),
        "Mars is the fourth planet from the Sun. Iron oxide dust gives it a red color; it has two tiny moons, Phobos and Deimos.",
    ),
    Card(
        "core", "core_jupiter",
        (("jupiter", 3), ("largest", 1), ("giant", 1), ("spot", 1)),
        "Jupiter is the largest planet in the solar system, a gas giant mostly of hydrogen and helium with the Great Red Spot.",
    ),
    Card(
        "core", "core_saturn",
        (("saturn", 3), ("rings", 2)),
        "Saturn is the sixth planet from the Sun, famous for its bright ring system made of ice and rock particles.",
    ),
    Card(
        "core", "core_black_hole",
        (("black", 1), ("hole", 2), ("holes", 2), ("singularity", 3), ("horizon", 2)),
        "A black hole is a region where gravity is so strong that nothing, not even light, can escape past its event horizon.",
    ),
    Card(
        "core", "core_galaxy",
        (("galaxy", 3), ("milky", 2), ("way", 1), ("andromeda", 3)),
        "A galaxy is a vast system of billions of stars, gas, and dark matter bound by gravity. Ours is the Milky Way.",
    ),
    Card(
        "core", "core_light_speed",
        (("speed", 1), ("light", 2), ("lightyear", 3), ("photon", 2), ("vacuum", 1)),
        "Light travels at 299,792,458 m/s (~3e8 m/s) in vacuum. A light-year is the distance light covers in 1 yr (~9.46e12 km).",
    ),
    Card(
        "core", "core_gravity",
        (("gravity", 3), ("gravitational", 3), ("fall", 1), ("weight", 1)),
        "Gravity attracts all masses: F = G*m1*m2/r^2. Near Earth's surface, objects accelerate downward at g = 9.81 m/s^2.",
    ),
    Card(
        "core", "core_eclipse",
        (("eclipse", 3), ("solar", 1), ("lunar", 1), ("shadow", 1)),
        "A solar eclipse occurs when the Moon blocks the Sun; a lunar eclipse occurs when Earth casts its shadow on the Moon.",
    ),
    Card(
        "core", "core_seasons",
        (("seasons", 3), ("winter", 2), ("summer", 2), ("tilt", 2), ("axis", 1)),
        "Earth's 23.5-degree axial tilt causes seasons by changing sunlight angle and day length as Earth orbits the Sun.",
    ),
    Card(
        "core", "core_big_bang",
        (("big", 1), ("bang", 2), ("universe", 2), ("cosmos", 2)),
        "The Big Bang theory describes the universe expanding from a hot, dense state about 13.8 billion years ago.",
    ),
    # Earth, Weather & Nature
    Card(
        "core", "core_sky_blue",
        (("sky", 2), ("blue", 2), ("sunset", 2), ("rayleigh", 3)),
        "Rayleigh scattering makes the sky blue: air molecules scatter shorter blue wavelengths of sunlight much more than red.",
    ),
    Card(
        "core", "core_water",
        (("water", 2), ("h2o", 3), ("boil", 2), ("freeze", 2), ("boiling", 2)),
        "Water (H2O) freezes at 0 C (32 F) and boils at 100 C (212 F) at 1 atm. Ice floats because solid water is less dense.",
    ),
    Card(
        "core", "core_ice_float",
        (("ice", 2), ("float", 2), ("floats", 2), ("density", 1)),
        "Ice floats because hydrogen bonds lock water into an open hexagonal crystal that is less dense than liquid water.",
    ),
    Card(
        "core", "core_sinkhole",
        (("sinkhole", 3), ("sinkholes", 3), ("karst", 3), ("limestone", 2)),
        "A sinkhole forms when acidic groundwater dissolves underground rock (like limestone) until the surface roof collapses.",
    ),
    Card(
        "core", "core_volcano",
        (("volcano", 3), ("volcanoes", 3), ("lava", 2), ("magma", 3), ("eruption", 2)),
        "Volcanoes erupt when pressurized magma rises through Earth's crust. Viscous gas-rich magma explodes; runny magma flows.",
    ),
    Card(
        "core", "core_earthquake",
        (("earthquake", 3), ("earthquakes", 3), ("seismic", 3), ("tectonic", 2), ("plates", 1)),
        "Earthquakes happen when tectonic plates suddenly slip along a fault, releasing stored elastic energy as seismic waves.",
    ),
    Card(
        "core", "core_weather",
        (("rain", 2), ("cloud", 2), ("clouds", 2), ("evaporation", 2), ("condensation", 2)),
        "Water evaporates, rises, cools, and condenses on tiny dust particles to form clouds; droplets fall as rain when heavy.",
    ),
    Card(
        "core", "core_lightning",
        (("lightning", 3), ("thunder", 3), ("storm", 1)),
        "Lightning is a massive static discharge between charged storm clouds and ground. Thunder is the rapid air shockwave.",
    ),
    Card(
        "core", "core_rainbow",
        (("rainbow", 3), ("prism", 2), ("spectrum", 2)),
        "Rainbows form when sunlight refracts and reflects inside raindrops, dispersing into colors red to violet (ROYGBIV).",
    ),
    Card(
        "core", "core_wind",
        (("wind", 2), ("breeze", 2), ("hurricane", 3), ("tornado", 3)),
        "Wind is air moving from high to low pressure, driven by uneven solar heating and deflected by Earth's rotation.",
    ),
    Card(
        "core", "core_atmosphere",
        (("atmosphere", 3), ("air", 2), ("nitrogen", 2), ("oxygen", 2), ("ozone", 3)),
        "Earth's atmosphere is ~78% nitrogen, 21% oxygen, and 1% argon/CO2. The ozone layer absorbs harmful UV radiation.",
    ),
    Card(
        "core", "core_greenhouse",
        (("greenhouse", 3), ("climate", 2), ("warming", 2), ("co2", 2)),
        "Greenhouse gases (CO2, methane, water vapor) let sunlight in but trap outgoing infrared heat, warming Earth's surface.",
    ),
    # Core Science & Biology
    Card(
        "core", "core_atom",
        (("atom", 3), ("atoms", 3), ("proton", 2), ("neutron", 2), ("electron", 2)),
        "An atom has a dense nucleus of positive protons and neutral neutrons, surrounded by negatively charged electrons.",
    ),
    Card(
        "core", "core_dna",
        (("dna", 3), ("rna", 2), ("gene", 2), ("genes", 2), ("genetics", 3)),
        "DNA is a double-helix molecule encoding genetic instructions using four bases: A pairs with T, and C pairs with G.",
    ),
    Card(
        "core", "core_photosynthesis",
        (("photosynthesis", 3), ("chlorophyll", 3), ("plants", 2), ("green", 1)),
        "Photosynthesis converts sunlight, water, and CO2 into glucose and O2: 6CO2 + 6H2O -> C6H12O6 + 6O2.",
    ),
    Card(
        "core", "core_cell",
        (("cell", 2), ("cells", 2), ("mitochondria", 3), ("nucleus", 2)),
        "Cells are the basic units of life. Eukaryotic cells have a nucleus (DNA) and mitochondria (ATP energy production).",
    ),
    Card(
        "core", "core_electricity",
        (("electricity", 3), ("voltage", 2), ("current", 2), ("resistance", 2), ("ohm", 3)),
        "Electricity is flowing charge. Ohm's Law links voltage, current, and resistance: V = I * R; Power P = V * I.",
    ),
    Card(
        "core", "core_magnet",
        (("magnet", 3), ("magnetic", 3), ("magnetism", 3), ("poles", 1)),
        "Magnets have north and south poles: opposites attract, likes repel. Moving electric charges create magnetic fields.",
    ),
    Card(
        "core", "core_sound",
        (("sound", 2), ("decibel", 3), ("echo", 2), ("frequency", 1), ("pitch", 2)),
        "Sound is a longitudinal pressure wave (~343 m/s in air, none in vacuum). Higher frequency produces higher pitch.",
    ),
    Card(
        "core", "core_energy",
        (("energy", 2), ("kinetic", 2), ("potential", 2), ("conservation", 2), ("joule", 2)),
        "Energy cannot be created or destroyed, only transformed. Kinetic KE = (1/2)mv^2; gravitational potential PE = mgh.",
    ),
    Card(
        "core", "core_relativity",
        (("relativity", 3), ("einstein", 3), ("mc2", 3)),
        "Einstein's relativity links mass and energy (E = mc^2) and shows time slows near light speed or strong gravity.",
    ),
    Card(
        "core", "core_fire",
        (("fire", 2), ("flame", 2), ("combustion", 3), ("burn", 2)),
        "Fire is rapid exothermic oxidation (combustion) requiring three things: fuel, oxygen, and heat (the fire triangle).",
    ),
    # Computing, Tech & TI-84 Plus CE
    Card(
        "core", "core_ti84",
        (("ti84", 3), ("calculator", 2), ("ce", 1), ("specs", 2), ("hardware", 2)),
        "TI-84 Plus CE: 48 MHz eZ80 CPU, 256 KB SRAM (~154 KB user RAM), 4 MB Flash (~3 MB archive), 320x240 16-bit color LCD.",
    ),
    Card(
        "core", "core_cpu",
        (("cpu", 3), ("processor", 3), ("clock", 1), ("mhz", 2), ("ghz", 2)),
        "A CPU fetches, decodes, and executes instructions from memory. Clock speed (MHz/GHz) is how many cycles run per second.",
    ),
    Card(
        "core", "core_ram_flash",
        (("ram", 2), ("flash", 2), ("memory", 2), ("storage", 2), ("archive", 2)),
        "RAM is fast volatile working memory (lost without power). Flash/archive is non-volatile storage kept when turned off.",
    ),
    Card(
        "core", "core_binary",
        (("binary", 3), ("bits", 2), ("byte", 2), ("hex", 2), ("bytes", 2)),
        "Computers store data in binary (base 2: 0 and 1). 1 byte = 8 bits (0..255). Hex (base 16: 0-9, A-F) packs 4 bits/digit.",
    ),
    Card(
        "core", "core_ai",
        (("ai", 2), ("neural", 2), ("llm", 3), ("machine", 1), ("learning", 1)),
        "Neural nets learn patterns by tuning weights. libaice combines ternary weights, Flash facts, and symbolic math.",
    ),
    Card(
        "core", "core_internet",
        (("internet", 3), ("wifi", 3), ("http", 3), ("tcp", 3), ("ip", 2)),
        "The Internet routes data packets between networks using IP addresses and protocols like TCP, HTTP, and DNS.",
    ),
    Card(
        "core", "core_algorithm",
        (("algorithm", 3), ("algorithms", 3), ("complexity", 2), ("sorting", 2)),
        "An algorithm is a finite step-by-step procedure to solve a problem. Efficiency is measured in Big-O time and memory.",
    ),
    # Core Math & Reference
    Card(
        "core", "core_pi",
        (("pi", 2), ("314", 3), ("circle", 1)),
        "Pi (~3.14159265) is the irrational ratio of any circle's circumference to its diameter: C = pi*d, A = pi*r^2.",
    ),
    Card(
        "core", "core_pythagoras",
        (("pythagorean", 3), ("pythagoras", 3), ("hypotenuse", 3), ("right", 1), ("triangle", 1)),
        "Pythagorean theorem for a right triangle with legs a, b and hypotenuse c: a^2 + b^2 = c^2.",
    ),
    Card(
        "core", "core_quadratic",
        (("quadratic", 3), ("formula", 2), ("parabola", 2)),
        "Quadratic formula for ax^2 + bx + c = 0: x = (-b +/- sqrt(b^2 - 4ac)) / (2a). Tip: type 'solve x^2-5x+6=0'!",
    ),
    Card(
        "core", "core_prime",
        (("prime", 3), ("primes", 3), ("composite", 2)),
        "A prime number is an integer > 1 divisible only by 1 and itself: 2, 3, 5, 7, 11, 13, 17, 19, 23, 29...",
    ),
    Card(
        "core", "core_fibonacci",
        (("fibonacci", 3), ("golden", 2), ("phi", 2)),
        "Fibonacci adds the two prior terms: 0, 1, 1, 2, 3, 5, 8, 13, 21... Ratios approach the golden ratio phi ~ 1.618.",
    ),
    Card(
        "core", "core_temp_conv",
        (("celsius", 3), ("fahrenheit", 3), ("kelvin", 3), ("temperature", 2)),
        "Temperature conversions: F = (9/5)*C + 32, C = (5/9)*(F - 32), K = C + 273.15.",
    ),
    Card(
        "core", "core_metric",
        (("metric", 3), ("kilometer", 2), ("kilogram", 2), ("meter", 2), ("mile", 2)),
        "Metric prefixes: kilo=10^3, centi=10^-2, milli=10^-3, micro=10^-6. 1 inch = 2.54 cm, 1 mile ~ 1.609 km, 1 kg ~ 2.205 lb.",
    ),
    # World Geography & History Basics
    Card(
        "core", "core_continents",
        (("continents", 3), ("continent", 3), ("oceans", 2), ("ocean", 2)),
        "7 continents: Asia, Africa, North America, South America, Antarctica, Europe, Australia. 5 oceans: Pacific is largest.",
    ),
    Card(
        "core", "core_everest",
        (("everest", 3), ("tallest", 2), ("highest", 2), ("mountain", 2)),
        "Mount Everest in the Himalayas is Earth's highest mountain above sea level at 8,849 meters (29,032 feet).",
    ),
    Card(
        "core", "core_rivers",
        (("nile", 3), ("amazon", 3), ("longest", 2), ("river", 2)),
        "The Nile (~6,650 km) and Amazon (~6,400 km) are Earth's longest rivers; the Amazon carries the most water by volume.",
    ),
    Card(
        "core", "core_ww2",
        (("ww2", 3), ("wwii", 3), ("world", 1), ("war", 2)),
        "World War I ran 1914-1918; World War II ran 1939-1945, ending after Allied victory in Europe and the Pacific.",
    ),
    Card(
        "core", "core_constitution",
        (("constitution", 3), ("amendments", 2), ("rights", 1), ("1776", 3), ("independence", 2)),
        "US Declaration of Independence: July 4, 1776. US Constitution: written in 1787 (Bill of Rights ratified 1791).",
    ),

    # ==================== Extra Science Cards (Astronomy & Everyday Physics) ====================
    Card(
        "science", "sci_sun",
        (("sun", 2), ("star", 2), ("fusion", 2), ("solar", 1)),
        "The Sun is a G-type main-sequence star powered by nuclear fusion converting ~600M tons of hydrogen to helium per second.",
    ),
    Card(
        "science", "sci_black_hole",
        (("black", 1), ("hole", 2), ("holes", 2), ("horizon", 2), ("singularity", 3)),
        "A black hole forms when a massive star collapses so escape velocity exceeds light speed c at the event horizon.",
    ),
    Card(
        "science", "sci_light_speed",
        (("speed", 1), ("light", 2), ("photon", 2), ("wavelength", 2)),
        "Light speed in vacuum is c = 2.998e8 m/s. Wave equation: c = lambda * f; photon energy E = h * f.",
    ),
    Card(
        "science", "sci_tides",
        (("moon", 2), ("tidal", 3), ("tide", 3), ("gravity", 1)),
        "Ocean tides are caused mainly by the Moon's gravitational gradient across Earth (with a smaller pull from the Sun).",
    ),
    Card(
        "science", "sci_seasons",
        (("seasons", 3), ("tilt", 2), ("equinox", 3), ("solstice", 3)),
        "Earth's 23.5-deg axial tilt changes solar elevation and day length over its orbit, creating summer and winter seasons.",
    ),
    Card(
        "science", "sci_sky_blue",
        (("sky", 2), ("blue", 2), ("rayleigh", 3), ("scatter", 2)),
        "Rayleigh scattering scales as 1/wavelength^4, so short blue wavelengths scatter across the sky far more than red.",
    ),
    Card(
        "science", "sci_doppler",
        (("doppler", 3), ("pitch", 2), ("decibel", 3), ("wavelength", 1)),
        "The Doppler effect shifts observed wave frequency/pitch higher when approaching and lower when moving away.",
    ),
    Card(
        "science", "sci_electricity",
        (("voltage", 2), ("current", 2), ("resistance", 2), ("ohm", 3), ("circuit", 2)),
        "Ohm's Law: V = I * R. Electrical power: P = V * I = I^2 * R. Series adds R; parallel adds 1/R.",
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
