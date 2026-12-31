"""Deterministic symbolic math & expression router for libaice.

100% integer/rational exact arithmetic designed to match src/math.inc on the
TI-84 Plus CE (signed 24-bit eZ80 ADL) byte-for-byte.
"""

F_VARS = 1 << 0
F_DERIV = 1 << 1
F_INTEG = 1 << 2
F_DEG = 1 << 3
F_FACTOR = 1 << 4
F_SOLVE = 1 << 5
F_EVAL = 1 << 6

MATH_OPS = set("+-*/^=()")
ARITH_OPS = set("+-*/^")
BIN_OPS = set("+-*/^=")
MAX_INT = 2000000
MAX_FRAC = 2000
MAX_COEFF = 32767


def gcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a or 1


def isqrt(n):
    if n < 0:
        return -1
    r = 0
    bit = 1 << 22
    while bit > n:
        bit >>= 2
    while bit:
        if n >= r + bit:
            n -= r + bit
            r = (r >> 1) + bit
        else:
            r >>= 1
        bit >>= 2
    return r


def fmt_frac(num, den):
    if den < 0:
        num, den = -num, -den
    g = gcd(num, den)
    num //= g
    den //= g
    if den == 1:
        return str(num)
    return f"{num}/{den}"


def extract_expr(s):
    """Extract the last contiguous algebraic/arithmetic expression from normalized s."""
    raw_words = s.split(" ")
    tokens = []  # list of (kind, text): kind = 0 none, 1 single_alpha, 2 strong
    for rw in raw_words:
        w = rw
        while w and w[-1] in ".?!,":
            w = w[:-1]
        if not w:
            tokens.append((0, ""))
            continue
        ok = True
        prev_alpha = False
        has_strong = False
        for c in w:
            is_a = "a" <= c <= "z"
            is_d = "0" <= c <= "9"
            is_o = c in MATH_OPS
            if not (is_a or is_d or is_o):
                ok = False
                break
            if is_a and prev_alpha:
                ok = False
                break
            prev_alpha = is_a
            if is_d or is_o:
                has_strong = True
        if not ok:
            tokens.append((0, ""))
        elif has_strong:
            tokens.append((2, w))
        else:
            # Single letter a..z
            tokens.append((1, w))

    # Find last maximal contiguous run of kind in {1, 2} containing at least one kind == 2.
    best = None
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i][0] == 0:
            i += 1
            continue
        j = i
        has_strong = False
        while j < n and tokens[j][0] != 0:
            if tokens[j][0] == 2:
                has_strong = True
            j += 1
        if has_strong:
            best = (i, j)
        i = j

    if best is None:
        return None
    L, R = best
    # Trim leading standalone 'a' or 'i' unless immediately followed by binary operator.
    while L < R - 1 and tokens[L][0] == 1 and tokens[L][1] in ("a", "i"):
        nxt = tokens[L + 1][1]
        if nxt and nxt[0] in BIN_OPS:
            break
        L += 1
    # Trim trailing standalone 'a' or 'i' unless immediately preceded by binary operator.
    while R - 1 > L and tokens[R - 1][0] == 1 and tokens[R - 1][1] in ("a", "i"):
        prv = tokens[R - 2][1]
        if prv and prv[-1] in BIN_OPS:
            break
        R -= 1

    expr = "".join(tokens[k][1] for k in range(L, R))
    if not expr or len(expr) > 63:
        return None
    return expr


def parse_poly(p):
    """Parse a polynomial without parens, '/', or '='.
    Returns (nterms, max_deg, vars_list, coeffs[0..4]) or None.
    """
    if not p:
        return None
    for c in p:
        if c in "()/=":
            return None
    n = len(p)
    i = 0
    nterms = 0
    max_deg = 0
    vars_list = []
    coeffs = [0, 0, 0, 0, 0]

    while i < n:
        sign = 1
        if p[i] == "+":
            i += 1
        elif p[i] == "-":
            sign = -1
            i += 1
        elif nterms > 0:
            return None
        if i >= n:
            return None

        has_digits = False
        coeff = 0
        while i < n and "0" <= p[i] <= "9":
            has_digits = True
            coeff = coeff * 10 + (ord(p[i]) - 48)
            if coeff > MAX_COEFF:
                return None
            i += 1
        if not has_digits:
            coeff = 1

        if i < n and p[i] == "*":
            i += 1
            if i >= n:
                return None

        term_deg = 0
        has_var = False
        while i < n and "a" <= p[i] <= "z":
            has_var = True
            v = p[i]
            if v not in vars_list:
                vars_list.append(v)
            i += 1
            exp = 1
            if i < n and p[i] == "^":
                i += 1
                if i >= n or not ("0" <= p[i] <= "9"):
                    return None
                exp = ord(p[i]) - 48
                i += 1
                if i < n and "0" <= p[i] <= "9":
                    return None  # single-digit exponent only
            term_deg += exp
            if i < n and p[i] == "*":
                i += 1
                if i >= n or not ("a" <= p[i] <= "z"):
                    return None

        if not has_digits and not has_var:
            return None
        if i < n and p[i] not in "+-":
            return None

        nterms += 1
        if term_deg > max_deg:
            max_deg = term_deg
        if len(vars_list) <= 1 and term_deg <= 4:
            coeffs[term_deg] += sign * coeff
            if abs(coeffs[term_deg]) > MAX_COEFF:
                return None

    if nterms == 0:
        return None
    return nterms, max_deg, vars_list, coeffs


def do_vars(s, expr):
    vars_list = []
    for c in expr:
        if "a" <= c <= "z" and c not in vars_list:
            vars_list.append(c)
    nv = len(vars_list)
    if nv == 0:
        out = f"0 variables in {expr}. Not a single letter. Brilliant."
    elif nv == 1:
        out = f"1 variable ({vars_list[0]}) in {expr}."
    else:
        out = f"{nv} variables ({', '.join(vars_list)}) in {expr}."
    if "=" not in expr and "equation" in s:
        out += " Also that's an expression, not an equation. You're welcome."
    return out


def do_degree(expr):
    part = expr.split("=", 1)[0] if "=" in expr else expr
    res = parse_poly(part)
    if res is None:
        return None
    nterms, max_deg, vars_list, _ = res
    nv = len(vars_list)
    kind = {1: "monomial", 2: "binomial", 3: "trinomial"}.get(nterms, "polynomial")
    tword = "term" if nterms == 1 else "terms"
    vword = "variable" if nv == 1 else "variables"
    return f"{part} has degree {max_deg}, {nterms} {tword} ({kind}), {nv} {vword}. Fancy."


def fmt_poly_terms(terms, var):
    """Format list of (num, den, deg) from high deg to low deg."""
    out = []
    for num, den, deg in terms:
        if num == 0:
            continue
        g = gcd(num, den)
        num //= g
        den //= g
        neg = num < 0
        anum = -num if neg else num
        sign = "-" if neg else ("+" if out else "")
        if deg == 0:
            piece = f"{anum}" if den == 1 else f"{anum}/{den}"
        else:
            vpart = var if deg == 1 else f"{var}^{deg}"
            if den == 1:
                piece = vpart if anum == 1 else f"{anum}{vpart}"
            else:
                piece = f"({anum}/{den}){vpart}"
        out.append(sign + piece)
    return "".join(out) if out else "0"


def do_deriv(expr):
    if "=" in expr:
        return None
    res = parse_poly(expr)
    if res is None:
        return None
    _, max_deg, vars_list, c = res
    if len(vars_list) > 1 or max_deg > 4:
        return None
    v = vars_list[0] if vars_list else "x"
    terms = [(c[k] * k, 1, k - 1) for k in range(4, 0, -1)]
    return f"d/d{v}({expr}) = {fmt_poly_terms(terms, v)}. Calculus on 48 MHz. Geronimo."


def do_integ(expr):
    if "=" in expr:
        return None
    res = parse_poly(expr)
    if res is None:
        return None
    _, max_deg, vars_list, c = res
    if len(vars_list) > 1 or max_deg > 4:
        return None
    v = vars_list[0] if vars_list else "x"
    terms = [(c[k], k + 1, k + 1) for k in range(4, -1, -1)]
    body = fmt_poly_terms(terms, v)
    if body == "0":
        return f"Integral of {expr} d{v} = C. Riveting stuff."
    return f"Integral of {expr} d{v} = {body}+C. Don't forget the +C."


def fmt_lin_factor(v, root_num):
    if root_num == 0:
        return v
    if root_num > 0:
        return f"({v}-{root_num})"
    return f"({v}+{-root_num})"


def do_solve(expr, is_factor=False):
    eq_cnt = expr.count("=")
    if eq_cnt > 1:
        return None
    if eq_cnt == 1:
        lhs_s, rhs_s = expr.split("=", 1)
        L = parse_poly(lhs_s)
        R = parse_poly(rhs_s)
        if L is None or R is None:
            return None
        vars_list = list(L[2])
        for v in R[2]:
            if v not in vars_list:
                vars_list.append(v)
        if len(vars_list) != 1:
            return None
        max_deg = max(L[1], R[1])
        if max_deg > 2:
            return None
        v = vars_list[0]
        D = [L[3][k] - R[3][k] for k in range(3)]
    else:
        if not is_factor:
            return None
        L = parse_poly(expr)
        if L is None or len(L[2]) != 1 or L[1] != 2:
            return None
        v = L[2][0]
        D = [L[3][0], L[3][1], L[3][2]]

    if any(abs(x) > MAX_COEFF for x in D):
        return None

    # Linear: D[2] == 0
    if D[2] == 0:
        if eq_cnt != 1:
            return None
        A = D[1]
        B = -D[0]
        if A == 0:
            if B == 0:
                return f"{expr}: infinite solutions. Timey-wimey."
            return f"{expr}: no solution. Even I can't fix that."
        if A < 0:
            A, B = -A, -B
        ans = fmt_frac(B, A)
        if A == 1:
            return f"{expr} -> {v}={ans}. You're literally holding a graphing calculator."
        return f"{expr} -> {A}{v}={B} -> {v}={ans}. You're literally holding a graphing calculator."

    # Quadratic: a*v^2 + b*v + c = 0
    a, b, c = D[2], D[1], D[0]
    if a < 0:
        a, b, c = -a, -b, -c
    if abs(a) > 500 or abs(b) > 500 or abs(c) > 500:
        return None
    disc = b * b - 4 * a * c
    if disc < 0:
        return f"{expr}: D={disc} < 0, no real roots. Imaginary, like your study habits."
    s = isqrt(disc)
    if s * s == disc:
        den = 2 * a
        n1 = -b + s
        n2 = -b - s
        r1 = fmt_frac(n1, den)
        r2 = fmt_frac(n2, den)
        if disc == 0:
            return f"{expr}: D=0, double root {v}={r1}. Twice the fun."
        if is_factor and a == 1 and n1 % den == 0 and n2 % den == 0:
            f1 = fmt_lin_factor(v, n1 // den)
            f2 = fmt_lin_factor(v, n2 // den)
            return f"{expr} = {f1}{f2}, roots {v}={r1}, {r2}. Easy."
        return f"{expr}: D={disc}, roots {v}={r1} and {v}={r2}. Easy."
    return f"{expr}: D={disc}, {v}=({-b}+/-sqrt({disc}))/{2*a}. Not pretty, still right."


def _norm_rat(num, den):
    if den == 0:
        return None
    if den < 0:
        num, den = -num, -den
    g = gcd(num, den)
    num //= g
    den //= g
    if den == 1:
        if abs(num) > MAX_INT:
            return None
    else:
        if abs(num) > MAX_FRAC or den > MAX_FRAC:
            return None
    return (num, den)


def _rat_mul(a, b):
    n1, d1 = a
    n2, d2 = b
    if d1 == 1 and d2 == 1:
        res = n1 * n2
        if abs(res) > MAX_INT:
            return None
        return (res, 1)
    if abs(n1) > MAX_FRAC or abs(n2) > MAX_FRAC or d1 > MAX_FRAC or d2 > MAX_FRAC:
        return None
    return _norm_rat(n1 * n2, d1 * d2)


def _rat_add(a, b, sub=False):
    n1, d1 = a
    n2, d2 = b
    if sub:
        n2 = -n2
    if d1 == 1 and d2 == 1:
        res = n1 + n2
        if abs(res) > MAX_INT:
            return None
        return (res, 1)
    if abs(n1) > MAX_FRAC or abs(n2) > MAX_FRAC or d1 > MAX_FRAC or d2 > MAX_FRAC:
        return None
    return _norm_rat(n1 * d2 + n2 * d1, d1 * d2)


class _EvalParser:
    def __init__(self, s):
        self.s = s
        self.i = 0
        self.n = len(s)

    def parse_expr(self):
        v = self.parse_term()
        if v is None:
            return None
        while self.i < self.n and self.s[self.i] in "+-":
            op = self.s[self.i]
            self.i += 1
            r = self.parse_term()
            if r is None:
                return None
            v = _rat_add(v, r, sub=(op == "-"))
            if v is None:
                return None
        return v

    def parse_term(self):
        v = self.parse_unary()
        if v is None:
            return None
        while self.i < self.n and self.s[self.i] in "*/":
            op = self.s[self.i]
            self.i += 1
            r = self.parse_unary()
            if r is None:
                return None
            if op == "/":
                if r[0] == 0:
                    return None
                r = (r[1], r[0]) if r[0] > 0 else (-r[1], -r[0])
            v = _rat_mul(v, r)
            if v is None:
                return None
        return v

    def parse_unary(self):
        if self.i < self.n and self.s[self.i] == "-":
            self.i += 1
            v = self.parse_unary()
            return None if v is None else (-v[0], v[1])
        if self.i < self.n and self.s[self.i] == "+":
            self.i += 1
            return self.parse_unary()
        return self.parse_pow()

    def parse_pow(self):
        v = self.parse_atom()
        if v is None:
            return None
        if self.i < self.n and self.s[self.i] == "^":
            self.i += 1
            e = self.parse_unary()
            if e is None or e[1] != 1 or e[0] < 0 or e[0] > 16:
                return None
            acc = (1, 1)
            for _ in range(e[0]):
                acc = _rat_mul(acc, v)
                if acc is None:
                    return None
            return acc
        return v

    def parse_atom(self):
        if self.i >= self.n:
            return None
        if self.s[self.i] == "(":
            self.i += 1
            v = self.parse_expr()
            if v is None or self.i >= self.n or self.s[self.i] != ")":
                return None
            self.i += 1
            return v
        if not ("0" <= self.s[self.i] <= "9"):
            return None
        val = 0
        while self.i < self.n and "0" <= self.s[self.i] <= "9":
            val = val * 10 + (ord(self.s[self.i]) - 48)
            if val > MAX_INT:
                return None
            self.i += 1
        return (val, 1)


def do_eval(expr):
    has_op = False
    for c in expr:
        if "a" <= c <= "z" or c == "=":
            return None
        if c in ARITH_OPS:
            has_op = True
    if not has_op:
        return None
    p = _EvalParser(expr)
    v = p.parse_expr()
    if v is None or p.i != p.n:
        return None
    return f"{expr} = {fmt_frac(v[0], v[1])}. Glad we spun up a neural network for that."


def match_math(text):
    """Given raw or normalized prompt text, return exact deterministic math reply or None."""
    from tokenizer import normalize
    s = normalize(text, True)
    if not s:
        return None

    flags = 0
    if "variable" in s or "unknown" in s:
        flags |= F_VARS
    if "derivative" in s or "differentiate" in s or "d/dx" in s:
        flags |= F_DERIV
    if "integral" in s or "integrate" in s or "antiderivative" in s:
        flags |= F_INTEG
    if any(k in s for k in ("degree", "terms", "monomial", "binomial", "trinomial", "coefficient")):
        flags |= F_DEG
    if "factor" in s:
        flags |= F_FACTOR
    if any(k in s for k in ("solve", "roots", "zeros", "find ")):
        flags |= F_SOLVE
    if any(k in s for k in ("what is", "calculate", "compute", "evaluate", "simplify", "equals")):
        flags |= F_EVAL

    starts_math = ("0" <= s[0] <= "9") or s[0] == "(" or (len(s) >= 2 and s[0] == "-" and "0" <= s[1] <= "9")
    if flags == 0 and "=" not in s and not starts_math:
        return None

    expr = extract_expr(s)
    if expr is None:
        return None

    if flags & F_VARS:
        return do_vars(s, expr)
    if flags & F_DERIV:
        return do_deriv(expr)
    if flags & F_INTEG:
        return do_integ(expr)
    if flags & F_DEG:
        return do_degree(expr)
    if (flags & (F_SOLVE | F_FACTOR)) or ("=" in expr):
        return do_solve(expr, is_factor=bool(flags & F_FACTOR))
    if (flags & F_EVAL) or starts_math:
        return do_eval(expr)
    return None
