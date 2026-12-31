/* Deterministic symbolic math & expression router for libAICE (<2 ms).
 * Exact 100% integer/rational arithmetic matching host/lm/math_tool.py.
 * Zero refusals. Uses ZERO .bss/.data and ZERO snprintf! */
#include "aice_internal.h"
#include "fmt_tiny.h"
#include <string.h>

#define F_VARS   (1u << 0)
#define F_DERIV  (1u << 1)
#define F_INTEG  (1u << 2)
#define F_DEG    (1u << 3)
#define F_FACTOR (1u << 4)
#define F_SOLVE  (1u << 5)
#define F_EVAL   (1u << 6)

#define MAX_INT   2000000L
#define MAX_FRAC  2000L
#define MAX_COEFF 32767L

static bool has_substr(const char *hay, const char *ndl) {
    size_t nl = strlen(ndl);
    if (nl == 0) return true;
    for (const char *p = hay; *p; ++p) {
        if (*p == ndl[0] && memcmp(p, ndl, nl) == 0) return true;
    }
    return false;
}

static bool has_chr(const char *s, char c) {
    for (; *s; ++s) if (*s == c) return true;
    return false;
}

static bool is_alpha(char c) { return c >= 'a' && c <= 'z'; }
static bool is_digit(char c) { return c >= '0' && c <= '9'; }
static bool is_math_op(char c) {
    return c == '+' || c == '-' || c == '*' || c == '/' ||
           c == '^' || c == '=' || c == '(' || c == ')';
}
static bool is_arith_op(char c) {
    return c == '+' || c == '-' || c == '*' || c == '/' || c == '^';
}
static bool is_bin_op(char c) {
    return is_arith_op(c) || c == '=';
}

static long iabs_l(long v) { return v < 0 ? -v : v; }

static long gcd_l(long a, long b) {
    a = iabs_l(a);
    b = iabs_l(b);
    while (b) {
        long t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}

static long isqrt_l(long n) {
    if (n < 0) return -1;
    long r = 0;
    long bit = 1L << 22;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= r + bit) {
            n -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

static void sb_frac(sbuf_t *sb, long num, long den) {
    if (den < 0) { num = -num; den = -den; }
    long g = gcd_l(num, den);
    num /= g;
    den /= g;
    sb_long(sb, num);
    if (den != 1) { sb_chr(sb, '/'); sb_long(sb, den); }
}

static void normalize_lower(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    bool prev_sp = true;
    for (size_t i = 0; src[i] && j + 1 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        if (c <= ' ') {
            if (!prev_sp) { dst[j++] = ' '; prev_sp = true; }
        } else if (c < 127) {
            dst[j++] = (char)c;
            prev_sp = false;
        }
    }
    if (j > 0 && dst[j - 1] == ' ') --j;
    dst[j] = '\0';
}

typedef struct {
    uint8_t kind;
    const char *ptr;
    uint8_t len;
} tok_t;

static bool extract_expr(const char *s, char *expr, size_t cap) {
    tok_t toks[48];
    uint8_t n = 0;
    const char *p = s;
    while (*p && n < 48) {
        while (*p == ' ') ++p;
        if (!*p) break;
        const char *w = p;
        while (*p && *p != ' ') ++p;
        uint8_t wl = (uint8_t)(p - w);
        while (wl > 0 && (w[wl - 1] == '.' || w[wl - 1] == '?' ||
                          w[wl - 1] == '!' || w[wl - 1] == ',')) {
            --wl;
        }
        if (wl == 0) {
            toks[n++] = (tok_t){0, w, 0};
            continue;
        }
        bool ok = true, prev_a = false, has_strong = false;
        for (uint8_t k = 0; k < wl; ++k) {
            char c = w[k];
            bool ia = is_alpha(c), id = is_digit(c), io = is_math_op(c);
            if (!(ia || id || io)) { ok = false; break; }
            if (ia && prev_a) { ok = false; break; }
            prev_a = ia;
            if (id || io) has_strong = true;
        }
        if (!ok) toks[n++] = (tok_t){0, w, 0};
        else if (has_strong) toks[n++] = (tok_t){2, w, wl};
        else toks[n++] = (tok_t){1, w, wl};
    }

    int best_l = -1, best_r = -1;
    uint8_t i = 0;
    while (i < n) {
        if (toks[i].kind == 0) { ++i; continue; }
        uint8_t j = i;
        bool hs = false;
        while (j < n && toks[j].kind != 0) {
            if (toks[j].kind == 2) hs = true;
            ++j;
        }
        if (hs) { best_l = i; best_r = j; }
        i = j;
    }
    if (best_l < 0) return false;

    while (best_l < best_r - 1 && toks[best_l].kind == 1 &&
           toks[best_l].len == 1 && (toks[best_l].ptr[0] == 'a' || toks[best_l].ptr[0] == 'i')) {
        if (toks[best_l + 1].len > 0 && is_bin_op(toks[best_l + 1].ptr[0])) break;
        ++best_l;
    }
    while (best_r - 1 > best_l && toks[best_r - 1].kind == 1 &&
           toks[best_r - 1].len == 1 && (toks[best_r - 1].ptr[0] == 'a' || toks[best_r - 1].ptr[0] == 'i')) {
        uint8_t pl = toks[best_r - 2].len;
        if (pl > 0 && is_bin_op(toks[best_r - 2].ptr[pl - 1])) break;
        --best_r;
    }

    size_t pos = 0;
    for (int k = best_l; k < best_r; ++k) {
        if (pos + toks[k].len >= cap || pos + toks[k].len > 63) return false;
        memcpy(expr + pos, toks[k].ptr, toks[k].len);
        pos += toks[k].len;
    }
    expr[pos] = '\0';
    return pos > 0;
}

typedef struct {
    uint8_t nterms;
    uint8_t max_deg;
    uint8_t nvars;
    char vars[8];
    long coeffs[5];
} poly_t;

static bool parse_poly(const char *p, size_t n, poly_t *res) {
    if (n == 0) return false;
    for (size_t i = 0; i < n; ++i) {
        if (p[i] == '(' || p[i] == ')' || p[i] == '/' || p[i] == '=') return false;
    }
    memset(res, 0, sizeof(*res));
    size_t i = 0;
    while (i < n) {
        long sign = 1;
        if (p[i] == '+') { ++i; }
        else if (p[i] == '-') { sign = -1; ++i; }
        else if (res->nterms > 0) return false;
        if (i >= n) return false;

        bool has_digits = false;
        long coeff = 0;
        while (i < n && is_digit(p[i])) {
            has_digits = true;
            coeff = coeff * 10 + (p[i] - '0');
            if (coeff > MAX_COEFF) return false;
            ++i;
        }
        if (!has_digits) coeff = 1;
        if (i < n && p[i] == '*') {
            ++i;
            if (i >= n) return false;
        }

        uint8_t term_deg = 0;
        bool has_var = false;
        while (i < n && is_alpha(p[i])) {
            has_var = true;
            char v = p[i++];
            bool found = false;
            for (uint8_t k = 0; k < res->nvars; ++k) {
                if (res->vars[k] == v) { found = true; break; }
            }
            if (!found) {
                if (res->nvars >= 8) return false;
                res->vars[res->nvars++] = v;
            }
            uint8_t exp = 1;
            if (i < n && p[i] == '^') {
                ++i;
                if (i >= n || !is_digit(p[i])) return false;
                exp = (uint8_t)(p[i++] - '0');
                if (i < n && is_digit(p[i])) return false;
            }
            term_deg = (uint8_t)(term_deg + exp);
            if (i < n && p[i] == '*') {
                ++i;
                if (i >= n || !is_alpha(p[i])) return false;
            }
        }
        if (!has_digits && !has_var) return false;
        if (i < n && p[i] != '+' && p[i] != '-') return false;

        ++res->nterms;
        if (term_deg > res->max_deg) res->max_deg = term_deg;
        if (res->nvars <= 1 && term_deg <= 4) {
            res->coeffs[term_deg] += sign * coeff;
            if (iabs_l(res->coeffs[term_deg]) > MAX_COEFF) return false;
        }
    }
    return res->nterms > 0;
}

static size_t do_vars(const char *s, const char *expr, char *out, size_t sz) {
    char vars[16];
    uint8_t nv = 0;
    for (size_t i = 0; expr[i]; ++i) {
        if (is_alpha(expr[i])) {
            bool f = false;
            for (uint8_t k = 0; k < nv; ++k) if (vars[k] == expr[i]) { f = true; break; }
            if (!f && nv < 16) vars[nv++] = expr[i];
        }
    }
    sbuf_t sb;
    sb_init(&sb, out, sz);
    if (nv == 0) {
        sb_str(&sb, "0 variables in "); sb_str(&sb, expr); sb_str(&sb, " (constants only).");
    } else if (nv == 1) {
        sb_str(&sb, "1 variable ("); sb_chr(&sb, vars[0]); sb_str(&sb, ") in ");
        sb_str(&sb, expr); sb_chr(&sb, '.');
    } else {
        sb_long(&sb, nv); sb_str(&sb, " variables (");
        for (uint8_t k = 0; k < nv; ++k) {
            if (k > 0) sb_str(&sb, ", ");
            sb_chr(&sb, vars[k]);
        }
        sb_str(&sb, ") in "); sb_str(&sb, expr); sb_chr(&sb, '.');
    }
    if (!has_chr(expr, '=') && has_substr(s, "equation")) {
        sb_str(&sb, " Note: without '=', it is an expression.");
    }
    return sb.len;
}

static size_t do_degree(const char *expr, char *out, size_t sz) {
    const char *eq = strchr(expr, '=');
    size_t plen = eq ? (size_t)(eq - expr) : strlen(expr);
    poly_t p;
    if (!parse_poly(expr, plen, &p)) return 0;
    const char *kind = p.nterms == 1 ? "monomial" :
                       p.nterms == 2 ? "binomial" :
                       p.nterms == 3 ? "trinomial" : "polynomial";
    sbuf_t sb;
    sb_init(&sb, out, sz);
    sb_mem(&sb, expr, plen);
    sb_str(&sb, " has degree "); sb_long(&sb, p.max_deg);
    sb_str(&sb, ", "); sb_long(&sb, p.nterms);
    sb_str(&sb, p.nterms == 1 ? " term (" : " terms (");
    sb_str(&sb, kind); sb_str(&sb, "), ");
    sb_long(&sb, p.nvars);
    sb_str(&sb, p.nvars == 1 ? " variable." : " variables.");
    return sb.len;
}

static void sb_poly_terms(sbuf_t *sb, const long *nums, const long *dens,
                          const uint8_t *degs, uint8_t cnt, char var) {
    size_t start_len = sb->len;
    for (uint8_t i = 0; i < cnt; ++i) {
        long num = nums[i], den = dens[i];
        uint8_t deg = degs[i];
        if (num == 0) continue;
        long g = gcd_l(num, den);
        num /= g; den /= g;
        bool neg = num < 0;
        long anum = neg ? -num : num;
        if (neg) sb_chr(sb, '-');
        else if (sb->len > start_len) sb_chr(sb, '+');

        if (deg == 0) {
            sb_long(sb, anum);
            if (den != 1) { sb_chr(sb, '/'); sb_long(sb, den); }
        } else {
            if (den == 1) {
                if (anum != 1) sb_long(sb, anum);
            } else {
                sb_chr(sb, '('); sb_long(sb, anum); sb_chr(sb, '/'); sb_long(sb, den); sb_chr(sb, ')');
            }
            sb_chr(sb, var);
            if (deg > 1) { sb_chr(sb, '^'); sb_long(sb, deg); }
        }
    }
    if (sb->len == start_len) sb_chr(sb, '0');
}

static size_t do_deriv(const char *expr, char *out, size_t sz) {
    if (strchr(expr, '=')) return 0;
    poly_t p;
    if (!parse_poly(expr, strlen(expr), &p) || p.nvars > 1 || p.max_deg > 4) return 0;
    char v = p.nvars ? p.vars[0] : 'x';
    long nums[4], dens[4];
    uint8_t degs[4];
    for (uint8_t i = 0; i < 4; ++i) {
        uint8_t k = (uint8_t)(4 - i);
        nums[i] = p.coeffs[k] * (long)k;
        dens[i] = 1;
        degs[i] = (uint8_t)(k - 1);
    }
    sbuf_t sb;
    sb_init(&sb, out, sz);
    sb_str(&sb, "d/d"); sb_chr(&sb, v); sb_chr(&sb, '(');
    sb_str(&sb, expr); sb_str(&sb, ") = ");
    sb_poly_terms(&sb, nums, dens, degs, 4, v);
    sb_chr(&sb, '.');
    return sb.len;
}

static size_t do_integ(const char *expr, char *out, size_t sz) {
    if (strchr(expr, '=')) return 0;
    poly_t p;
    if (!parse_poly(expr, strlen(expr), &p) || p.nvars > 1 || p.max_deg > 4) return 0;
    char v = p.nvars ? p.vars[0] : 'x';
    long nums[5], dens[5];
    uint8_t degs[5];
    for (uint8_t i = 0; i < 5; ++i) {
        uint8_t k = (uint8_t)(4 - i);
        nums[i] = p.coeffs[k];
        dens[i] = (long)(k + 1);
        degs[i] = (uint8_t)(k + 1);
    }
    char body[96];
    sbuf_t bsb;
    sb_init(&bsb, body, sizeof(body));
    sb_poly_terms(&bsb, nums, dens, degs, 5, v);

    sbuf_t sb;
    sb_init(&sb, out, sz);
    sb_str(&sb, "Integral of "); sb_str(&sb, expr);
    sb_str(&sb, " d"); sb_chr(&sb, v); sb_str(&sb, " = ");
    if (strcmp(body, "0") == 0) sb_str(&sb, "C.");
    else { sb_str(&sb, body); sb_str(&sb, "+C."); }
    return sb.len;
}

static void sb_lin_factor(sbuf_t *sb, char v, long root_num) {
    if (root_num == 0) { sb_chr(sb, v); return; }
    sb_chr(sb, '('); sb_chr(sb, v);
    if (root_num > 0) { sb_chr(sb, '-'); sb_long(sb, root_num); }
    else { sb_chr(sb, '+'); sb_long(sb, -root_num); }
    sb_chr(sb, ')');
}

static size_t do_solve(const char *expr, bool is_factor, char *out, size_t sz) {
    const char *eq = strchr(expr, '=');
    if (eq && strchr(eq + 1, '=')) return 0;
    char v = 'x';
    long D[3] = {0, 0, 0};
    if (eq) {
        poly_t L, R;
        if (!parse_poly(expr, (size_t)(eq - expr), &L)) return 0;
        if (!parse_poly(eq + 1, strlen(eq + 1), &R)) return 0;
        char vars[8];
        uint8_t nv = 0;
        for (uint8_t k = 0; k < L.nvars; ++k) vars[nv++] = L.vars[k];
        for (uint8_t k = 0; k < R.nvars; ++k) {
            bool f = false;
            for (uint8_t j = 0; j < nv; ++j) if (vars[j] == R.vars[k]) { f = true; break; }
            if (!f && nv < 8) vars[nv++] = R.vars[k];
        }
        if (nv != 1 || L.max_deg > 2 || R.max_deg > 2) return 0;
        v = vars[0];
        for (uint8_t k = 0; k < 3; ++k) D[k] = L.coeffs[k] - R.coeffs[k];
    } else {
        if (!is_factor) return 0;
        poly_t L;
        if (!parse_poly(expr, strlen(expr), &L) || L.nvars != 1 || L.max_deg != 2) return 0;
        v = L.vars[0];
        for (uint8_t k = 0; k < 3; ++k) D[k] = L.coeffs[k];
    }
    for (uint8_t k = 0; k < 3; ++k) if (iabs_l(D[k]) > MAX_COEFF) return 0;

    sbuf_t sb;
    sb_init(&sb, out, sz);
    if (D[2] == 0) {
        if (!eq) return 0;
        long A = D[1], B = -D[0];
        if (A == 0) {
            sb_str(&sb, expr);
            sb_str(&sb, B == 0 ? ": infinite solutions (identity)." : ": no solution.");
            return sb.len;
        }
        if (A < 0) { A = -A; B = -B; }
        sb_str(&sb, expr);
        if (A == 1) {
            sb_str(&sb, " -> "); sb_chr(&sb, v); sb_chr(&sb, '=');
            sb_frac(&sb, B, A); sb_chr(&sb, '.');
        } else {
            sb_str(&sb, " -> "); sb_long(&sb, A); sb_chr(&sb, v); sb_chr(&sb, '=');
            sb_long(&sb, B); sb_str(&sb, " -> "); sb_chr(&sb, v); sb_chr(&sb, '=');
            sb_frac(&sb, B, A); sb_chr(&sb, '.');
        }
        return sb.len;
    }

    long a = D[2], b = D[1], c = D[0];
    if (a < 0) { a = -a; b = -b; c = -c; }
    if (iabs_l(a) > 500 || iabs_l(b) > 500 || iabs_l(c) > 500) return 0;
    long disc = b * b - 4L * a * c;
    if (disc < 0) {
        sb_str(&sb, expr); sb_str(&sb, ": D="); sb_long(&sb, disc);
        sb_str(&sb, " < 0, no real roots.");
        return sb.len;
    }
    long s = isqrt_l(disc);
    if (s * s == disc) {
        long den = 2L * a, n1 = -b + s, n2 = -b - s;
        if (disc == 0) {
            sb_str(&sb, expr); sb_str(&sb, ": D=0, double root ");
            sb_chr(&sb, v); sb_chr(&sb, '='); sb_frac(&sb, n1, den); sb_chr(&sb, '.');
        } else if (is_factor && a == 1 && (n1 % den) == 0 && (n2 % den) == 0) {
            sb_str(&sb, expr); sb_str(&sb, " = ");
            sb_lin_factor(&sb, v, n1 / den); sb_lin_factor(&sb, v, n2 / den);
            sb_str(&sb, ", roots "); sb_chr(&sb, v); sb_chr(&sb, '=');
            sb_frac(&sb, n1, den); sb_str(&sb, ", "); sb_frac(&sb, n2, den); sb_chr(&sb, '.');
        } else {
            sb_str(&sb, expr); sb_str(&sb, ": D="); sb_long(&sb, disc);
            sb_str(&sb, ", roots "); sb_chr(&sb, v); sb_chr(&sb, '=');
            sb_frac(&sb, n1, den); sb_str(&sb, " and "); sb_chr(&sb, v); sb_chr(&sb, '=');
            sb_frac(&sb, n2, den); sb_chr(&sb, '.');
        }
    } else {
        sb_str(&sb, expr); sb_str(&sb, ": D="); sb_long(&sb, disc);
        sb_str(&sb, ", "); sb_chr(&sb, v); sb_str(&sb, "=(");
        sb_long(&sb, -b); sb_str(&sb, "+/-sqrt("); sb_long(&sb, disc);
        sb_str(&sb, "))/"); sb_long(&sb, 2L * a); sb_chr(&sb, '.');
    }
    return sb.len;
}

typedef struct { long n, d; bool ok; } rat_t;

static rat_t norm_rat(long num, long den) {
    if (den == 0) return (rat_t){0, 1, false};
    if (den < 0) { num = -num; den = -den; }
    long g = gcd_l(num, den);
    num /= g; den /= g;
    if (den == 1) { if (iabs_l(num) > MAX_INT) return (rat_t){0, 1, false}; }
    else { if (iabs_l(num) > MAX_FRAC || den > MAX_FRAC) return (rat_t){0, 1, false}; }
    return (rat_t){num, den, true};
}

static rat_t rat_mul(rat_t a, rat_t b) {
    if (a.d == 1 && b.d == 1) {
        if (iabs_l(a.n) > 1414 && iabs_l(b.n) > 1414) return (rat_t){0, 1, false};
        long r = a.n * b.n;
        if (iabs_l(r) > MAX_INT) return (rat_t){0, 1, false};
        return (rat_t){r, 1, true};
    }
    if (iabs_l(a.n) > MAX_FRAC || iabs_l(b.n) > MAX_FRAC || a.d > MAX_FRAC || b.d > MAX_FRAC)
        return (rat_t){0, 1, false};
    return norm_rat(a.n * b.n, a.d * b.d);
}

static rat_t rat_add(rat_t a, rat_t b, bool sub) {
    if (sub) b.n = -b.n;
    if (a.d == 1 && b.d == 1) {
        long r = a.n + b.n;
        if (iabs_l(r) > MAX_INT) return (rat_t){0, 1, false};
        return (rat_t){r, 1, true};
    }
    if (iabs_l(a.n) > MAX_FRAC || iabs_l(b.n) > MAX_FRAC || a.d > MAX_FRAC || b.d > MAX_FRAC)
        return (rat_t){0, 1, false};
    return norm_rat(a.n * b.d + b.n * a.d, a.d * b.d);
}

typedef struct { const char *s; size_t i, n; } eval_p_t;
static rat_t ev_expr(eval_p_t *p);
static rat_t ev_unary(eval_p_t *p);

static rat_t ev_atom(eval_p_t *p) {
    if (p->i >= p->n) return (rat_t){0, 1, false};
    if (p->s[p->i] == '(') {
        ++p->i;
        rat_t v = ev_expr(p);
        if (!v.ok || p->i >= p->n || p->s[p->i] != ')') return (rat_t){0, 1, false};
        ++p->i;
        return v;
    }
    if (!is_digit(p->s[p->i])) return (rat_t){0, 1, false};
    long val = 0;
    while (p->i < p->n && is_digit(p->s[p->i])) {
        val = val * 10 + (p->s[p->i++] - '0');
        if (val > MAX_INT) return (rat_t){0, 1, false};
    }
    return (rat_t){val, 1, true};
}

static rat_t ev_pow(eval_p_t *p) {
    rat_t v = ev_atom(p);
    if (!v.ok) return v;
    if (p->i < p->n && p->s[p->i] == '^') {
        ++p->i;
        rat_t e = ev_unary(p);
        if (!e.ok || e.d != 1 || e.n < 0 || e.n > 16) return (rat_t){0, 1, false};
        rat_t acc = {1, 1, true};
        for (long k = 0; k < e.n; ++k) {
            acc = rat_mul(acc, v);
            if (!acc.ok) return acc;
        }
        return acc;
    }
    return v;
}

static rat_t ev_unary(eval_p_t *p) {
    if (p->i < p->n && p->s[p->i] == '-') {
        ++p->i;
        rat_t v = ev_unary(p);
        if (v.ok) v.n = -v.n;
        return v;
    }
    if (p->i < p->n && p->s[p->i] == '+') { ++p->i; return ev_unary(p); }
    return ev_pow(p);
}

static rat_t ev_term(eval_p_t *p) {
    rat_t v = ev_unary(p);
    if (!v.ok) return v;
    while (p->i < p->n && (p->s[p->i] == '*' || p->s[p->i] == '/')) {
        char op = p->s[p->i++];
        rat_t r = ev_unary(p);
        if (!r.ok) return r;
        if (op == '/') {
            if (r.n == 0) return (rat_t){0, 1, false};
            long tn = r.n > 0 ? r.d : -r.d;
            long td = r.n > 0 ? r.n : -r.n;
            r.n = tn; r.d = td;
        }
        v = rat_mul(v, r);
        if (!v.ok) return v;
    }
    return v;
}

static rat_t ev_expr(eval_p_t *p) {
    rat_t v = ev_term(p);
    if (!v.ok) return v;
    while (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) {
        char op = p->s[p->i++];
        rat_t r = ev_term(p);
        if (!r.ok) return r;
        v = rat_add(v, r, op == '-');
        if (!v.ok) return v;
    }
    return v;
}

static size_t do_eval(const char *expr, char *out, size_t sz) {
    bool has_op = false;
    for (size_t i = 0; expr[i]; ++i) {
        if (is_alpha(expr[i]) || expr[i] == '=') return 0;
        if (is_arith_op(expr[i])) has_op = true;
    }
    if (!has_op) return 0;
    eval_p_t p = {expr, 0, strlen(expr)};
    rat_t v = ev_expr(&p);
    if (!v.ok || p.i != p.n) return 0;
    sbuf_t sb;
    sb_init(&sb, out, sz);
    sb_str(&sb, expr); sb_str(&sb, " = "); sb_frac(&sb, v.n, v.d); sb_chr(&sb, '.');
    return sb.len;
}

size_t aice_match_math(const char *prompt, char *out, size_t out_size) {
    char s[168];
    normalize_lower(prompt, s, sizeof(s));
    if (!s[0]) return 0;

    uint8_t flags = 0;
    if (has_substr(s, "variable") || has_substr(s, "unknown")) flags |= F_VARS;
    if (has_substr(s, "derivative") || has_substr(s, "differentiate") || has_substr(s, "d/dx")) flags |= F_DERIV;
    if (has_substr(s, "integral") || has_substr(s, "integrate") || has_substr(s, "antiderivative")) flags |= F_INTEG;
    if (has_substr(s, "degree") || has_substr(s, "terms") || has_substr(s, "monomial") ||
        has_substr(s, "binomial") || has_substr(s, "trinomial") || has_substr(s, "coefficient")) flags |= F_DEG;
    if (has_substr(s, "factor")) flags |= F_FACTOR;
    if (has_substr(s, "solve") || has_substr(s, "roots") || has_substr(s, "zeros") || has_substr(s, "find ")) flags |= F_SOLVE;
    if (has_substr(s, "what is") || has_substr(s, "calculate") || has_substr(s, "compute") ||
        has_substr(s, "evaluate") || has_substr(s, "simplify") || has_substr(s, "equals")) flags |= F_EVAL;

    bool starts_math = is_digit(s[0]) || s[0] == '(' || (s[0] == '-' && is_digit(s[1]));
    if (flags == 0 && !has_chr(s, '=') && !starts_math) return 0;

    char expr[68];
    if (!extract_expr(s, expr, sizeof(expr))) return 0;

    if (flags & F_VARS) return do_vars(s, expr, out, out_size);
    if (flags & F_DERIV) return do_deriv(expr, out, out_size);
    if (flags & F_INTEG) return do_integ(expr, out, out_size);
    if (flags & F_DEG) return do_degree(expr, out, out_size);
    if ((flags & (F_SOLVE | F_FACTOR)) || has_chr(expr, '='))
        return do_solve(expr, (flags & F_FACTOR) != 0, out, out_size);
    if ((flags & F_EVAL) || starts_math)
        return do_eval(expr, out, out_size);
    return 0;
}
