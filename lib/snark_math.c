/* Symbolic rational & linear equation math router for libaice (<5 ms, exact integer). */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "aice_pack.h"

typedef struct {
    char *buf;
    size_t cap;
    size_t len;
} sb_t;

static void sb_init(sb_t *s, char *buf, size_t cap) {
    s->buf = buf;
    s->cap = cap;
    s->len = 0;
    if (cap) buf[0] = '\0';
}

static void sb_ch(sb_t *s, char c) {
    if (s->len + 1 < s->cap) {
        s->buf[s->len++] = c;
        s->buf[s->len] = '\0';
    }
}

static void sb_str(sb_t *s, const char *p) {
    while (*p && s->len + 1 < s->cap) {
        s->buf[s->len++] = *p++;
    }
    if (s->cap) s->buf[s->len] = '\0';
}

static void sb_long(sb_t *s, long v) {
    char tmp[16];
    uint8_t n = 0;
    unsigned long uv;
    if (v < 0) {
        sb_ch(s, '-');
        uv = (unsigned long)(-v);
    } else {
        uv = (unsigned long)v;
    }
    if (uv == 0) {
        sb_ch(s, '0');
        return;
    }
    while (uv && n < sizeof tmp) {
        tmp[n++] = (char)('0' + (uv % 10));
        uv /= 10;
    }
    while (n) sb_ch(s, tmp[--n]);
}

static bool is_al(char c) { return c >= 'a' && c <= 'z'; }
static bool is_dg(char c) { return c >= '0' && c <= '9'; }
static bool is_op(char c) {
    return c == '+' || c == '-' || c == '*' || c == '/' ||
           c == '^' || c == '=' || c == '(' || c == ')';
}
static long labs2(long v) { return v < 0 ? -v : v; }
static long gcd2(long a, long b) {
    a = labs2(a); b = labs2(b);
    while (b) { long t = a % b; a = b; b = t; }
    return a ? a : 1;
}

static bool has_sub(const char *hay, const char *ndl) {
    size_t nl = strlen(ndl);
    for (const char *p = hay; *p; ++p) {
        if (*p == ndl[0] && memcmp(p, ndl, nl) == 0) return true;
    }
    return false;
}

typedef struct { const char *p; bool ok; } ep_t;
typedef struct { long n, d; } frac_t;

static frac_t fnorm(long n, long d) {
    if (d == 0) return (frac_t){0, 0};
    if (d < 0) { n = -n; d = -d; }
    long g = gcd2(n, d);
    return (frac_t){n / g, d / g};
}
static frac_t parse_add(ep_t *e);
static frac_t parse_atom(ep_t *e) {
    while (*e->p == ' ') ++e->p;
    if (*e->p == '(') {
        ++e->p;
        frac_t v = parse_add(e);
        while (*e->p == ' ') ++e->p;
        if (*e->p == ')') ++e->p; else e->ok = false;
        return v;
    }
    bool neg = false;
    if (*e->p == '-') { neg = true; ++e->p; }
    else if (*e->p == '+') { ++e->p; }
    if (!is_dg(*e->p)) { e->ok = false; return (frac_t){0, 1}; }
    long v = 0;
    while (is_dg(*e->p)) {
        v = v * 10 + (*e->p - '0');
        if (v > 1000000L) { e->ok = false; return (frac_t){0, 1}; }
        ++e->p;
    }
    return (frac_t){neg ? -v : v, 1};
}
static frac_t parse_pow(ep_t *e) {
    frac_t a = parse_atom(e);
    while (*e->p == ' ') ++e->p;
    if (*e->p == '^') {
        ++e->p;
        frac_t b = parse_atom(e);
        if (!e->ok || b.d != 1 || b.n < 0 || b.n > 10) { e->ok = false; return (frac_t){0, 1}; }
        long rn = 1, rd = 1;
        for (int8_t i = 0; i < (int8_t)b.n; ++i) {
            rn *= a.n; rd *= a.d;
            if (labs2(rn) > 2000000L || labs2(rd) > 2000000L) { e->ok = false; return (frac_t){0, 1}; }
        }
        return fnorm(rn, rd);
    }
    return a;
}
static frac_t parse_mul(ep_t *e) {
    frac_t a = parse_pow(e);
    for (;;) {
        while (*e->p == ' ') ++e->p;
        char op = *e->p;
        if (op != '*' && op != '/') break;
        ++e->p;
        frac_t b = parse_pow(e);
        if (!e->ok) return a;
        if (op == '*') a = fnorm(a.n * b.n, a.d * b.d);
        else {
            if (b.n == 0) { e->ok = false; return (frac_t){0, 1}; }
            a = fnorm(a.n * b.d, a.d * b.n);
        }
    }
    return a;
}
static frac_t parse_add(ep_t *e) {
    frac_t a = parse_mul(e);
    for (;;) {
        while (*e->p == ' ') ++e->p;
        char op = *e->p;
        if (op != '+' && op != '-') break;
        ++e->p;
        frac_t b = parse_mul(e);
        if (!e->ok) return a;
        long n = (op == '+') ? (a.n * b.d + b.n * a.d) : (a.n * b.d - b.n * a.d);
        a = fnorm(n, a.d * b.d);
    }
    return a;
}

static bool parse_lin(const char *s, char *var_out, long *a_out, long *b_out) {
    long a = 0, b = 0;
    char var = 0;
    const char *p = s;
    while (*p) {
        while (*p == ' ') ++p;
        if (!*p) break;
        long sgn = 1;
        if (*p == '+') { ++p; }
        else if (*p == '-') { sgn = -1; ++p; }
        while (*p == ' ') ++p;
        bool has_num = false;
        long num = 0;
        while (is_dg(*p)) { has_num = true; num = num * 10 + (*p - '0'); ++p; }
        if (*p == '*') { ++p; while (*p == ' ') ++p; }
        if (is_al(*p)) {
            if (var && var != *p) return false;
            var = *p++;
            if (*p == '^') return false;
            a += sgn * (has_num ? num : 1);
        } else if (has_num) {
            b += sgn * num;
        } else {
            return false;
        }
    }
    *var_out = var;
    *a_out = a;
    *b_out = b;
    return true;
}

static bool grab_expr(const char *s, char *out, size_t cap) {
    const char *best_s = NULL, *best_e = NULL;
    const char *p = s;
    while (*p) {
        while (*p && !(is_dg(*p) || is_op(*p) || (is_al(*p) && !is_al(p[1]) && (p == s || p[-1] == ' ')))) ++p;
        if (!*p) break;
        const char *st = p;
        bool has_op_or_dg = false;
        while (*p) {
            if (is_dg(*p) || is_op(*p)) { has_op_or_dg = true; ++p; }
            else if (*p == ' ') {
                const char *q = p;
                while (*q == ' ') ++q;
                if (is_dg(*q) || is_op(*q)) p = q;
                else break;
            } else if (is_al(*p) && !is_al(p[1])) {
                ++p;
            } else break;
        }
        while (p > st && (p[-1] == ' ' || p[-1] == '?' || p[-1] == '.' || p[-1] == '!')) --p;
        if (has_op_or_dg && p > st) {
            bool has_math = false;
            for (const char *t = st; t < p; ++t) {
                if (is_op(*t) || is_al(*t)) has_math = true;
            }
            if (has_math) { best_s = st; best_e = p; }
        }
        if (*p) ++p;
    }
    if (!best_s) return false;
    size_t len = (size_t)(best_e - best_s);
    if (len == 0 || len >= cap) return false;
    memcpy(out, best_s, len);
    out[len] = '\0';
    return true;
}

static const char *const ARITH_QUIPS[4] = {
    "Glad we fired up a neural network for that.",
    "You're literally holding a graphing calculator, mate.",
    "Brilliant. Truly pushing this 48 MHz silicon to its limit.",
    "Next time just use the home screen. Honestly, humans.",
};

static const char *const SOLVE_QUIPS[4] = {
    "Basic algebra. My sonic screwdriver didn't even break a sweat.",
    "You're holding a TI-84 and still asked me. Bold.",
    "Solved in 4 milliseconds. Try something with four dimensions next time.",
    "Easy! Now stop procrastinating and write it down.",
};

size_t aice_match_math(const char *prompt, char *out, size_t cap, uint8_t turn) {
    char low[180];
    size_t j = 0;
    for (size_t i = 0; prompt[i] && j + 1 < sizeof low; ++i) {
        char c = prompt[i];
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        low[j++] = c;
    }
    low[j] = '\0';

    char expr[96];
    if (!grab_expr(low, expr, sizeof expr)) return 0;

    sb_t sb;
    sb_init(&sb, out, cap);

    if (has_sub(low, "variable")) {
        char vars[26];
        uint8_t nv = 0;
        bool has_eq = false;
        for (const char *p = expr; *p; ++p) {
            if (*p == '=') has_eq = true;
            if (is_al(*p)) {
                bool seen = false;
                for (uint8_t k = 0; k < nv; ++k) if (vars[k] == *p) seen = true;
                if (!seen && nv < 26) vars[nv++] = *p;
            }
        }
        if (nv > 0) {
            sb_long(&sb, (long)nv);
            sb_str(&sb, nv == 1 ? " variable (" : " variables (");
            for (uint8_t k = 0; k < nv; ++k) {
                if (k) sb_str(&sb, ", ");
                sb_ch(&sb, vars[k]);
            }
            sb_str(&sb, has_eq ? "). Counting letters on a 48 MHz CPU. Living the dream."
                               : "). Also, no '=' means it's an expression, not an equation. You're welcome.");
            return sb.len;
        }
    }

    const char *eq = strchr(expr, '=');
    if (eq) {
        char lhs[64], rhs[64];
        size_t ll = (size_t)(eq - expr);
        size_t rl = strlen(eq + 1);
        if (ll > 0 && ll < sizeof lhs && rl > 0 && rl < sizeof rhs) {
            memcpy(lhs, expr, ll); lhs[ll] = '\0';
            memcpy(rhs, eq + 1, rl + 1);
            char v1 = 0, v2 = 0;
            long a1 = 0, b1 = 0, a2 = 0, b2 = 0;
            if (parse_lin(lhs, &v1, &a1, &b1) && parse_lin(rhs, &v2, &a2, &b2)) {
                char v = v1 ? v1 : v2;
                if (v && (!v1 || !v2 || v1 == v2)) {
                    long A = a1 - a2;
                    long C = b2 - b1;
                    if (A == 0) {
                        sb_str(&sb, C == 0
                            ? "Infinite solutions! Every number works. Very generous equation."
                            : "No solution! That equation contradicts itself, like most politicians.");
                        return sb.len;
                    }
                    frac_t ans = fnorm(C, A);
                    sb_ch(&sb, v);
                    sb_str(&sb, " = ");
                    sb_long(&sb, ans.n);
                    if (ans.d != 1) { sb_ch(&sb, '/'); sb_long(&sb, ans.d); }
                    sb_str(&sb, ". ");
                    sb_str(&sb, SOLVE_QUIPS[turn & 3u]);
                    return sb.len;
                }
            }
        }
    }

    bool has_alpha = false, has_arith = false;
    for (const char *p = expr; *p; ++p) {
        if (is_al(*p)) has_alpha = true;
        if (*p == '+' || *p == '-' || *p == '*' || *p == '/' || *p == '^') has_arith = true;
    }
    if (!has_alpha && has_arith) {
        ep_t ep = { expr, true };
        frac_t r = parse_add(&ep);
        while (*ep.p == ' ') ++ep.p;
        if (ep.ok && *ep.p == '\0' && r.d != 0) {
            sb_long(&sb, r.n);
            if (r.d != 1) { sb_ch(&sb, '/'); sb_long(&sb, r.d); }
            sb_str(&sb, ". ");
            sb_str(&sb, ARITH_QUIPS[turn & 3u]);
            return sb.len;
        }
    }

    return 0;
}
