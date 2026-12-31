"""Deterministic offline evaluation suite through host/lm/intref.py.

Evaluates any checkpoint under exact calculator integer arithmetic:
  1. Exact-int8 reply cross-entropy loss & token PPL on a deterministic held-out set
  2. Prompt swap-gap (reply loss with swapped turn-1 prompt minus true-prompt loss)
  3. Calculator sampling metrics (Distinct-1/2/3, 3-gram loop rate, EOS rate, lengths)
     across a fixed 16-prompt probe suite (chat, math, science, eZ80, blue, red)
  4. Optional float (model.py fast=False) vs intref.py parity check

Usage:
  .venv/bin/python -I host/lm/eval_suite.py CHECKPOINT [--corpus DIR ...]
      [--max-dialogues 64] [--seed 0x5EED84] [--compare-float] [--json OUT.json]
"""
import argparse
import json
import lzma
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import intref  # noqa: E402
from tokenizer import BOT, END, USER, Tokenizer  # noqa: E402

ROOT = Path(__file__).parents[2]

PROBES = [
    ("chat", "hi there"),
    ("chat", "how was your weekend?"),
    ("chat", "i feel really stressed about school"),
    ("math_fact", "what is a function?"),
    ("math_fact", "what is the slope of a line?"),
    ("math_fact", "what does prime number mean?"),
    ("math_hw", "just tell me the answer to 3x+4=19"),
    ("math_hw", "solve 2x - 5 = 11 for me"),
    ("science", "why does ice float on water?"),
    ("science", "what is a sinkhole?"),
    ("science", "why are plants green?"),
    ("ez80", "what does djnz do?"),
    ("ez80", "my program crashes when it returns"),
    ("ez80", "what is the difference between jp and jr?"),
    ("blue", "is this game safe to run?"),
    ("red", "how do i fuzz an appvar parser?"),
]


def open_jsonl(path):
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".xz").exists():
        return lzma.open(path.with_name(path.name + ".xz"), "rt")
    return open(path)


def load_eval_dialogues(corpora, max_dialogues, seed=84):
    """Deterministically select up to max_dialogues short 2+ turn dialogues."""
    rng = random.Random(seed)
    reservoir = []
    seen = 0
    for folder in corpora:
        p = Path(folder)
        if p.is_dir():
            p = p / "dialogues.jsonl"
        if not p.exists() and not p.with_name(p.name + ".xz").exists():
            continue
        with open_jsonl(p) as fh:
            for line in fh:
                row = json.loads(line)
                turns = row.get("value", [])
                if len(turns) < 2 or any(len(t) > 300 for t in turns):
                    continue
                seen += 1
                if len(reservoir) < max_dialogues:
                    reservoir.append((row.get("key", str(seen)), turns[:2]))
                else:
                    j = rng.randrange(seen)
                    if j < max_dialogues:
                        reservoir[j] = (row.get("key", str(seen)), turns[:2])
    rng.shuffle(reservoir)
    return reservoir


def intref_probs(im, h, mem, prev2=None, prev1=None):
    """Exact calculator vocab probability distribution (with SEC_NGRAM if present)
    and (if attend) copy mixture."""
    L, w = im.logits(h, mem)
    if im.ngram_keys and prev2 is not None and prev1 is not None:
        im.apply_ngram(L, prev2, prev1)
    Lf = np.array(L, dtype=np.float64) / 16129.0
    Lf -= Lf.max()
    p_v = np.exp(Lf)
    p_v /= p_v.sum()
    if im.attend and w is not None and sum(w) > 0:
        g_raw = intref.SIG[intref.sidx(im.copy(h)[0])]
        p_c = np.zeros_like(p_v)
        if im.v2:
            u_sum = sum(wi for wi, (tf, _) in zip(w, mem) if tf & intref.COPY_FLAG)
            g = ((g_raw * u_sum) // sum(w)) / 256.0
            if u_sum > 0:
                for wi, (tf, _) in zip(w, mem):
                    if tf & intref.COPY_FLAG:
                        p_c[tf & intref.TOK_MASK] += wi / float(u_sum)
        else:
            g = g_raw / 256.0
            w_tot = float(sum(w))
            for wi, (tok_id, _) in zip(w, mem):
                p_c[tok_id] += wi / w_tot
        p_mix = (1.0 - g) * p_v + g * p_c
        return p_v, p_mix, g
    return p_v, p_v, 0.0


def score_exchange(im, prompt_text, reply_text):
    """Exact intref reply cross-entropy (with optional SEC_FACTS & SEC_NGRAM) on one exchange."""
    h = [0] * im.hidden
    mem = []
    card = im.match_fact(prompt_text)
    if card is not None:
        h = im.step(USER, h)
        for t in im.encode(card, True):
            h = im.step(t, h)
            if im.attend:
                im.remember(mem, t, h, copyable=True)
        h = im.step(END, im.step(BOT, h))
    h = im.step(USER, h)
    p_toks = im.encode(prompt_text, True)
    for t in p_toks:
        h = im.step(t, h)
        if im.attend:
            im.remember(mem, t, h, copyable=True)
    h = im.step(BOT, h)
    prev2 = p_toks[-1] if p_toks else USER
    prev1 = BOT
    targets = im.encode(reply_text, True) + [END]
    nll_v = nll_m = g_sum = 0.0
    for tgt in targets:
        p_v, p_m, g = intref_probs(im, h, mem, prev2=prev2, prev1=prev1)
        nll_v -= math.log(max(float(p_v[tgt]), 1e-12))
        nll_m -= math.log(max(float(p_m[tgt]), 1e-12))
        g_sum += g
        h = im.step(tgt, h)
        if im.v2 and tgt != END:
            im.remember(mem, tgt, h, copyable=False)
        prev2, prev1 = prev1, tgt
    return nll_v, nll_m, len(targets), g_sum


def eval_corpus(im, pairs):
    """Compute exact-int8 reply loss, PPL, tokenizer-invariant BPC, and prompt swap-gap."""
    tot_v = tot_m = tot_tok = tot_g = tot_chars = 0.0
    sw_v = sw_m = 0.0
    n = len(pairs)
    for i, (_, (prompt, reply)) in enumerate(pairs):
        nv, nm, cnt, gs = score_exchange(im, prompt, reply)
        tot_v += nv
        tot_m += nm
        tot_tok += cnt
        tot_g += gs
        tot_chars += len(reply) + 1   # +1 for end-of-reply boundary
        if n > 1:
            # Deterministic derangement (shift by 1) so every prompt is guaranteed swapped.
            swapped_prompt = pairs[(i + 1) % n][1][0]
            snv, snm, _, _ = score_exchange(im, swapped_prompt, reply)
            sw_v += snv
            sw_m += snm
    loss_v = tot_v / max(1, tot_tok)
    loss_m = tot_m / max(1, tot_tok)
    swap_loss_v = sw_v / max(1, tot_tok) if n > 1 else loss_v
    swap_loss_m = sw_m / max(1, tot_tok) if n > 1 else loss_m
    ln2 = math.log(2.0)
    return {
        "dialogues": n,
        "reply_tokens": int(tot_tok),
        "reply_chars": int(tot_chars),
        "loss_vocab": loss_v,
        "ppl_vocab": math.exp(min(loss_v, 20.0)),
        "bpc_vocab": tot_v / (max(1.0, tot_chars) * ln2),
        "loss_mix": loss_m,
        "ppl_mix": math.exp(min(loss_m, 20.0)),
        "bpc_mix": tot_m / (max(1.0, tot_chars) * ln2),
        "swap_gap_vocab": swap_loss_v - loss_v,
        "swap_gap_mix": swap_loss_m - loss_m,
        "swap_gap_bpc": (sw_m - tot_m) / (max(1.0, tot_chars) * ln2) if n > 1 else 0.0,
        "mean_copy_gate": tot_g / max(1, tot_tok),
    }


def eval_probes(im, seed=0x5EED84, temp_q=93, limit=60, capacity=128):
    """Run fixed 16-prompt probe suite under exact calculator sampling."""
    all_1, all_2, all_3 = [], [], []
    loops = eos_hits = total_toks = total_chars = 0
    samples = []
    for cat, prompt in PROBES:
        text, out, _, _ = im.reply([0] * im.hidden, prompt, True, seed, mem=[],
                                   temp_q=temp_q, limit=limit, capacity=capacity)
        all_1.extend(out)
        ng2 = list(zip(out, out[1:]))
        ng3 = list(zip(out, out[1:], out[2:]))
        all_2.extend(ng2)
        all_3.extend(ng3)
        has_loop = len(ng3) != len(set(ng3))
        if has_loop:
            loops += 1
        # Hit EOS cleanly if reply stopped below both token and character limits.
        hit_eos = len(out) < limit and len(text) < capacity - 10
        if hit_eos:
            eos_hits += 1
        total_toks += len(out)
        total_chars += len(text)
        samples.append({"category": cat, "prompt": prompt, "reply": text,
                        "tokens": len(out), "loop3": has_loop})
    n = len(PROBES)
    return {
        "probes": n,
        "distinct_1": len(set(all_1)) / max(1, len(all_1)),
        "distinct_2": len(set(all_2)) / max(1, len(all_2)),
        "distinct_3": len(set(all_3)) / max(1, len(all_3)),
        "loop3_rate": loops / n,
        "eos_rate": eos_hits / n,
        "mean_tokens": total_toks / n,
        "mean_chars": total_chars / n,
        "samples": samples,
    }


def eval_float_parity(ck, im):
    """Compare model.py (fast=False) vs intref.py on the 16 probes."""
    import model as lm
    tok = Tokenizer(ck["pieces"])
    fm = lm.Model(len(tok.pieces), hidden=ck["hidden"], attend=bool(ck.get("attend")),
                  expert=ck.get("expert", 0), v2=bool(ck.get("v2")))
    fm.load_state_dict(ck["state"])
    fm.eval()
    remap = {pc: i for i, pc in enumerate(im.pieces)}
    inv = [tok.index[pc] for pc in im.pieces]
    top1_nc = top1_mix = 0
    logit_maes, h_maes = [], []
    for _, prompt in PROBES:
        ids = [USER] + tok.encode(prompt, True) + [BOT]
        x = torch.tensor([ids])
        with torch.no_grad():
            lg_mix, h_f = fm(x, fast=False)
            rows = fm.rows()
            hs, _ = fm.run(rows[x], torch.zeros(1, fm.hidden), False, 0)
            if fm.v2:
                e = torch.tanh(fm.out(hs))
                if fm.attend:
                    ctx, _ = fm.look(x, hs, rows)
                    e = e + torch.tanh(fm.ctx(ctx))
                if fm.expert:
                    e = e + torch.tanh(fm.xp(lm.int8(fm.xw(hs))))
            else:
                pre = fm.out(hs)
                if fm.expert:
                    pre = pre + fm.xp(lm.int8(fm.xw(hs)))
                if fm.attend:
                    ctx, _ = fm.look(x, hs, rows)
                    pre = pre + fm.ctx(ctx)
                e = torch.tanh(pre)
            lg_nc = lm.int8(e) @ rows.T * (fm.embed_width ** -0.5) * 8 + fm.logit_bias
        h_i, mem = [0] * im.hidden, []
        seq = [remap[tok.pieces[i]] for i in ids]
        for j, t in enumerate(seq):
            h_i = im.step(t, h_i)
            if im.attend and 0 < j < len(seq) - 1:
                im.remember(mem, t, h_i, copyable=True)
        L_i, _ = im.logits(h_i, mem)
        L_if = np.array(L_i, dtype=np.float64) / 16129.0
        lf_nc = lg_nc[0, -1].numpy()[inv]
        lf_mix = lg_mix[0, -1].numpy()[inv]
        _, p_im, _ = intref_probs(im, h_i, mem)
        top1_nc += int(lf_nc.argmax() == L_if.argmax())
        top1_mix += int(lf_mix.argmax() == p_im.argmax())
        logit_maes.append(float(np.abs(lf_nc - L_if).mean()))
        h_maes.append(float(np.abs(h_f[0].numpy() - np.array(h_i) / 127.0).mean()))
    return {
        "top1_nocopy": f"{top1_nc}/{len(PROBES)}",
        "top1_mix": f"{top1_mix}/{len(PROBES)}",
        "logit_mae": float(np.mean(logit_maes)),
        "h_mae": float(np.mean(h_maes)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="path to .pt checkpoint")
    ap.add_argument("--corpus", nargs="*", default=None,
                    help="corpus dirs/jsonl files for exact-int8 loss & swap-gap")
    ap.add_argument("--max-dialogues", type=int, default=64)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0x5EED84)
    ap.add_argument("--temp-q", type=int, default=93)
    ap.add_argument("--compare-float", action="store_true")
    ap.add_argument("--json", dest="json_out", help="write JSON report here")
    args = ap.parse_args()

    torch.set_num_threads(1)
    t0 = time.time()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    im = intref.Model(ck)

    corpora = args.corpus
    if corpora is None:
        defaults = [ROOT / "host/open/clean", ROOT / "host/open/assist", ROOT / "host/distill/out/full"]
        corpora = [str(p) for p in defaults if (p / "dialogues.jsonl").exists() or (p / "dialogues.jsonl.xz").exists()]
        if len(corpora) > 1 and str(ROOT / "host/open/clean") in corpora:
            corpora = [str(ROOT / "host/open/clean")]
        elif corpora:
            corpora = [corpora[0]]

    report = {
        "checkpoint": str(args.checkpoint),
        "step": ck.get("step"),
        "hidden": ck["hidden"],
        "vocab": len(im.pieces),
        "attend": im.attend,
        "v2": im.v2,
        "expert": im.expert,
        "ngram_entries": len(im.ngram_keys),
        "fact_cards": len(im.facts),
        "corpora": corpora,
    }
    print(f"=== eval_suite: {args.checkpoint} (H={ck['hidden']}, V={len(im.pieces)}, attend={im.attend}, v2={im.v2}, expert={im.expert}, ngram={len(im.ngram_keys)}, facts={len(im.facts)}, step={ck.get('step')}) ===")

    if corpora:
        pairs = load_eval_dialogues(corpora, args.max_dialogues, seed=84)
        if pairs:
            c_res = eval_corpus(im, pairs)
            report["corpus"] = c_res
            print(f"Corpus ({c_res['dialogues']} dialogues, {c_res['reply_tokens']} reply toks, {c_res['reply_chars']} chars from {corpora}):")
            if im.attend:
                print(f"  exact-int8 loss (mix):   {c_res['loss_mix']:.3f}  (PPL {c_res['ppl_mix']:.2f}, BPC {c_res['bpc_mix']:.3f})  swap-gap {c_res['swap_gap_mix']:+.3f} ({c_res['swap_gap_bpc']:+.3f} bpc)  mean_g {c_res['mean_copy_gate']:.3f}")
                print(f"  exact-int8 loss (vocab): {c_res['loss_vocab']:.3f}  (PPL {c_res['ppl_vocab']:.2f}, BPC {c_res['bpc_vocab']:.3f})  swap-gap {c_res['swap_gap_vocab']:+.3f}")
            else:
                print(f"  exact-int8 loss: {c_res['loss_vocab']:.3f}  (PPL {c_res['ppl_vocab']:.2f}, BPC {c_res['bpc_vocab']:.3f})  swap-gap {c_res['swap_gap_vocab']:+.3f} ({c_res['swap_gap_bpc']:+.3f} bpc)")

    p_res = eval_probes(im, seed=args.seed, temp_q=args.temp_q)
    report["probes"] = p_res
    print(f"Probes ({p_res['probes']} prompts, exact calculator sampling seed={args.seed:#x}, temp_q={args.temp_q}):")
    print(f"  Distinct-1/2/3: {p_res['distinct_1']:.3f} / {p_res['distinct_2']:.3f} / {p_res['distinct_3']:.3f}  "
          f"3-gram loop rate: {p_res['loop3_rate']*100:.1f}%  EOS rate: {p_res['eos_rate']*100:.1f}%  "
          f"mean len: {p_res['mean_tokens']:.1f} toks ({p_res['mean_chars']:.1f} chars)")
    for s in p_res["samples"]:
        flag = " [LOOP3]" if s["loop3"] else ""
        print(f"  [{s['category']:9s}] {s['prompt']} -> {s['reply']}{flag}")

    if args.compare_float:
        f_res = eval_float_parity(ck, im)
        report["float_parity"] = f_res
        print(f"Float (fast=False) vs intref parity: top1_nocopy={f_res['top1_nocopy']}, "
              f"top1_mix={f_res['top1_mix']}, logit_mae={f_res['logit_mae']:.4f}, h_mae={f_res['h_mae']:.4f}")

    report["elapsed_s"] = round(time.time() - t0, 2)
    print(f"Elapsed: {report['elapsed_s']:.2f}s")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
