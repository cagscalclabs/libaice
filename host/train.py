"""Rebuild every network with deterministic full-batch Adam on the CPU.

Built-in features have free rows. Archived words get rows by projecting the
frozen donor embedding through one learned matrix, so words that never occur in
a training phrase still land near related ones. `--cv` scores hyperparameters
on folds of the training phrases and never reads heldout.py.
"""
import json
import os
import sys
from multiprocessing import Pool
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # Parallel by network instead.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
from dialogue import DOMAINS
from expanded import examples
from natural import COMMON, PHRASES
from neural import (ACTIONS, CONTEXT, LEX, LEXICON, MODEL, NAMES, VOCAB, WIDTH,
                    WORDS, infer, tokens)
from openwords import Donor, select

SEED = 84
DECAY = .003     # Projection weight decay.
STEPS = 1200
DROP = 0.        # Chance of hiding each word in a training step.
WORKERS = min(6, max(1, (os.cpu_count() or 2)-2))
FRAMES = ("{}", "help me with {}", "explain {}", "i am confused about {}", "how does {} work",
          "i want to learn about {}", "what is {}")


def natural(domain, lexicon):
    """(wanted action, text, tokens) for each authored phrase."""
    for table in (COMMON, PHRASES[domain]):
        for action, group in table.items():
            for text in group.split("|"):
                ids = tokens(text, domain, lexicon)
                if ids:
                    yield action, text, ids


def dataset(domain, vectors, phrases):
    """Rows of (previous action, tokens, target). Repeats act as weights."""
    rows = [(p, ids, a) for (p, ids), a in examples(domain).items()]
    for i, (action, _, ids) in enumerate(phrases):
        for p in {0, action, (i*5+3) % ACTIONS, (i*7+9) % ACTIONS}:
            target = 4 if action == 3 and (p in (3, 5) or 6 <= p <= 11) else action
            rows.append((p, ids, target))
    # Show the projection each topic word as a donor vector, not only as an ID.
    for topic, (group, *_) in enumerate(DOMAINS[domain]):
        for j, word in enumerate(w for w in group.split() if w not in VOCAB):
            for k, frame in enumerate(FRAMES):
                ids = [f"={word}" if w == "{}" else VOCAB[w] for w in frame.split()
                       if w == "{}" or VOCAB.get(w)] if all(
                           w == "{}" or w in VOCAB for w in frame.split()) else [f"={word}"]
                rows.append(((j*7+k*3) % ACTIONS if k else 0, ids, topic+6))
    return rows


def quantize(w):
    return np.clip(np.rint(w*3), -8, 7)/3


def fit(domain, donor, vectors, phrases, decay=DECAY, steps=STEPS, drop=DROP):
    rows = dataset(domain, vectors, phrases)
    used = sorted({t for _, ids, _ in rows for t in ids if isinstance(t, str)})
    place = {w: i for i, w in enumerate(used)}
    dense = np.array([donor.vector(w[1:]) if w[0] == "=" else vectors[w] for w in used])
    x = np.zeros((len(rows), CONTEXT+ACTIONS))
    xw = np.zeros((len(rows), len(used)))
    y = np.zeros((len(rows), ACTIONS))
    for i, (prev, ids, target) in enumerate(rows):
        x[i, CONTEXT+prev] += 1
        for t in ids:
            if isinstance(t, str):
                xw[i, place[t]] += 1
            else:
                x[i, t] += 1
        y[i, target] = 1
    rng = np.random.default_rng(SEED + domain)
    params = [rng.normal(0, .35, (CONTEXT+ACTIONS, WIDTH)), rng.normal(0, .35, (ACTIONS, WIDTH)),
              rng.normal(0, .05, (dense.shape[1], WIDTH))]
    rates, decays = (.025, .025, .005), (.003, .003, decay)
    moments = [(np.zeros_like(w), np.zeros_like(w)) for w in params]
    for step in range(1, steps+1):
        late = step > steps*2//3
        emb, head, proj = params
        words = dense @ proj
        if late:      # Straight-through quantization of everything the CE stores.
            emb, head, words = map(quantize, (emb, head, words))
        # Context rows are never hidden. A fresh mask each step limits memorizing.
        a, b = x, xw
        if drop:
            a, b = x * (rng.random(x.shape) >= drop), xw * (rng.random(xw.shape) >= drop)
            a[:, CONTEXT:] = x[:, CONTEXT:]
        h = np.clip(a @ emb + b @ words, 0, 5)
        z = h @ head.T
        prob = np.exp(z - z.max(axis=1, keepdims=True))
        err = prob / prob.sum(axis=1, keepdims=True) - y
        back = (err @ head) * (h > 0) * (h < 5)
        grads = [a.T @ back, err.T @ h, dense.T @ (b.T @ back)]
        for w, grad, (m, v), rate, wd in zip(params, grads, moments, rates, decays):
            grad += wd*w
            m[:] = .9*m + .1*grad
            v[:] = .999*v + .001*grad**2
            w -= rate*(.08 if late else 1) * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step))+1e-8)
    return params


def integers(matrix):
    return np.clip(np.rint(matrix*3), -8, 7).astype(int)


def codebook(rows, size=256, rounds=30):
    """Share int4 rows between words. Deterministic k-means, zero row kept."""
    rng = np.random.default_rng(SEED)
    unique, counts = np.unique(rows, axis=0, return_counts=True)
    if len(unique) <= size:
        centers = unique.astype(float)
    else:
        centers = [np.zeros(rows.shape[1])]
        near = (unique**2).sum(1).astype(float)
        while len(centers) < size:
            centers.append(unique[rng.choice(len(unique), p=near/near.sum())].astype(float))
            near = np.minimum(near, ((unique-centers[-1])**2).sum(1))
        centers = np.array(centers)
        for _ in range(rounds):
            nearest = distance(unique, centers).argmin(1)
            for k in range(1, size):
                mask = nearest == k
                if mask.any():
                    centers[k] = np.average(unique[mask], axis=0, weights=counts[mask])
    codes = np.clip(np.rint(centers), -8, 7).astype(int)
    codes = np.vstack([codes, np.zeros((size-len(codes), rows.shape[1]), int)])
    return codes, distance(rows, codes).argmin(1)


def distance(a, b):
    return (a**2).sum(1)[:, None] - 2*a@b.T + (b**2).sum(1)[None]


def model(params, vectors, shared=True):
    emb, head, proj = params
    names = list(vectors)
    rows = integers(np.array([vectors[w] for w in names]) @ proj)
    codes, index = codebook(rows)
    if shared:
        rows = codes[index]
    return [integers(emb).tolist(), integers(head).tolist(), dict(zip(names, rows.tolist()))], codes, index


def pack(matrix):
    q = np.asarray(matrix) & 15
    return [bytes(map(int, row)).hex() for row in (q[:, ::2] | (q[:, 1::2] << 4))]


def fold_score(job):
    """Score one network on held-back training phrases."""
    domain, decay, drop, steps, folds = job
    donor = Donor()
    vectors = select(domain, donor)
    phrases = list(natural(domain, vectors))
    tally = np.zeros(4, int)
    for fold in range(folds):
        keep = [r for i, r in enumerate(phrases) if i % 4 != fold]
        test = [r for i, r in enumerate(phrases) if i % 4 == fold]
        params = fit(domain, donor, vectors, keep, decay, steps, drop)
        own, shared = (model(params, vectors, s)[0] for s in (False, True))
        for action, text, _ in test:
            got = infer(shared, text, (0, 0), domain)[0]
            tally += [infer(own, text, (0, 0), domain)[0] == action, got == action, got == 0, 1]
    return tally


def cross_validate(pool, configs, steps=600, folds=4):
    jobs = [(d, *c, steps, folds) for c in configs for d in range(len(NAMES))]
    rows = pool.map(fold_score, jobs, chunksize=1)
    for i, config in enumerate(configs):
        own, shared, neutral, total = sum(rows[i*len(NAMES):(i+1)*len(NAMES)])
        print(f"decay, drop {config}: own rows {own}/{total}, shared rows {shared}/{total}, "
              f"of which fell back {neutral}", flush=True)


def build(domain):
    donor = Donor()
    vectors = select(domain, donor)
    phrases = list(natural(domain, vectors))
    params = fit(domain, donor, vectors, phrases)
    (embed, head, _), codes, index = model(params, vectors)
    print(NAMES[domain], len(phrases), "phrases,", len(vectors), "archived words", flush=True)
    return (dict(lex=LEX[domain], embed=pack(embed), head=pack(head)),
            dict(codes=pack(codes), words=dict(sorted(zip(vectors, index.tolist())))))


def main():
    with Pool(WORKERS) as pool:
        if "--cv" in sys.argv:
            return cross_validate(pool, [(DECAY, DROP), (.03, 0.), (.003, .2)])
        built = pool.map(build, range(len(NAMES)), chunksize=1)
    data = dict(seed=SEED, words=WORDS, models={n: b[0] for n, b in zip(NAMES, built)})
    MODEL.write_text(json.dumps(data, indent=2)+"\n")
    LEXICON.write_text(json.dumps({n: b[1] for n, b in zip(NAMES, built)}, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
