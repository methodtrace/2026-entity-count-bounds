"""Score held-out entities with a trigram, an embedding and a trained matcher.

This is the program behind data/results/matcher_histograms.json and
matcher_repeats.json. It is not part of run_all.py, because neural scores
change with the processor and the number of threads, and a retrained classifier
can differ from the released one. It also needs torch 2.16, transformers 5.27.1
and sentence-transformers 6.3.0, and it downloads two public models.

    python3 code/matcher_models.py PYJEDAI SPLINK OUTPUT.json [--split SEED] [FILE ...]

PYJEDAI and SPLINK are the source folders that benchmark_histograms.py uses.
FILE is one of the six file names, and the default is all of them. --split
draws another random split and trains again, with the seeds listed in
matcher_repeats.json. Expect several hours on a processor without a GPU.
matchers.py does everything after this step exactly, from the stored patterns.
"""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from benchmark_histograms import hist, patterns
from matchers import scores
from public_data import NAMES, center, check_sources, components, load, pivot, similarity, vectors

SEED = 20261222
EMBEDDING = "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
CLASSIFIER = "cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"
TOKENS = 192
# Scores and thresholds are integers in millionths.
CUTS = {("trigram", "main"): range(300000, 900001, 50000),
        ("embedding", "main"): range(600000, 960001, 30000),
        ("classifier", "main"): range(300000, 900001, 50000),
        ("classifier", "extended"): (950000, 980000, 990000, 995000, 998000, 999000)}


def nearest(block, n, k):
    """Pairs joining each record to its k best others. block(a, b) scores rows a to b."""
    k, out = min(k, n - 1), set()
    for a in range(0, n, 512):
        s = block(a, min(a + 512, n))
        s[np.arange(len(s)), np.arange(a, a + len(s))] = -9
        if n < 8000:
            best = np.argsort(-s, axis=1, kind="stable")[:, :k]
        else:
            best = np.argpartition(-s, k - 1, axis=1)[:, :k]
        i, j = np.repeat(np.arange(a, a + len(s)), k), best.ravel()
        out.update(zip(np.minimum(i, j).tolist(), np.maximum(i, j).tolist()))
    return out


def prepare(name, jed, spl, encoder, seed):
    """Split by entity: 40% training, 20% validation, 40% test. List candidate pairs in each part."""
    import torch
    d, y = load(name, jed, spl)
    y = pd.factorize(y)[0]
    entities = y.max() + 1
    order = np.random.default_rng([seed, NAMES.index(name)]).permutation(entities)
    part = np.full(entities, 2)
    part[order[:round(.6 * entities)]] = 1
    part[order[:round(.4 * entities)]] = 0
    cells = d.astype(str)
    plain = cells.agg(" ".join, axis=1).to_numpy()
    tagged = np.array([" ".join(f"COL {c} VAL {v}" for c, v in zip(d.columns, row))
                       for row in cells.to_numpy()], dtype=object)
    k = max(10, int(np.bincount(y[part[y] == 0]).max()))
    out = {}
    for p, label in enumerate(("train", "validation", "test")):
        rows = np.flatnonzero(part[y] == p)
        with torch.autocast("cpu", torch.bfloat16):
            e = encoder.encode(plain[rows].tolist(), batch_size=64, show_progress_bar=False,
                               convert_to_numpy=False)
        e = torch.stack(list(e)).float().numpy()
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        x = vectors(plain[rows])
        near = csr_matrix((x.data * 2.0**-45, x.indices, x.indptr), shape=x.shape)
        pairs = (nearest(lambda a, b: e[a:b] @ e.T, len(rows), k)
                 | nearest(lambda a, b: np.asarray((near[a:b] @ near.T).todense()), len(rows), k))
        i, j = np.array(sorted(pairs), dtype=np.int64).T
        cosine = np.einsum("ij,ij->i", e[i].astype(float), e[j].astype(float))
        out[label] = dict(y=pd.factorize(y[rows])[0], i=i, j=j, text=tagged[rows],
                          embedding=np.rint(cosine * 1e6).astype(np.int64),
                          trigram=np.rint(similarity(x, i, j) / 2**40 * 1e6).astype(np.int64))
    return out


def average_precision(y, s):
    y = y[np.argsort(-s, kind="stable")]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1))[y == 1].mean())


def classify(name, parts, seed):
    """Fine-tune on training pairs, keep the best epoch on validation pairs, score every candidate."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    f = NAMES.index(name)
    torch.manual_seed(seed + f)
    rng = np.random.default_rng([seed, f, 1])
    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER[0], revision=CLASSIFIER[1])
    model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER[0], revision=CLASSIFIER[1],
                                                               num_labels=1)

    def forward(text, i, j):
        tokens = tokenizer(text[i].tolist(), text[j].tolist(), padding=True, truncation=True,
                           max_length=TOKENS, return_tensors="pt")
        with torch.autocast("cpu", torch.bfloat16):
            return model(**tokens).logits.float().squeeze(1)

    def logits(text, i, j):
        model.eval()
        size = np.array([len(t) for t in text])
        order, out = np.argsort(size[i] + size[j]), np.empty(len(i), np.float32)
        with torch.inference_mode():
            for s in range(0, len(i), 128):
                o = order[s:s + 128]
                out[o] = forward(text, i[o], j[o]).numpy()
        return out

    train, held = parts["train"], parts["validation"]
    groups = {}
    for record, entity in enumerate(train["y"]):
        groups.setdefault(entity, []).append(record)
    match = np.array([(a, b) for g in groups.values() for q, a in enumerate(g) for b in g[q + 1:]])
    if len(match) > 4000:
        match = match[rng.choice(len(match), 4000, replace=False)]
    other = np.stack([train["i"], train["j"]], 1)[train["y"][train["i"]] != train["y"][train["j"]]]
    other = other[rng.choice(len(other), min(len(other), 3 * len(match)), replace=False)]
    pairs = np.concatenate([match, other])
    labels = np.r_[np.ones(len(match)), np.zeros(len(other))].astype(np.float32)
    some = np.arange(len(held["i"]))
    if len(some) > 10000:
        some = np.sort(rng.choice(some, 10000, replace=False))
    hi, hj = held["i"][some], held["j"][some]
    truth = (held["y"][hi] == held["y"][hj]).astype(int)

    optimizer = torch.optim.AdamW(model.parameters(), 2e-5, weight_decay=.01)
    loss = torch.nn.BCEWithLogitsLoss()
    size = np.array([len(t) for t in train["text"]])
    best, worse, keep = -1, 0, None
    for epoch in range(1, 6):
        model.train()
        order, batches = rng.permutation(len(pairs)), []
        for s in range(0, len(order), 1600):  # similar lengths share a batch
            c = order[s:s + 1600]
            c = c[np.argsort(size[pairs[c, 0]] + size[pairs[c, 1]])]
            batches += [c[q:q + 32] for q in range(0, len(c), 32)]
        for q in rng.permutation(len(batches)):
            b = batches[q]
            flip = rng.random(len(b)) < .5
            i, j = np.where(flip, pairs[b].T[::-1], pairs[b].T)
            loss(forward(train["text"], i, j), torch.from_numpy(labels[b])).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            optimizer.zero_grad()
        found = average_precision(truth, logits(held["text"], hi, hj))
        print(f"{name}: epoch {epoch}, validation average precision {found:.4f}", flush=True)
        if found > best:
            best, worse, keep = found, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            worse += 1
            if worse == 2:
                break
    model.load_state_dict(keep)
    for label in ("validation", "test"):
        z = logits(parts[label]["text"], parts[label]["i"], parts[label]["j"]).astype(float)
        parts[label]["classifier"] = np.rint(1e6 / (1 + np.exp(-z))).astype(np.int64)


def cluster(task):
    """The four procedures of the main grid at one threshold. Ties go to the smaller record indices."""
    part, matcher, cut = task
    i, j, s, y = part["i"], part["j"], part[matcher], part["y"]
    order = np.lexsort((j, i, -s))
    order = order[s[order] >= cut]
    n, e = len(y), (i[order], j[order], s[order])
    turn = np.random.default_rng(23).permutation(n).tolist()
    out = []
    for method, labels in (("components", components(n, *e[:2])), ("center", center(n, e, False)),
                           ("merge-center", center(n, e, True)), ("pivot", pivot(n, e, turn))):
        z = pd.factorize(labels, sort=False)[0]
        out.append(dict(method=method, cut=cut / 1e6,
                        digest=sha256(z.astype("<i8").tobytes()).hexdigest(),
                        clusters=hist(np.bincount(z)), patterns=patterns(y, z)))
    return out


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    import torch
    from sentence_transformers import SentenceTransformer
    jed, spl, target, *names = sys.argv[1:]
    seed = SEED
    if names[:1] == ["--split"]:
        seed, names = int(names[1]), names[2:]
    check_sources(jed, spl)
    torch.set_num_threads(1)
    encoder = SentenceTransformer(EMBEDDING[0], revision=EMBEDDING[1], device="cpu")
    encoder.max_seq_length = TOKENS
    done = {}
    for name in names or NAMES:
        parts = prepare(name, jed, spl, encoder, seed)
        classify(name, parts, seed)
        with ProcessPoolExecutor() as pool:
            for (matcher, grid), cuts in CUTS.items():
                held, test = ([g for out in pool.map(cluster, [(parts[p], matcher, c) for c in cuts]) for g in out]
                              for p in ("validation", "test"))
                rows = []
                for v, t in zip(held, test, strict=True):
                    q, r = scores(v)
                    row = dict(method=t["method"], cut=t["cut"], validation_F1=str(F(2 * q * r, q + r)))
                    rows.append(json.dumps({**row, **t}, separators=(",", ":")))
                truth = json.dumps(hist(np.bincount(parts["test"]["y"])), separators=(",", ":"))
                done[grid, matcher, name] = (f'{{"matcher":"{matcher}","grid":"{grid}","split":{seed},"data":"{name}",'
                                             f'"truth":{truth},"graphs":[\n' + ",\n".join(rows) + "\n]}")
    text = [done[key] for grid in ("main", "extended") for m in ("trigram", "embedding", "classifier")
            for key in [(grid, m, name) for name in names or NAMES] if key in done]
    with open(target, "w", encoding="utf-8", newline="\n") as file:
        file.write("[\n" + ",\n".join(text) + "\n]\n")


if __name__ == "__main__":
    main()
