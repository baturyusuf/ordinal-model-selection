"""Certified endpoint threshold shift (rule R10) and its uncertified counterpart (R11).

Instead of replacing a candidate whose endpoint recall is too low, the decision rule of every candidate
is shifted towards the endpoints: the probabilities of the lowest and the highest class are multiplied
by exp(b), b >= 0, and the class with the largest adjusted probability is predicted. With the same b
for both endpoints, neither endpoint loses cases to the other, so both endpoint recalls are
non-decreasing in b.

R10: for each candidate, the shifts of a fixed grid are tested in decreasing order (fixed-sequence
testing, Bauer 1991; Learn then Test, Angelopoulos et al.), each at level delta / M:
H_b: min(recall_low(b), recall_high(b)) < r0 is rejected when both cluster-adjusted Clopper-Pearson
lower bounds are at least r0. Testing stops at the first non-rejection; the smallest rejected shift
is the candidate's certified shift. Among candidates with a certified shift, the one with the largest
validation QWK after its shift is chosen. If no candidate is certified, the rule falls back to R7's
fallback (largest minimum lower bound at b = 0, then QWK).

Guarantee (for fixed candidates evaluated on validation data independent of their training data):
with probability at least 1 - delta, every certified (candidate, shift) pair has both endpoint recalls
at least r0, so the selected one does too.

R11: the same search with the plug-in recalls (no confidence bound), i.e. the smallest grid shift at
which both validation endpoint recalls reach r0.
"""
import numpy as np

from ecs import lcb_cluster, lcb_cp

GRID = np.round(np.arange(0.0, 4.0001, 0.25), 2)       # 17 shifts, exp(4) ~ 55-fold
TOL = 1e-12


def shift_pred(p, b):
    q = np.array(p, dtype=float, copy=True)
    q[:, 0] *= np.exp(b)
    q[:, -1] *= np.exp(b)
    return q.argmax(axis=1)


def qwk(y, pred):
    obs = np.mean((y - pred) ** 2)
    exp = np.var(y) + np.var(pred) + (np.mean(y) - np.mean(pred)) ** 2
    return 1 - obs / exp if exp > 0 else -np.inf


def endpoint_bounds(y, pred, k, groups, alpha, cluster=True):
    out = []
    for e in (0, k - 1):
        m = y == e
        hit = (pred[m] == e).astype(float)
        if cluster:
            uniq, inv = np.unique(groups[m], return_inverse=True)
            gx = np.bincount(inv, weights=hit, minlength=len(uniq))
            gn = np.bincount(inv, minlength=len(uniq)).astype(float)
            out.append(lcb_cluster(gx, gn, alpha))
        else:
            out.append(lcb_cp(hit.sum(), m.sum(), alpha))
    return out


def endpoint_recalls(y, pred, k):
    return [float((pred[y == e] == e).mean()) for e in (0, k - 1)]


def certified_shift(y, p, k, groups, r0, alpha, cluster=True):
    """Smallest grid shift certified by fixed-sequence testing from the largest shift down; None if the
    largest shift is not certified."""
    chosen = None
    for b in GRID[::-1]:
        lb = endpoint_bounds(y, shift_pred(p, b), k, groups, alpha, cluster)
        if min(lb) >= r0:
            chosen = float(b)
        else:
            break
    return chosen


def plugin_shift(y, p, k, r0):
    for b in GRID:
        if min(endpoint_recalls(y, shift_pred(p, b), k)) >= r0:
            return float(b)
    return None


def select_shift(y, probs, k, groups, r0=0.2, delta=0.10, certified=True, cluster=True):
    """probs: list of validation probability matrices (one per candidate).
    Returns (index, shift, flag): flag True if certified (R10) / floor met (R11)."""
    m = len(probs)
    alpha = delta / m
    shifts = [certified_shift(y, p, k, groups, r0, alpha, cluster) if certified else plugin_shift(y, p, k, r0)
              for p in probs]
    ok = [i for i in range(m) if shifts[i] is not None]
    if ok:
        q = {i: qwk(y, shift_pred(probs[i], shifts[i])) for i in ok}
        best = max(q.values())
        j = next(i for i in ok if best - q[i] <= TOL)
        return j, shifts[j], True
    # fallback at b = 0: largest minimum lower bound (R11: largest minimum recall), then QWK
    key = []
    for p in probs:
        pred = p.argmax(axis=1)
        v = endpoint_bounds(y, pred, k, groups, alpha, cluster) if certified else endpoint_recalls(y, pred, k)
        key.append((min(v), qwk(y, pred)))
    best = max(key)
    j = next(i for i in range(m) if best[0] - key[i][0] <= TOL and best[1] - key[i][1] <= TOL)
    return j, 0.0, False
