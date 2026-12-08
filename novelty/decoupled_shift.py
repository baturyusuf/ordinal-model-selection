"""Decoupled certified shift (rule R14).

The certified shift (shift_rule.py, R10) multiplies both endpoint probabilities by the same factor e^b. Its
recalls are monotone in b because a common factor leaves the comparison between the two endpoints unchanged.
The decoupled shift keeps that comparison on the raw probabilities and gives each endpoint its own factor:

    predict 0      if e^{b0} p_0(x) >= max_{0<c<K-1} p_c(x)  and  p_0(x) >= p_{K-1}(x),
    predict K-1    if e^{bK} p_{K-1}(x) > max_{0<c<K-1} p_c(x)  and  p_{K-1}(x) > p_0(x),
    otherwise the interior category with the largest probability (ties to the lower category).

With b0 = bK = b this is the argmax rule of R10 at shift b. The decision region of endpoint 0 depends only on
b0 and grows with it, and that of endpoint K-1 depends only on bK, so each endpoint recall is a monotone
function of its own shift. Each endpoint is therefore certified on its own by fixed-sequence testing over the
grid of R10 from the largest shift down, at level delta/(2M) (a union over the two endpoints and the M
candidates), with the bounds of R10 (cluster-adjusted or exact Clopper-Pearson). Because the bound is computed
for the region of the rule that is used, the certificate refers to the deployed decision rule, unlike
thresholds certified one endpoint at a time and then combined. Fixed-sequence testing rejects every grid value
from the largest down to the certified shift, so every pair (b0, bK) with b0 >= b0_hat and bK >= bK_hat is
certified at once; the rule may therefore choose within this set:
    refine = 'min': the smallest certified shifts (b0_hat, bK_hat);
    refine = 'qwk': the certified pair with the largest inner QWK.
Among candidates certified at both endpoints the largest inner QWK is chosen; otherwise the fallback of R10.
"""
import numpy as np

import shift_rule as SR
from ecs import lcb_cluster, lcb_cp

GRID = np.asarray(SR.GRID, dtype=float)
TOL = 1e-12


def dec_pred(p, b0, bk):
    p = np.asarray(p, dtype=float)
    k = p.shape[1]
    mid = p[:, 1:k - 1]
    inner = mid.max(axis=1)
    pred = mid.argmax(axis=1) + 1
    is_k = (np.exp(bk) * p[:, -1] > inner) & (p[:, -1] > p[:, 0])
    is_0 = (np.exp(b0) * p[:, 0] >= inner) & (p[:, 0] >= p[:, -1])
    pred = np.where(is_k, k - 1, pred)
    return np.where(is_0, 0, pred)


def endpoint_bound(y, pred, e, groups, alpha, cluster=True):
    m = y == e
    hit = (pred[m] == e).astype(float)
    if cluster:
        _, inv = np.unique(groups[m], return_inverse=True)
        gx = np.bincount(inv, weights=hit)
        gn = np.bincount(inv).astype(float)
        return lcb_cluster(gx, gn, alpha)
    return lcb_cp(hit.sum(), m.sum(), alpha)


def certified_endpoint_shift(y, p, k, groups, e, r0, alpha, cluster=True):
    """Smallest certified shift of endpoint e (fixed sequence from the largest grid value down); None if the
    largest is not certified."""
    chosen = None
    for b in GRID[::-1]:
        pred = dec_pred(p, b, 0.0) if e == 0 else dec_pred(p, 0.0, b)
        if endpoint_bound(y, pred, e, groups, alpha, cluster) >= r0:
            chosen = float(b)
        else:
            break
    return chosen


def select_dcs(y, probs, k, groups, r0=0.2, delta=0.10, cluster=True, refine='min'):
    """Returns (index, (b0, bK), flag); flag True if both endpoints of the chosen candidate are certified."""
    m = len(probs)
    alpha = delta / (2 * m)
    cert = [(certified_endpoint_shift(y, p, k, groups, 0, r0, alpha, cluster),
             certified_endpoint_shift(y, p, k, groups, k - 1, r0, alpha, cluster)) for p in probs]
    ok = [i for i, (a, b) in enumerate(cert) if a is not None and b is not None]
    if ok:
        best = None
        for i in ok:
            b0, bk = cert[i]
            if refine == 'min':
                pairs = [(b0, bk)]
            else:
                pairs = [(u, v) for u in GRID if u >= b0 - TOL for v in GRID if v >= bk - TOL]
            for u, v in pairs:
                q = SR.qwk(y, dec_pred(probs[i], u, v))
                if best is None or q > best[0] + TOL:
                    best = (q, i, u, v)
        return best[1], (best[2], best[3]), True
    # fallback of R10: argmax rule, largest smaller lower bound at level delta/M, then QWK
    key = []
    for p in probs:
        pred = p.argmax(axis=1)
        v = [endpoint_bound(y, pred, e, groups, delta / m, cluster) for e in (0, k - 1)]
        key.append((min(v), SR.qwk(y, pred)))
    top = max(key)
    j = next(i for i in range(m) if top[0] - key[i][0] <= TOL and top[1] - key[i][1] <= TOL)
    return j, (0.0, 0.0), False
