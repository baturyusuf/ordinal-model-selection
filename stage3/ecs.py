"""Selection rules of the Stage 3 protocol (PROTOCOL_3AB.md), including the endpoint-certified
selection rule (ECS). Pure functions on per-candidate validation statistics.

A candidate's validation statistics are a dict with
  qwk, amae, r (array of the two endpoint recalls), x, n (successes and cases per endpoint),
  gx, gn (lists of per-group successes and cases per endpoint; optional),
  ends_share (training shares of the two endpoints).
"""
import numpy as np
from scipy.stats import beta as beta_dist

TOL = 1e-12


def candidate_stats(y, pred, k, groups=None):
    """Validation statistics of one candidate from labels y and predicted classes pred."""
    obs = np.mean((y - pred) ** 2)
    exp = np.var(y) + np.var(pred) + (np.mean(y) - np.mean(pred)) ** 2
    cmae = np.array([np.abs(pred[y == c] - c).mean() for c in range(k)])
    s = {'qwk': 1 - obs / exp if exp > 0 else -np.inf, 'amae': float(cmae.mean()),
         'x': [], 'n': [], 'gx': [], 'gn': [], 'r': []}
    for e in (0, k - 1):
        m = y == e
        hit = (pred[m] == e).astype(float)
        s['x'].append(float(hit.sum()))
        s['n'].append(int(m.sum()))
        s['r'].append(float(hit.mean()))
        if groups is not None:
            g = groups[m]
            uniq, inv = np.unique(g, return_inverse=True)
            s['gx'].append(np.bincount(inv, weights=hit, minlength=len(uniq)))
            s['gn'].append(np.bincount(inv, minlength=len(uniq)).astype(float))
    s['r'] = np.array(s['r'])
    return s


def lcb_cp(x, n, alpha):
    """One-sided exact Clopper-Pearson lower bound (x may be fractional for effective sizes)."""
    if n <= 0 or x <= 0:
        return 0.0
    return float(beta_dist.ppf(alpha, x, n - x + 1))


def lcb_cluster(gx, gn, alpha):
    """Clopper-Pearson bound with a cluster design effect (ratio-estimator variance over groups)."""
    n = gn.sum()
    x = gx.sum()
    if n <= 0 or x <= 0:
        return 0.0
    r = x / n
    g = len(gn)
    d = 1.0
    if 0 < r < 1 and g > 1:
        v_cl = g / (g - 1) * np.sum((gx - r * gn) ** 2) / n ** 2
        d = max(1.0, v_cl / (r * (1 - r) / n))
    n_eff = n / d
    return lcb_cp(r * n_eff, n_eff, alpha)


def _argmax_qwk(stats, idx):
    best = max(stats[i]['qwk'] for i in idx)
    return next(i for i in idx if best - stats[i]['qwk'] <= TOL)


def select(rule, stats, r0=0.2, delta=0.10, lam=1.0, cluster=False):
    """Return (index, flag). flag: True if the floor was met / the choice certified, False otherwise,
    None for rules without such a notion."""
    idx = list(range(len(stats)))
    mins = [float(np.min(s['r'])) for s in stats]
    if rule == 'qwk':
        return _argmax_qwk(stats, idx), None
    if rule in ('floor_amae', 'floor_maxmin'):
        feas = [i for i in idx if mins[i] >= r0]
        if feas:
            return _argmax_qwk(stats, feas), True
        if rule == 'floor_amae':
            best = min(s['amae'] for s in stats)
            return next(i for i in idx if stats[i]['amae'] - best <= TOL), False
        key = [(mins[i], stats[i]['qwk']) for i in idx]
        best = max(key)
        return next(i for i in idx if best[0] - key[i][0] <= TOL and best[1] - key[i][1] <= TOL), False
    if rule == 'adaptive':
        mstar = max(mins)
        j = next(i for i in idx if mstar - mins[i] <= TOL)
        e = int(np.argmin(stats[j]['r']))
        n_e = stats[j]['n'][e]
        se = np.sqrt(mstar * (1 - mstar) / n_e) if n_e > 0 else 0.0
        c = float(max(stats[j]['ends_share']))
        tau = min(mstar, max(c, mstar - se))
        return _argmax_qwk(stats, [i for i in idx if mins[i] >= tau - TOL]), None
    if rule == 'soft':
        score = [s['qwk'] - lam * float(np.sum(np.maximum(0.0, r0 - s['r']))) for s in stats]
        best = max(score)
        return next(i for i in idx if best - score[i] <= TOL), None
    if rule == 'cert':
        alpha = delta / len(stats)
        lcb = []
        for s in stats:
            if cluster:
                lcb.append([lcb_cluster(s['gx'][e], s['gn'][e], alpha) for e in (0, 1)])
            else:
                lcb.append([lcb_cp(s['x'][e], s['n'][e], alpha) for e in (0, 1)])
        lmin = [min(v) for v in lcb]
        cert = [i for i in idx if lmin[i] >= r0]
        if cert:
            return _argmax_qwk(stats, cert), True
        key = [(lmin[i], stats[i]['qwk']) for i in idx]
        best = max(key)
        return next(i for i in idx if best[0] - key[i][0] <= TOL and best[1] - key[i][1] <= TOL), False
    raise ValueError(rule)


# Rules of the protocol: id -> (rule, pool, cluster)
RULES = {
    'R1_qwk': ('qwk', 'base', False),
    'R2_floor_amae': ('floor_amae', 'base', False),
    'R3_floor_maxmin': ('floor_maxmin', 'base', False),
    'R4_floor_maxmin_aug': ('floor_maxmin', 'aug', False),
    'R5_adaptive': ('adaptive', 'base', False),
    'R6_soft': ('soft', 'base', False),
    'R7_cert_grp': ('cert', 'base', True),
    'R8_cert_cp_aug': ('cert', 'aug', False),
    'R9_ECS': ('cert', 'aug', True),
}
