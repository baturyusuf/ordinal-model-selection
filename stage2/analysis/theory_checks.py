"""Stage 2: numerical checks of the weighting/prior-correction results (Proposition 4 of the paper and the
remark after it that the proportional-odds model is not closed under a change of priors, called Lemma 1 here).

1. Lemma 1 (PO not closed under prior shift). For a proportional-odds model with linear predictor t,
   the prior-shifted posterior q_c(t) ~ m_c eta_c(t) has cumulative logits whose difference
   D(t) = logit Q(<=0 | t) - logit Q(<=K-2 | t) must be constant if q is again PO. We evaluate D(t)
   numerically, compare its limits with the closed forms D_+ and D_-, and check for K = 3 that
   D_+ = D_- exactly when m_0 = m_2.
2. Population (infinite-sample) fits by Gauss-Hermite quadrature: correctly specified PO and
   multinomial-logit (MNL) data with one covariate; unweighted and balanced-weighted maximum
   likelihood within the same family. Prior correction of the unweighted fit (PC) is compared with
   the weighted fit (W): decision disagreement and endpoint/rarest recall. For MNL, W must equal PC
   (Proposition 4); for PO, it need not (Lemma 1). Also a grid search for PO configurations in which
   W lowers the recall of the rarest category relative to the unweighted fit (counterexample search).

Usage: python theory_checks.py <output dir>
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261207)
res = {}


# ------------------------------------------------------------------ 1. Lemma 1
def po_probs(t, theta):
    cum = expit(theta[None, :] - t[:, None])                       # P(Y <= j), j = 0..K-2
    cum = np.hstack([np.zeros((len(t), 1)), cum, np.ones((len(t), 1))])
    return np.diff(cum, axis=1)


def po_probs_stable(t, theta):
    """Class probabilities without cancellation in the tails: lower-tail form where P(Y <= j) is small,
    upper-tail form (P(Y > j) = expit(t - theta_j)) where it is large."""
    k = len(theta) + 1
    lo = np.hstack([np.zeros((len(t), 1)), expit(theta[None, :] - t[:, None]), np.ones((len(t), 1))])
    up = np.hstack([np.ones((len(t), 1)), expit(t[:, None] - theta[None, :]), np.zeros((len(t), 1))])
    p_lo = np.diff(lo, axis=1)
    p_up = -np.diff(up, axis=1)
    edges = np.concatenate([[-np.inf], theta, [np.inf]])
    mid = np.array([(edges[c] + edges[c + 1]) / 2 if np.isfinite(edges[c] + edges[c + 1]) else
                    (edges[c + 1] if np.isfinite(edges[c + 1]) else edges[c]) for c in range(k)])
    return np.where(t[:, None] < mid[None, :], p_up, p_lo)


def D_numeric(t, theta, m):
    u = po_probs_stable(t, theta) * m          # unnormalized prior-shifted probabilities
    lo = np.log(u[:, 0]) - np.log(u[:, 1:].sum(axis=1))
    hi = np.log(u[:, :-1].sum(axis=1)) - np.log(u[:, -1])
    return lo - hi


def D_limits(theta, m):
    k = len(theta) + 1
    e = np.exp(theta)
    delta = np.diff(np.concatenate([[0.0], e]))                     # Delta_c, c = 0..K-2
    dplus = np.log(m[0]) + theta[0] - np.log(np.sum(m[:k - 1] * delta))
    ei = np.concatenate([np.exp(-theta), [0.0]])                    # e^{-theta_c}, theta_{K-1} = inf
    gamma = np.concatenate([[np.nan], ei[:-1] - ei[1:]])            # Gamma_c, c = 1..K-1
    dminus = np.log(m[-1]) + np.log(gamma[-1]) - np.log(np.sum(m[1:] * gamma[1:]))
    return dplus, dminus


lemma = {'cases': 0, 'limit_mismatch_max': 0.0, 'k3_equal_end_m': [], 'k3_unequal_end_m': [], 'nonconstant_when_limits_differ': 0,
         'limits_differ': 0}
for _ in range(2000):
    k = int(rng.integers(3, 7))
    theta = np.sort(rng.normal(0, 1.5, k - 1)) + np.arange(k - 1) * 0.3
    m = np.exp(rng.normal(0, 1, k))
    if k == 3 and rng.random() < 0.5:
        m[2] = m[0]
    t_hi, t_lo = np.array([25.0]) + theta.max(), np.array([-25.0]) + theta.min()
    dp, dm = D_limits(theta, m)
    lemma['limit_mismatch_max'] = max(lemma['limit_mismatch_max'], abs(D_numeric(t_hi, theta, m)[0] - dp),
                                      abs(D_numeric(t_lo, theta, m)[0] - dm))
    grid = np.linspace(-15, 15, 301)
    dv = D_numeric(grid, theta, m)
    if abs(dp - dm) > 1e-6:
        lemma['limits_differ'] += 1
        lemma['nonconstant_when_limits_differ'] += int(dv.max() - dv.min() > 1e-6)
    if k == 3:
        key = 'k3_equal_end_m' if m[2] == m[0] else 'k3_unequal_end_m'
        lemma[key].append(abs(dp - dm))
    lemma['cases'] += 1
# K = 3 with m_0 = m_2 but m_1 different: limits agree, but is D constant (would q be PO)?
k3_eq_nonconst = []
for _ in range(200):
    theta = np.sort(rng.normal(0, 1.5, 2)) + np.array([0, 0.3])
    m0 = np.exp(rng.normal())
    m = np.array([m0, np.exp(rng.normal()), m0])
    dv = D_numeric(np.linspace(-15, 15, 301), theta, m)
    k3_eq_nonconst.append(float(dv.max() - dv.min()))
lemma['k3_equal_end_m_D_range_min'] = float(min(k3_eq_nonconst))
lemma['k3_equal_end_m_D_range_median'] = float(np.median(k3_eq_nonconst))
lemma['k3_equal_end_m_max_gap'] = float(max(lemma.pop('k3_equal_end_m')))
lemma['k3_unequal_end_m_min_gap'] = float(min(lemma.pop('k3_unequal_end_m')))
res['lemma1'] = lemma


# ------------------------------------------------------------------ 2. population fits
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(161)                # nodes for N(0, 1)
GH_W = GH_W / GH_W.sum()


def fit_po(x, wts, k, start=None):
    """Weighted ML for P(Y <= j | x) = expit(theta_j - beta x); wts[i, c] = weight of (x_i, c)."""
    def unpack(par):
        theta = np.cumsum(np.concatenate([[par[0]], np.exp(par[1:k - 1])]))
        return theta, par[k - 1]

    def nll(par):
        theta, beta = unpack(par)
        p = np.clip(po_probs(beta * x, theta), 1e-300, None)
        return -np.sum(wts * np.log(p))
    par0 = start if start is not None else np.concatenate([[-1.0], np.zeros(k - 2), [0.5]])
    r = minimize(nll, par0, method='L-BFGS-B', options={'maxiter': 5000, 'ftol': 1e-14, 'gtol': 1e-10})
    return unpack(r.x), r


def mnl_probs(x, alpha, beta):
    s = alpha[None, :] + x[:, None] * beta[None, :]
    return np.exp(s - logsumexp(s, axis=1, keepdims=True))


def fit_mnl(x, wts, k):
    def nll(par):
        alpha = np.concatenate([[0.0], par[:k - 1]])
        beta = np.concatenate([[0.0], par[k - 1:]])
        return -np.sum(wts * np.log(np.clip(mnl_probs(x, alpha, beta), 1e-300, None)))
    r = minimize(nll, np.zeros(2 * (k - 1)), method='L-BFGS-B', options={'maxiter': 5000, 'ftol': 1e-14, 'gtol': 1e-10})
    return np.concatenate([[0.0], r.x[:k - 1]]), np.concatenate([[0.0], r.x[k - 1:]]), r


def recalls(eta, prob, gw):
    """Population recall of each class for argmax decisions of prob, under true eta, quadrature weights gw."""
    pred = prob.argmax(axis=1)
    k = eta.shape[1]
    pi = (eta * gw[:, None]).sum(axis=0)
    return np.array([np.sum(gw * eta[:, c] * (pred == c)) / pi[c] for c in range(k)]), pi, pred


def compare(eta, fam_fit, k, gw, x):
    pi = (eta * gw[:, None]).sum(axis=0)
    w = 1.0 / (k * pi)
    p_u = fam_fit(x, gw[:, None] * eta, k)
    p_w = fam_fit(x, gw[:, None] * eta * w[None, :], k)
    p_pc = p_u * w[None, :]
    p_pc /= p_pc.sum(axis=1, keepdims=True)
    r_u, _, pred_u = recalls(eta, p_u, gw)
    r_w, _, pred_w = recalls(eta, p_w, gw)
    r_pc, _, pred_pc = recalls(eta, p_pc, gw)
    rarest = int(np.argmin(pi))
    return {'pi': pi.round(4).tolist(), 'rarest': rarest,
            'disagree_W_PC': float(np.sum(gw * (pred_w != pred_pc))),
            'recall_U': r_u.round(4).tolist(), 'recall_PC': r_pc.round(4).tolist(), 'recall_W': r_w.round(4).tolist(),
            'rarest_dW': float(r_w[rarest] - r_u[rarest]), 'rarest_dPC': float(r_pc[rarest] - r_u[rarest]),
            'endpoint_sign_mismatch': [bool(np.sign(round(r_w[e] - r_u[e], 9)) != np.sign(round(r_pc[e] - r_u[e], 9)))
                                       for e in (0, k - 1)]}


def po_family(x, wts, k):
    (theta, beta), _ = fit_po(x, wts, k)
    return po_probs(beta * x, theta)


def mnl_family(x, wts, k):
    a, b, _ = fit_mnl(x, wts, k)
    return mnl_probs(x, a, b)


# (a) MNL data, MNL fits: W must equal PC
mnl_cases = []
for _ in range(25):
    k = int(rng.integers(3, 6))
    alpha = np.concatenate([[0.0], rng.normal(0, 1.5, k - 1)])
    beta = np.concatenate([[0.0], np.sort(rng.normal(0, 1.5, k - 1))])
    eta = mnl_probs(GH_X, alpha, beta)
    mnl_cases.append(compare(eta, mnl_family, k, GH_W, GH_X))
res['mnl_population'] = {'cases': len(mnl_cases),
                         'max_disagree_W_PC': max(c['disagree_W_PC'] for c in mnl_cases),
                         'rarest_dW_min': min(c['rarest_dW'] for c in mnl_cases)}

# (b) PO data, PO fits: grid search over thresholds and signal
po_cases = []
for k in (3, 4, 5):
    for beta in (0.5, 1.0, 2.0, 4.0):
        for shape in range(12):
            theta = np.sort(rng.normal(0, 2.0, k - 1))
            if np.min(np.diff(theta)) < 0.2:
                theta = theta + np.arange(k - 1) * 0.2
            eta = po_probs(beta * GH_X, theta)
            c = compare(eta, po_family, k, GH_W, GH_X)
            c.update({'k': k, 'beta': beta, 'theta': theta.round(3).tolist()})
            po_cases.append(c)
dis = np.array([c['disagree_W_PC'] for c in po_cases])
res['po_population'] = {
    'cases': len(po_cases), 'median_disagree_W_PC': float(np.median(dis)), 'max_disagree_W_PC': float(dis.max()),
    'cases_W_lowers_rarest': [c for c in po_cases if c['rarest_dW'] < -1e-6],
    'cases_endpoint_sign_mismatch': int(sum(any(c['endpoint_sign_mismatch']) for c in po_cases)),
    'examples_endpoint_sign_mismatch': [c for c in po_cases if any(c['endpoint_sign_mismatch'])],
    'cases_PC_lowers_rarest': int(sum(c['rarest_dPC'] < -1e-9 for c in po_cases)),
}

# (c) Misspecified: MNL data, PO fits (both arms misspecified)
mis_cases = []
for k in (3, 4, 5):
    for _ in range(16):
        alpha = np.concatenate([[0.0], rng.normal(0, 1.5, k - 1)])
        beta = np.concatenate([[0.0], rng.normal(0, 1.5, k - 1)])      # non-monotone slopes: not PO
        eta = mnl_probs(GH_X, alpha, beta)
        c = compare(eta, po_family, k, GH_W, GH_X)
        c.update({'k': k})
        mis_cases.append(c)
res['misspecified_population'] = {
    'cases': len(mis_cases),
    'median_disagree_W_PC': float(np.median([c['disagree_W_PC'] for c in mis_cases])),
    'cases_W_lowers_rarest': [c for c in mis_cases if c['rarest_dW'] < -1e-6],
    'cases_PC_lowers_rarest': int(sum(c['rarest_dPC'] < -1e-9 for c in mis_cases)),
    'cases_endpoint_sign_mismatch': int(sum(any(c['endpoint_sign_mismatch']) for c in mis_cases)),
}
# (d) Wider random search for a population counterexample (weighting lowers the rarest recall):
# PO data, ordered-slope MNL data (ordinal but not PO) and unordered MNL data, all fitted by PO.
search = {'po': [], 'mnl_ordered': [], 'mnl_random': []}
for i in range(600):
    k = int(rng.integers(3, 7))
    kind = ('po', 'mnl_ordered', 'mnl_random')[i % 3]
    if kind == 'po':
        theta = np.sort(rng.normal(0, 2.5, k - 1)) + np.arange(k - 1) * 0.1
        eta = po_probs(rng.uniform(0.2, 5.0) * GH_X, theta)
    else:
        alpha = np.concatenate([[0.0], rng.normal(0, 2.0, k - 1)])
        slopes = rng.normal(0, 1.5, k - 1)
        beta = np.concatenate([[0.0], np.sort(slopes) if kind == 'mnl_ordered' else slopes])
        eta = mnl_probs(GH_X, alpha, beta)
    if eta.mean(axis=0).min() < 0.01:
        continue
    c = compare(eta, po_family, k, GH_W, GH_X)
    c['k'] = k
    search[kind].append(c)
res['random_search'] = {kind: {'cases': len(v), 'min_rarest_dW': float(min(c['rarest_dW'] for c in v)),
                               'cases_W_lowers_rarest': [c for c in v if c['rarest_dW'] < -1e-6],
                               'endpoint_sign_mismatch': int(sum(any(c['endpoint_sign_mismatch']) for c in v)),
                               'median_disagree_W_PC': float(np.median([c['disagree_W_PC'] for c in v])),
                               'min_rarest_dPC': float(min(c['rarest_dPC'] for c in v))}
                        for kind, v in search.items()}
(OUT / 'theory_checks.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8')
short = {k: ({kk: (vv if not isinstance(vv, list) else f'{len(vv)} cases') for kk, vv in v.items()} if isinstance(v, dict) else v)
         for k, v in res.items()}
print(json.dumps(short, indent=1))
