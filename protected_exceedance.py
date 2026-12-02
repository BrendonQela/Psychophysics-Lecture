"""Random-effects Bayesian model selection (Stephan et al. 2009) with protected
exceedance probabilities (Rigoux et al. 2014), for each pair of models.

`data` is a DataFrame with one row per trial and the columns
observer (0..n-1), reference, comparison and resp (0/1).
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp, digamma, gammaln

model_names = ["Weber", "no noise", "free sigma"]


def log_prior_weights(x, dist):  # log prior mass of each grid point
    return dist.logpdf(x) + np.log(x[1] - x[0])


def log_evidence(data):
    """L[n, k] = log evidence of model k for observer n: likelihood x prior, summed over a grid."""
    n_observers = data.observer.nunique()
    b = np.linspace(-0.25, 0.3, 441)
    w = np.linspace(0.02, 0.6, 300)
    lam = np.linspace(0.0005, 0.35, 120)

    lp_b = log_prior_weights(b, stats.norm(0, 0.1))
    lp_w = log_prior_weights(w, stats.lognorm(0.5, scale=0.1))
    lp_lam = log_prior_weights(lam, stats.beta(1, 19))

    L = np.zeros((n_observers, 3))
    for n in range(n_observers):
        d = data[data.observer == n].groupby(["reference", "comparison"]).resp.agg(["sum", "count"]).reset_index()
        ref, comp, yes, tot = d.reference.values, d.comparison.values, d["sum"].values, d["count"].values
        diff = comp - ref * (1 + b[:, None])                             # bias x condition
        phi = stats.norm.cdf(diff[:, None, :] / (w[:, None] * ref))      # bias x weber x condition
        step = (diff > 0).astype(float)                                  # bias x condition
        ll1 = np.zeros((len(b), len(w), len(lam)))
        ll2 = np.zeros((len(b), len(lam)))
        ll3 = np.zeros((len(b), len(lam)))
        per_ref = {r: np.zeros_like(ll1) for r in np.unique(ref)}
        for i, l in enumerate(lam):
            p = l / 2 + (1 - l) * phi
            ll = yes * np.log(p) + (tot - yes) * np.log1p(-p)            # bias x weber x condition
            ll1[:, :, i] = ll.sum(axis=2)
            for r in per_ref:
                per_ref[r][:, :, i] = ll[:, :, ref == r].sum(axis=2)
            q = l / 2 + (1 - l) * step
            ll2[:, i] = (yes * np.log(q) + (tot - yes) * np.log1p(-q)).sum(axis=1)
        # model 3: given bias and lapse, the four weber fractions are independent, so integrate one at a time
        for r in per_ref:
            ll3 += logsumexp(per_ref[r] + lp_w[None, :, None], axis=1)
        L[n, 0] = logsumexp(ll1 + lp_b[:, None, None] + lp_w[None, :, None] + lp_lam[None, None, :])
        L[n, 1] = logsumexp(ll2 + lp_b[:, None] + lp_lam)
        L[n, 2] = logsumexp(ll3 + lp_b[:, None] + lp_lam)
    return L


def bms_two_models(L2):
    alpha0 = np.ones(2)  # flat prior on the model frequencies, Beta(1, 1)
    alpha = alpha0.copy()
    # the updates of Stephan et al. (2009), repeated until alpha stops changing
    for it in range(1000):
        log_u = L2 + digamma(alpha) - digamma(alpha.sum())
        g = np.exp(log_u - log_u.max(axis=1, keepdims=True))  # subtract the row max before exp, so it cannot overflow
        g = g / g.sum(axis=1, keepdims=True)       # P(observer n uses model k)
        alpha_old = alpha
        alpha = alpha0 + g.sum(axis=0)
        if np.max(np.abs(alpha - alpha_old)) < 1e-8:
            break
    xp1 = 1 - stats.beta.cdf(0.5, alpha[0], alpha[1])   # eq. 17: p(r_1 > 0.5)
    xp = np.array([xp1, 1 - xp1])
    # KL divergence between Beta(alpha) and the Beta(1, 1) prior
    kl = (gammaln(alpha.sum()) - gammaln(alpha).sum() - gammaln(alpha0.sum()) + gammaln(alpha0).sum()
          + np.sum((alpha - alpha0) * (digamma(alpha) - digamma(alpha.sum()))))
    F1 = np.sum(g * (L2 + digamma(alpha) - digamma(alpha.sum()))) - np.sum(g * np.log(g + 1e-300)) - kl  # free energy (approximate log evidence): the model frequencies differ
    F0 = np.sum(logsumexp(L2 - np.log(2), axis=1))  # log evidence of the null: both models equally frequent
    bor = 1 / (1 + np.exp(F1 - F0))                # Bayesian omnibus risk
    pxp = xp * (1 - bor) + bor / 2  # protected exceedance probability: XP pulled toward 1/2 by the BOR
    return alpha / alpha.sum(), xp, bor, pxp


def bms_table(L):
    pairs = [(0, 1), (0, 2), (1, 2)]
    rows = []
    for a, b in pairs:
        freq, xp, bor, pxp = bms_two_models(L[:, [a, b]])
        rows.append({"model A": model_names[a], "model B": model_names[b], "frequency A": freq[0],
                     "XP A": xp[0], "BOR": bor, "PXP A": pxp[0], "PXP B": pxp[1]})
    return pd.DataFrame(rows)


# usage:
# L = log_evidence(data)
# pd.DataFrame(L, columns=model_names).round(1)
# bms_table(L).round(3)
