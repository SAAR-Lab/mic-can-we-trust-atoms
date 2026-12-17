"""Selective prediction: risk-coverage metrics and an acceptance rule with a guarantee.

Metrics (all computed from an image score `conf`, larger = more reliable, and a binary `fail`):
* selective risk at coverage c: failure rate among the accepted images;
* AURC: mean selective risk over all coverages; E-AURC: AURC minus the oracle AURC;
* AUGRC (Traub et al., NeurIPS 2024): mean *generalised* risk, i.e. the fraction of all images
  that are accepted failures; it weights low-coverage noise less than AURC and reads as the
  average risk of an undetected failure;
* AUROC of failure detection.

Acceptance rule: Learn-then-Test (Angelopoulos et al. 2021) with Waudby-Smith-Ramdas betting
p-values (Bates et al. 2021) computed on *scene-level* losses, so correlated noise variants of one scene
count once. For a threshold lambda the null hypothesis is "P(fail | accepted) > alpha"; using
the per-image term t = accepted * (fail - alpha), which lies in [-alpha, 1 - alpha], the null is
E[t] > 0. Scene means of t + alpha lie in [0, 1]; their mean is tested against alpha. A
Bonferroni correction over a fixed, data-independent grid of thresholds controls the
family-wise error, so the selected threshold keeps the accepted failure rate <= alpha with
probability >= 1 - delta, for new scenes exchangeable with the calibration scenes. The
guarantee does not transfer to a shifted domain (experimental images).
"""

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import binom

from . import config

LAMBDA_GRID = np.round(np.concatenate([np.arange(0.50, 0.95, 0.05), np.arange(0.95, 1.0, 0.01)]), 3)


def _order(conf, ids=None):
    conf = np.asarray(conf, float)
    keys = (np.arange(len(conf)) if ids is None else np.asarray(ids)).astype(str)
    return np.lexsort((keys, -conf))  # decreasing confidence, id breaks ties (official rule)


def risk_coverage(conf, fail, ids=None):
    """Coverage, selective risk and generalised risk along the confidence ranking."""
    fail = np.asarray(fail, float)
    o = _order(conf, ids)
    n = len(o)
    k = np.arange(1, n + 1)
    cum = np.cumsum(fail[o])
    return k / n, cum / k, cum / n


def selective_scores(conf, fail, ids=None):
    """AURC, E-AURC, AUGRC (with oracle values) and failure-detection AUROC."""
    from sklearn.metrics import roc_auc_score
    fail = np.asarray(fail, float)
    _, risk, grisk = risk_coverage(conf, fail, ids)
    _, orisk, ogrisk = risk_coverage(-fail, fail)
    aurc, oracle = float(risk.mean()), float(orisk.mean())
    auroc = (float(roc_auc_score(fail, -np.asarray(conf, float)))
             if 0 < fail.sum() < len(fail) else float("nan"))
    return dict(n=len(fail), failure_rate=float(fail.mean()), aurc=aurc, aurc_oracle=oracle,
                e_aurc=aurc - oracle, augrc=float(grisk.mean()), augrc_oracle=float(ogrisk.mean()),
                auroc=auroc)


def official_points(df, conf_col, fail_f1=None):
    """The starter's selective curve (approx. 25/50/75/100 % coverage) for one image table.

    df needs image_id, f1, tp, fp, fn, matched_distance_sum_px and the confidence column."""
    from atoms_challenge.metrics import selective_curve
    fail_f1 = config.FAIL_F1 if fail_f1 is None else fail_f1
    rows = df.assign(image_confidence=df[conf_col].astype(float))[
        ["image_id", "image_confidence", "f1", "tp", "fp", "fn", "matched_distance_sum_px"]
    ].to_dict("records")
    cols = ["requested_coverage", "coverage", "accepted_images", "accepted_failure_rate",
            "reliable_yield", "f1", "mean_error_px"]
    return pd.DataFrame(selective_curve(rows, minimum_f1=fail_f1))[cols]


def hb_pvalue(mean_hat, n, alpha):
    """Hoeffding-Bentkus p-value for H0: E[Z] >= alpha, Z in [0, 1], n i.i.d. samples."""
    if mean_hat >= alpha:
        return 1.0
    a = max(mean_hat, 1e-12)
    h1 = a * np.log(a / alpha) + (1 - a) * np.log((1 - a) / (1 - alpha))
    hoeffding = np.exp(-n * h1)
    bentkus = np.e * binom.cdf(np.ceil(n * mean_hat), n, alpha)
    return float(min(hoeffding, bentkus, 1.0))


def wsr_pvalue(z, alpha, delta, seed=0):
    """Waudby-Smith-Ramdas betting p-value for H0: E[Z] >= alpha, Z in [0, 1].

    A bettor stakes lambda_t (predictable, variance-adaptive) on alpha - Z_t; under H0 the
    capital is a non-negative supermartingale, so 1 / max capital is a valid p-value (Ville).
    Unlike Hoeffding-Bentkus it adapts to the variance of Z, which matters here: scene-level
    losses are concentrated far below their [0, 1] range."""
    z = np.asarray(z, float)
    z = z[np.random.default_rng(seed).permutation(len(z))]  # fixed, data-independent order
    n = len(z)
    t = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(z)) / (t + 1)
    var = (0.25 + np.cumsum((z - mu) ** 2)) / (t + 1)

    var_prev = np.concatenate([[0.25], var[:-1]])
    lam = np.minimum(np.sqrt(2 * np.log(1 / delta) / (n * var_prev)), 0.75 / (1 - alpha))
    capital = np.cumprod(1 + lam * (alpha - z))
    return float(min(1.0, 1.0 / max(capital.max(), 1e-300)))


def ltt_threshold(conf, fail, groups, alpha=None, delta=None, grid=LAMBDA_GRID):
    """Smallest grid threshold certified to keep P(fail | accepted) <= alpha w.p. >= 1 - delta.

    Returns a dict with the threshold (None if no threshold can be certified), the per-threshold
    table (empirical risk, coverage, p-value) and the Bonferroni level used."""
    alpha = config.RISK_TARGET if alpha is None else alpha
    delta = config.RISK_DELTA if delta is None else delta
    conf, fail = np.asarray(conf, float), np.asarray(fail, float)
    groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    rows = []
    for lam in grid:
        acc = conf >= lam
        t = acc * (fail - alpha)
        z = np.bincount(inv, weights=t) / counts + alpha  # scene means, in [0, 1]
        rows.append(dict(threshold=float(lam), coverage=float(acc.mean()),
                         risk=float(fail[acc].mean()) if acc.any() else 0.0,
                         p_value=wsr_pvalue(z, alpha, delta / len(grid))))
    table = pd.DataFrame(rows)
    level = delta / len(grid)
    ok = table[table.p_value <= level]
    lam = float(ok.threshold.min()) if len(ok) else None
    return dict(threshold=lam, table=table, level=level, n_groups=len(ug), alpha=alpha,
                delta=delta)


def clopper_pearson_rule(conf, fail, alpha=None, delta=None, grid=10):
    """Image-level selective-guaranteed-risk rule (Geifman and El-Yaniv 2017), for reference.

    It assumes independent images, which correlated variants of one scene are not; the result is
    reported as indicative only, next to the scene-level Learn-then-Test rule."""
    alpha = config.RISK_TARGET if alpha is None else alpha
    delta = config.RISK_DELTA if delta is None else delta
    conf, fail = np.asarray(conf), np.asarray(fail)
    o = np.argsort(-conf, kind="stable")
    c, f = conf[o], fail[o]
    best = None
    for q in np.linspace(1.0 / grid, 1.0, grid):
        z = max(1, int(np.floor(q * len(c))))
        k = int(f[:z].sum())
        bound = float(beta_dist.ppf(1 - delta / grid, k + 1, z - k)) if k < z else 1.0
        if bound <= alpha:
            best = dict(threshold=float(c[z - 1]), bound=bound, coverage=z / len(c))
    return best
