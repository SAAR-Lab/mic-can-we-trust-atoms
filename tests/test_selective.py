import numpy as np
import pandas as pd

from trust118 import selective


def test_risk_coverage_and_scores():
    conf = np.array([0.9, 0.8, 0.7, 0.1])
    fail = np.array([0, 0, 1, 1])
    cov, risk, grisk = selective.risk_coverage(conf, fail)
    assert np.allclose(cov, [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(risk, [0, 0, 1 / 3, 0.5])
    assert np.allclose(grisk, [0, 0, 0.25, 0.5])
    s = selective.selective_scores(conf, fail)
    assert s["auroc"] == 1.0  # failures have the lowest confidences
    assert np.isclose(s["e_aurc"], 0.0) and np.isclose(s["augrc"], s["augrc_oracle"])


def test_ties_are_broken_by_image_id():
    conf = np.array([0.5, 0.5])
    fail = np.array([1, 0])
    _, risk_a, _ = selective.risk_coverage(conf, fail, ids=np.array(["a", "b"]))
    _, risk_b, _ = selective.risk_coverage(conf, fail, ids=np.array(["b", "a"]))
    assert risk_a[0] == 1 and risk_b[0] == 0


def test_hb_pvalue_monotone():
    p = [selective.hb_pvalue(m, 200, 0.05) for m in (0.0, 0.01, 0.03, 0.05)]
    assert p[0] < p[1] < p[2] <= p[3] == 1.0


def _scenes(rng, n_scenes, per=12):
    """Scene difficulty drives both the failures and a noisy confidence."""
    d = rng.uniform(0, 1, n_scenes)
    g = np.repeat(np.arange(n_scenes), per)
    diff = d[g] + rng.normal(0, 0.1, len(g))
    fail = (rng.uniform(0, 1, len(g)) < np.clip(diff - 0.5, 0, 1)).astype(float)
    conf = np.clip(1 - diff + rng.normal(0, 0.1, len(g)), 0, 1)
    return conf, fail, g


def test_ltt_controls_risk_on_new_scenes():
    rng = np.random.default_rng(0)
    violations, certified = 0, 0
    for _ in range(40):
        conf, fail, g = _scenes(rng, 150)
        res = selective.ltt_threshold(conf, fail, g, alpha=0.1, delta=0.1)
        if res["threshold"] is None:
            continue
        certified += 1
        c2, f2, _ = _scenes(rng, 3000)
        acc = c2 >= res["threshold"]
        violations += f2[acc].mean() > 0.1
    assert certified > 20
    assert violations / certified <= 0.1


def test_official_points_columns():
    df = pd.DataFrame(dict(image_id=list("abcd"), f1=[1, 0.9, 0.5, 0.95], tp=[10, 9, 5, 9],
                           fp=[0, 1, 5, 0], fn=[0, 1, 5, 1], matched_distance_sum_px=[1, 1, 1, 1],
                           conf=[0.9, 0.8, 0.1, 0.7]))
    t = selective.official_points(df, "conf")
    assert list(t.accepted_failure_rate) == [0, 0, 0, 0.25]
