import numpy as np

from steg.fusion import nested_group_oof_svm


def test_nested_group_oof_produces_a_score_for_every_row():
    rng = np.random.default_rng(12)
    groups = np.repeat(np.arange(10), 2)
    y = np.tile([0, 1], 10)
    X = np.column_stack([y + rng.normal(0, .1, 20), rng.normal(size=20)])
    scores = nested_group_oof_svm(X, y, groups, [1], ["scale"], folds=2, n_jobs=1)
    assert scores.shape == y.shape
    assert np.isfinite(scores).all()
