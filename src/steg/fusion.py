"""Stacked and rule-based fusion detectors."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def out_of_fold_scores(estimator, X, y, groups, folds=5) -> np.ndarray:
    """Create group-disjoint out-of-fold decision scores."""
    cv = GroupKFold(n_splits=min(folds, len(np.unique(groups))))
    return cross_val_predict(estimator, X, y, groups=groups, cv=cv, method="decision_function", n_jobs=1)


def nested_group_oof_svm(X, y, groups, c_grid, gamma_grid, folds=5, n_jobs=1) -> np.ndarray:
    """Generate OOF scores with hyperparameters selected inside each outer fold."""
    from .svm_model import make_pipeline
    X = np.asarray(X); y = np.asarray(y); groups = np.asarray(groups)
    outer = GroupKFold(n_splits=min(folds, len(np.unique(groups))))
    output = np.full(len(y), np.nan, dtype=float)
    for train, holdout in outer.split(X, y, groups):
        inner = GroupKFold(n_splits=min(folds, len(np.unique(groups[train]))))
        search = GridSearchCV(make_pipeline(), {"svc__C": c_grid, "svc__gamma": gamma_grid},
                              scoring="roc_auc", cv=inner, n_jobs=n_jobs, refit=True)
        search.fit(X[train], y[train], groups=groups[train])
        output[holdout] = search.best_estimator_.decision_function(X[holdout])
    if not np.isfinite(output).all():
        raise RuntimeError("Nested group OOF score generation left missing values")
    return output


def make_meta(kind: str = "logreg"):
    """Create a standardized logistic or gradient boosting meta-learner."""
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
    if kind == "gboost":
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(f"Unknown meta learner: {kind}")


def rule_scores(scores: np.ndarray) -> dict[str, np.ndarray]:
    """Return mean, max, and majority-vote score baselines from detector scores."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 2:
        raise ValueError("scores must have shape [images, detectors]")
    means, stds = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
    z = (values - means) / np.maximum(stds, 1e-12)
    return {"fusion_mean": np.nanmean(z, axis=1), "fusion_max": np.nanmax(z, axis=1),
            "fusion_majority": np.sum(z > 0, axis=1)}
