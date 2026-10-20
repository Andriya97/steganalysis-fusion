"""Leakage-conscious SVM training helpers."""
from __future__ import annotations

from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_pipeline() -> Pipeline:
    """Create a scaled RBF SVM pipeline."""
    return Pipeline([("scale", StandardScaler()), ("svc", SVC(kernel="rbf", probability=False))])


def fit_svm(X, y, groups, c_grid, gamma_grid, cv_folds=5, n_jobs=1):
    """Tune an SVM by grouped ROC-AUC CV, keeping covers intact."""
    cv = GroupKFold(n_splits=min(cv_folds, len(set(groups))))
    search = GridSearchCV(make_pipeline(), {"svc__C": c_grid, "svc__gamma": gamma_grid},
                          scoring="roc_auc", cv=cv, n_jobs=n_jobs, refit=True)
    search.fit(X, y, groups=groups)
    return search
