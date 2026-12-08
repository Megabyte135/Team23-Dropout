import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import SelectFromModel, SelectorMixin
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

FINANCIAL = ["Debtor", "Tuition fees up to date"]
CU = lambda s, k: f"Curricular units {s} sem ({k})"


class StudentFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, drop=()):
        self.drop = drop

    def fit(self, X, y=None):
        self.feature_names_out_ = self.transform(X.head(3)).columns.to_numpy()
        return self

    def transform(self, X):
        X = X.copy()
        e1, e2 = X[CU("1st", "enrolled")], X[CU("2nd", "enrolled")]
        pr1 = np.where(e1 > 0, X[CU("1st", "approved")] / e1.clip(lower=1), 0.0)
        pr2 = np.where(e2 > 0, X[CU("2nd", "approved")] / e2.clip(lower=1), 0.0)
        both = (e1 > 0) & (e2 > 0)
        X["pass_rate_sem1"], X["pass_rate_sem2"] = pr1, pr2
        X["no_units"] = ((e1 == 0) | (e2 == 0)).astype(int)
        X["grade_delta"] = np.where(both, X[CU("2nd", "grade")] - X[CU("1st", "grade")], 0.0)
        X["pass_rate_delta"] = np.where(both, pr2 - pr1, 0.0)
        X["log_age"] = np.log(X["Age at enrollment"].clip(lower=17) - 16)
        X["credited_total"] = X[CU("1st", "credited")] + X[CU("2nd", "credited")]
        X["enrolled_mean"] = (e1 + e2) / 2
        replaced = ["Age at enrollment"] + [CU(s, k) for s in ("1st", "2nd") for k in ("credited", "enrolled", "approved")]
        return X.drop(columns=replaced + list(self.drop))

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


class ProtectedSelectFromModel(SelectorMixin, BaseEstimator):
    def __init__(self, estimator, protected=tuple(FINANCIAL)):
        self.estimator = estimator
        self.protected = protected

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        self.selector_ = SelectFromModel(clone(self.estimator)).fit(X, y)
        self.mask_ = self.selector_.get_support() | X.columns.isin(self.protected)
        return self

    def _get_support_mask(self):
        return self.mask_


class BalancedXGB(XGBClassifier):
    def fit(self, X, y, **kwargs):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y), **kwargs)
