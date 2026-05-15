from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, PolynomialFeatures, StandardScaler


class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.quantile(X, self.lower, axis=0)
        self.upper_bounds_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_bounds_, self.upper_bounds_)


class AdaptiveSelectKBest(BaseEstimator, TransformerMixin):
    def __init__(self, k: int = 40):
        self.k = k

    def fit(self, X, y):
        actual_k = min(int(self.k), int(X.shape[1]))
        self.selector_ = SelectKBest(score_func=f_classif, k=actual_k)
        self.selector_.fit(X, y)
        return self

    def transform(self, X):
        return self.selector_.transform(X)

    def get_support(self):
        return self.selector_.get_support()


class DatasetAwareFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, sequence_layout: bool, n_channels: int = 1, timesteps: int | None = None):
        self.sequence_layout = sequence_layout
        self.n_channels = n_channels
        self.timesteps = timesteps

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.input_dim_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if not self.sequence_layout:
            return np.hstack([X, np.square(X)])

        n_samples, n_features = X.shape
        n_channels = max(1, int(self.n_channels))
        timesteps = int(self.timesteps or max(1, n_features // n_channels))
        usable = min(n_features, n_channels * timesteps)

        X = X[:, :usable]
        if usable % n_channels != 0:
            n_channels = 1
        timesteps = X.shape[1] // n_channels
        X = X.reshape(n_samples, n_channels, timesteps)

        mean = X.mean(axis=2)
        std = X.std(axis=2)
        minimum = X.min(axis=2)
        maximum = X.max(axis=2)
        amplitude = np.ptp(X, axis=2)
        energy = np.square(X).mean(axis=2)
        line_length = np.abs(np.diff(X, axis=2)).sum(axis=2) / max(1, timesteps - 1)
        zero_crossings = (X[:, :, 1:] * X[:, :, :-1] < 0).mean(axis=2)

        features = np.concatenate(
            [mean, std, minimum, maximum, amplitude, energy, line_length, zero_crossings],
            axis=1
        )
        return features


def make_preprocessor(bundle, pipeline_name: str) -> Pipeline:
    if pipeline_name == "pipeline_a":
        k_value = max(10, min(40, bundle.X.shape[1] // 2))
        return Pipeline(
            steps=[
                ("normalize", Normalizer(norm="l2")),
                ("denoise", QuantileClipper(lower=0.02, upper=0.98)),
                ("select", AdaptiveSelectKBest(k=k_value))
            ]
        )

    if pipeline_name == "pipeline_b":
        return Pipeline(
            steps=[
                (
                    "extract",
                    DatasetAwareFeatureExtractor(
                        sequence_layout=bundle.sequence_layout,
                        n_channels=bundle.n_channels,
                        timesteps=bundle.timesteps
                    )
                ),
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=0.95, svd_solver="full"))
            ]
        )

    raise ValueError(f"Unsupported pipeline name: {pipeline_name}")


def make_underfit_preprocessor(bundle) -> Pipeline:
    return Pipeline(
        steps=[
            ("normalize", Normalizer(norm="l2")),
            ("select", AdaptiveSelectKBest(k=min(8, bundle.X.shape[1])))
        ]
    )


def make_overfit_preprocessor(bundle) -> Pipeline:
    k_value = min(24, max(12, bundle.X.shape[1] // 4))
    return Pipeline(
        steps=[
            ("select", AdaptiveSelectKBest(k=k_value)),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler())
        ]
    )
