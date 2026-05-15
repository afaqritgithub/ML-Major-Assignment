from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def resample_training_data(X, y, strategy: str, random_state: int):
    if strategy in {"none", "class_weight"}:
        return X, y

    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        return X, y
    if counts[0] == counts[1]:
        return X, y

    minority_class = classes[np.argmin(counts)]
    majority_class = classes[np.argmax(counts)]
    minority_idx = np.flatnonzero(y == minority_class)
    majority_idx = np.flatnonzero(y == majority_class)

    if len(minority_idx) == 0 or len(majority_idx) == 0:
        return X, y

    if strategy == "random_oversample":
        extra = rng.choice(minority_idx, size=len(majority_idx) - len(minority_idx), replace=True)
        combined = np.concatenate([majority_idx, minority_idx, extra])
        rng.shuffle(combined)
        return X[combined], y[combined]

    if strategy == "random_undersample":
        kept_majority = rng.choice(majority_idx, size=len(minority_idx), replace=False)
        combined = np.concatenate([kept_majority, minority_idx])
        rng.shuffle(combined)
        return X[combined], y[combined]

    if strategy == "smote":
        return _smote_resample(
            X=X,
            y=y,
            minority_class=minority_class,
            majority_size=len(majority_idx),
            minority_idx=minority_idx,
            random_state=random_state
        )

    raise ValueError(f"Unsupported imbalance strategy: {strategy}")


def _smote_resample(X, y, minority_class, majority_size: int, minority_idx, random_state: int):
    if len(minority_idx) < 2:
        return X, y

    rng = np.random.default_rng(random_state)
    minority_samples = X[minority_idx]
    needed = majority_size - len(minority_idx)
    if needed <= 0:
        return X, y

    neighbor_count = min(5, len(minority_idx) - 1)
    knn = NearestNeighbors(n_neighbors=neighbor_count + 1)
    knn.fit(minority_samples)
    neighbor_ids = knn.kneighbors(minority_samples, return_distance=False)[:, 1:]

    synthetic_rows = []
    for _ in range(needed):
        base_id = int(rng.integers(0, len(minority_samples)))
        base = minority_samples[base_id]
        neighbor_pool = neighbor_ids[base_id]
        neighbor = minority_samples[int(rng.choice(neighbor_pool))]
        gap = rng.random()
        synthetic_rows.append(base + gap * (neighbor - base))

    X_syn = np.vstack(synthetic_rows)
    y_syn = np.full(len(synthetic_rows), minority_class, dtype=y.dtype)
    X_out = np.vstack([X, X_syn])
    y_out = np.concatenate([y, y_syn])
    return X_out, y_out
