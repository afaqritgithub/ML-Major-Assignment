from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


@dataclass
class DatasetBundle:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    feature_type: str
    source_url: str
    notes: str
    sequence_layout: bool
    n_channels: int
    timesteps: int
    metadata: dict[str, Any]


def load_dataset_catalog(config_path: str | Path) -> list[dict[str, Any]]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return raw["datasets"]


def demo_dataset_catalog() -> list[dict[str, Any]]:
    return [
        {
            "name": "demo_esr",
            "kind": "synthetic",
            "n_samples": 2400,
            "n_features": 178,
            "class_sep": 0.85,
            "weights": [0.8, 0.2],
            "feature_type": "windowed_time_series",
            "sequence_layout": True,
            "n_channels": 1,
            "timesteps": 178,
            "source_url": "synthetic://demo_esr",
            "notes": "Synthetic stand-in for the Epileptic Seizure Recognition benchmark."
        },
        {
            "name": "demo_beed",
            "kind": "synthetic",
            "n_samples": 3200,
            "n_features": 16,
            "class_sep": 1.05,
            "weights": [0.55, 0.45],
            "feature_type": "multivariate_tabular",
            "sequence_layout": False,
            "n_channels": 16,
            "timesteps": 1,
            "source_url": "synthetic://demo_beed",
            "notes": "Synthetic stand-in for the compact BEED feature layout."
        },
        {
            "name": "demo_chbmit",
            "kind": "synthetic",
            "n_samples": 3600,
            "n_features": 23 * 64,
            "class_sep": 0.55,
            "weights": [0.9, 0.1],
            "feature_type": "multichannel_time_series",
            "sequence_layout": True,
            "n_channels": 23,
            "timesteps": 64,
            "source_url": "synthetic://demo_chbmit",
            "notes": "Synthetic stand-in for imbalanced multi-channel CHB-MIT segments."
        }
    ]


def load_bundles(dataset_configs: list[dict[str, Any]], base_dir: str | Path) -> list[DatasetBundle]:
    return [load_bundle(config, base_dir=base_dir) for config in dataset_configs]


def load_bundle(config: dict[str, Any], base_dir: str | Path) -> DatasetBundle:
    kind = config["kind"]
    if kind == "epileptic_seizure_recognition":
        bundle = _load_epileptic_seizure_recognition(config, base_dir)
    elif kind == "beed":
        bundle = _load_beed(config, base_dir)
    elif kind == "chbmit_processed":
        bundle = _load_chbmit_processed(config, base_dir)
    elif kind == "synthetic":
        bundle = _load_synthetic(config)
    else:
        raise ValueError(f"Unsupported dataset kind: {kind}")

    max_samples = config.get("max_samples")
    if max_samples and len(bundle.y) > int(max_samples):
        bundle = _subsample_bundle(bundle, target_size=int(max_samples), random_state=42)
    return bundle


def _resolve_path(path_value: str, base_dir: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path(base_dir) / path


def _load_epileptic_seizure_recognition(config: dict[str, Any], base_dir: str | Path) -> DatasetBundle:
    path = _resolve_path(config["path"], base_dir)
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False, regex=True)]

    y_column = "y" if "y" in df.columns else df.columns[-1]
    y_raw = pd.to_numeric(df[y_column], errors="coerce")
    X_df = df.drop(columns=[y_column]).apply(pd.to_numeric, errors="coerce")
    X_df = X_df.dropna(axis=1, how="all")
    X_df = X_df.fillna(X_df.median(numeric_only=True))
    y = (y_raw == 1).astype(int).to_numpy()

    X = X_df.to_numpy(dtype=float)
    return DatasetBundle(
        name=config["name"],
        X=X,
        y=y,
        feature_names=list(X_df.columns),
        feature_type=config.get("feature_type", "windowed_time_series"),
        source_url=config.get("source_url", ""),
        notes=config.get("notes", ""),
        sequence_layout=True,
        n_channels=1,
        timesteps=X.shape[1],
        metadata={"path": str(path), "positive_mapping": "y == 1"}
    )


def _load_beed(config: dict[str, Any], base_dir: str | Path) -> DatasetBundle:
    path = _resolve_path(config["path"], base_dir)
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False, regex=True)]

    y_column = "y" if "y" in df.columns else df.columns[-1]
    y_raw = pd.to_numeric(df[y_column], errors="coerce")
    X_df = df.drop(columns=[y_column]).apply(pd.to_numeric, errors="coerce")
    X_df = X_df.dropna(axis=1, how="all")
    X_df = X_df.fillna(X_df.median(numeric_only=True))

    unique_labels = set(int(value) for value in np.unique(y_raw.dropna()))
    if unique_labels <= {0, 1}:
        y = y_raw.astype(int).to_numpy()
        mapping = "existing binary labels"
    else:
        y = (y_raw != 0).astype(int).to_numpy()
        mapping = "y != 0"

    X = X_df.to_numpy(dtype=float)
    return DatasetBundle(
        name=config["name"],
        X=X,
        y=y,
        feature_names=list(X_df.columns),
        feature_type=config.get("feature_type", "multivariate_tabular"),
        source_url=config.get("source_url", ""),
        notes=config.get("notes", ""),
        sequence_layout=False,
        n_channels=X.shape[1],
        timesteps=1,
        metadata={"path": str(path), "positive_mapping": mapping}
    )


def _load_chbmit_processed(config: dict[str, Any], base_dir: str | Path) -> DatasetBundle:
    path = _resolve_path(config["path"], base_dir)
    n_channels = int(config.get("n_channels", 23))
    timesteps = int(config.get("timesteps", 256))

    if path.is_dir():
        return _load_chbmit_directory(config=config, path=path, n_channels=n_channels, timesteps=timesteps)

    if path.suffix.lower() == ".npz":
        arrays = np.load(path)
        X = arrays["X"]
        y = arrays["y"].astype(int)
        if X.ndim == 3:
            n_channels = X.shape[1]
            timesteps = X.shape[2]
            X = X.reshape(X.shape[0], -1)
        elif X.ndim != 2:
            raise ValueError("CHB-MIT NPZ must contain X with 2 or 3 dimensions.")
        feature_names = [f"f_{index:05d}" for index in range(X.shape[1])]
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False, regex=True)]
        y_column = "y" if "y" in df.columns else df.columns[-1]
        y = pd.to_numeric(df[y_column], errors="coerce").astype(int).to_numpy()
        X_df = df.drop(columns=[y_column]).apply(pd.to_numeric, errors="coerce")
        X_df = X_df.fillna(X_df.median(numeric_only=True))
        X = X_df.to_numpy(dtype=float)
        feature_names = list(X_df.columns)
        if X.shape[1] % n_channels == 0:
            timesteps = X.shape[1] // n_channels
    else:
        raise ValueError("CHB-MIT processed loader expects a .npz or .csv file.")

    return DatasetBundle(
        name=config["name"],
        X=X,
        y=y,
        feature_names=feature_names,
        feature_type=config.get("feature_type", "multichannel_time_series"),
        source_url=config.get("source_url", ""),
        notes=config.get("notes", ""),
        sequence_layout=True,
        n_channels=n_channels,
        timesteps=timesteps,
        metadata={"path": str(path), "positive_mapping": "binary labels from processed file"}
    )


def _load_chbmit_directory(config: dict[str, Any], path: Path, n_channels: int, timesteps: int) -> DatasetBundle:
    seizure_files = sorted(path.glob("*_seizures.csv"))
    nonseizure_files = sorted(path.glob("*_noseizures.csv"))
    if not seizure_files or not nonseizure_files:
        raise ValueError("CHB-MIT directory loader expects both *_seizures.csv and *_noseizures.csv files.")

    target_total = int(config.get("max_samples", 12000))
    target_per_class = max(1, target_total // 2)
    seizure_per_file = max(1, int(np.ceil(target_per_class / len(seizure_files))))
    nonseizure_per_file = max(1, int(np.ceil(target_per_class / len(nonseizure_files))))

    seizure_df = _read_chbmit_file_group(seizure_files, rows_per_file=seizure_per_file, target_rows=target_per_class)
    nonseizure_df = _read_chbmit_file_group(nonseizure_files, rows_per_file=nonseizure_per_file, target_rows=target_per_class)

    seizure_df["y"] = 1
    nonseizure_df["y"] = 0
    df = pd.concat([seizure_df, nonseizure_df], ignore_index=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    feature_columns = [column for column in df.columns if column != "y"]
    cleaned_columns = [column.lstrip("# ").strip() for column in feature_columns]
    rename_map = {old: new for old, new in zip(feature_columns, cleaned_columns)}
    df = df.rename(columns=rename_map)
    feature_columns = cleaned_columns

    X_df = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    X_df = X_df.fillna(X_df.median(numeric_only=True))
    X = X_df.to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    timesteps = max(1, X.shape[1] // n_channels)

    return DatasetBundle(
        name=config["name"],
        X=X,
        y=y,
        feature_names=feature_columns,
        feature_type=config.get("feature_type", "multichannel_time_series"),
        source_url=config.get("source_url", ""),
        notes=config.get("notes", ""),
        sequence_layout=True,
        n_channels=n_channels,
        timesteps=timesteps,
        metadata={
            "path": str(path),
            "positive_mapping": "filename contains _seizures",
            "seizure_files_used": len(seizure_files),
            "nonseizure_files_used": len(nonseizure_files)
        }
    )


def _read_chbmit_file_group(files: list[Path], rows_per_file: int, target_rows: int) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    rows_collected = 0
    for file_path in files:
        if rows_collected >= target_rows:
            break
        rows_to_read = min(rows_per_file, target_rows - rows_collected)
        frame = pd.read_csv(file_path, nrows=rows_to_read)
        chunks.append(frame)
        rows_collected += len(frame)
    if not chunks:
        raise ValueError(f"No rows could be loaded from CHB-MIT files in {files[0].parent}")
    return pd.concat(chunks, ignore_index=True)


def _load_synthetic(config: dict[str, Any]) -> DatasetBundle:
    X, y = make_classification(
        n_samples=int(config.get("n_samples", 2000)),
        n_features=int(config.get("n_features", 64)),
        n_informative=max(4, int(config.get("n_features", 64) * 0.18)),
        n_redundant=max(2, int(config.get("n_features", 64) * 0.08)),
        n_clusters_per_class=2,
        weights=config.get("weights", [0.8, 0.2]),
        class_sep=float(config.get("class_sep", 1.0)),
        flip_y=0.025,
        random_state=42
    )
    feature_names = [f"x_{index:04d}" for index in range(X.shape[1])]
    return DatasetBundle(
        name=config["name"],
        X=X.astype(float),
        y=y.astype(int),
        feature_names=feature_names,
        feature_type=config.get("feature_type", "synthetic"),
        source_url=config.get("source_url", ""),
        notes=config.get("notes", ""),
        sequence_layout=bool(config.get("sequence_layout", False)),
        n_channels=int(config.get("n_channels", 1)),
        timesteps=int(config.get("timesteps", X.shape[1])),
        metadata={"path": "synthetic", "positive_mapping": "generated binary labels"}
    )


def _subsample_bundle(bundle: DatasetBundle, target_size: int, random_state: int) -> DatasetBundle:
    X_small, _, y_small, _ = train_test_split(
        bundle.X,
        bundle.y,
        train_size=target_size,
        stratify=bundle.y,
        random_state=random_state
    )
    metadata = dict(bundle.metadata)
    metadata["subsampled_to"] = target_size
    return DatasetBundle(
        name=bundle.name,
        X=X_small,
        y=y_small,
        feature_names=bundle.feature_names,
        feature_type=bundle.feature_type,
        source_url=bundle.source_url,
        notes=bundle.notes,
        sequence_layout=bundle.sequence_layout,
        n_channels=bundle.n_channels,
        timesteps=bundle.timesteps,
        metadata=metadata
    )
