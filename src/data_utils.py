from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader


DATASET_ALIASES = {
    "synthetic": "synthetic",
    "smd": "SMD",
    "smap": "SMAP",
    "msl": "MSL",
    "swat": "SWaT",
    "wadi": "WADI",
    "msds": "MSDS",
    "ucr": "UCR",
    "mba": "MBA",
    "nab": "NAB",
}

SWAT_COLUMNS = [
    "Timestamp",
    "FIT101",
    "LIT101",
    "MV101",
    "P101",
    "P102",
    "AIT201",
    "AIT202",
    "AIT203",
    "FIT201",
    "MV201",
    "P201",
    "P202",
    "P203",
    "P204",
    "P205",
    "P206",
    "DPIT301",
    "FIT301",
    "LIT301",
    "MV301",
    "MV302",
    "MV303",
    "MV304",
    "P301",
    "P302",
    "AIT401",
    "AIT402",
    "FIT401",
    "LIT401",
    "P401",
    "P402",
    "P403",
    "P404",
    "UV401",
    "AIT501",
    "AIT502",
    "AIT503",
    "AIT504",
    "FIT501",
    "FIT502",
    "FIT503",
    "FIT504",
    "P501",
    "P502",
    "PIT501",
    "PIT502",
    "PIT503",
    "FIT601",
    "P601",
    "P602",
    "P603",
    "Normal/Attack",
]

SWAT_FEATURE_COLUMNS = SWAT_COLUMNS[1:-1]
SWAT_LABEL_COLUMN = "Normal/Attack"

DEFAULT_DATASET_FILES = {
    "SMD": "machine-1-6",
    "SMAP": "P-1",
    "MSL": "C-1",
    "UCR": "136",
    "NAB": "ec2_request_latency_system_failure",
}


def normalize_dataset_name(name: str) -> str:
    return DATASET_ALIASES.get(str(name).strip().lower(), name)


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_processed_dir(dataset: str, processed_root: str = "processed") -> Path:
    return get_repo_root() / processed_root / normalize_dataset_name(dataset)


def get_dataset_file_prefix(dataset: str) -> str:
    return DEFAULT_DATASET_FILES.get(normalize_dataset_name(dataset), "")


def _read_swat_workbook(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None, engine="openpyxl")
    first_row = [str(value).strip() for value in raw.iloc[0].tolist()]

    if first_row == SWAT_COLUMNS:
        df = raw.iloc[1:].copy()
        df.columns = first_row
    else:
        df = raw.iloc[:, : len(SWAT_COLUMNS)].copy()
        df.columns = SWAT_COLUMNS[: df.shape[1]]

    if list(df.columns) != SWAT_COLUMNS:
        df = df.iloc[:, : len(SWAT_COLUMNS)].copy()
        df.columns = SWAT_COLUMNS[: df.shape[1]]

    return df


def load_swat_frames(
    normal_path: Path | str,
    attack_path: Path | str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    normal_df = _read_swat_workbook(Path(normal_path))
    attack_df = _read_swat_workbook(Path(attack_path))
    return normal_df, attack_df


def _prepare_swat_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = df[SWAT_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    features = features.ffill().bfill()
    timestamps = df["Timestamp"].astype(str).to_numpy()
    labels = (df[SWAT_LABEL_COLUMN].astype(str).str.strip().str.lower() == "attack").astype(np.int64)
    return features.to_numpy(dtype=np.float64), labels.to_numpy(dtype=np.int64), timestamps


def scale_train_test(train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    train = np.asarray(train, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    min_a = np.nanmin(train, axis=0)
    max_a = np.nanmax(train, axis=0)
    denom = np.where((max_a - min_a) == 0, 1.0, max_a - min_a)
    train_scaled = (train - min_a) / denom
    test_scaled = (test - min_a) / denom
    return train_scaled, test_scaled


def save_swat_processed(
    normal_path: Path | str,
    attack_path: Path | str,
    data_root: str = "data",
    processed_root: str = "processed",
) -> dict:
    repo_root = get_repo_root()
    raw_out_dir = repo_root / data_root / "SWaT"
    processed_out_dir = repo_root / processed_root / "SWaT"
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    processed_out_dir.mkdir(parents=True, exist_ok=True)

    normal_df, attack_df = load_swat_frames(normal_path, attack_path)
    train_raw, train_labels, train_timestamps = _prepare_swat_features(normal_df)
    test_raw, test_labels, test_timestamps = _prepare_swat_features(attack_df)
    train, test = scale_train_test(train_raw, test_raw)

    raw_train = normal_df.copy()
    raw_test = attack_df.copy()
    raw_train["label"] = train_labels
    raw_test["label"] = test_labels

    raw_train.to_csv(raw_out_dir / "train.csv", index=False)
    raw_test.to_csv(raw_out_dir / "test.csv", index=False)
    pd.DataFrame({"label": train_labels}).to_csv(raw_out_dir / "train_labels.csv", index=False)
    pd.DataFrame({"label": test_labels}).to_csv(raw_out_dir / "labels.csv", index=False)

    np.save(processed_out_dir / "train.npy", train)
    np.save(processed_out_dir / "test.npy", test)
    np.save(processed_out_dir / "labels.npy", test_labels)
    np.save(processed_out_dir / "train_labels.npy", train_labels)
    np.save(processed_out_dir / "timestamps_train.npy", train_timestamps)
    np.save(processed_out_dir / "timestamps_test.npy", test_timestamps)

    metadata = {
        "dataset": "SWaT",
        "feature_names": SWAT_FEATURE_COLUMNS,
        "label_column": SWAT_LABEL_COLUMN,
        "train_rows": int(train.shape[0]),
        "test_rows": int(test.shape[0]),
        "feature_count": int(train.shape[1]),
    }
    with open(processed_out_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return metadata


def load_processed_dataset(
    dataset: str,
    processed_root: str = "processed",
    expand_labels: bool = True,
) -> tuple[DataLoader, DataLoader, np.ndarray, list[str]]:
    canonical = normalize_dataset_name(dataset)
    folder = get_repo_root() / processed_root / canonical
    if not folder.exists():
        raise FileNotFoundError(f"Processed data not found for {canonical}: {folder}")

    prefix = get_dataset_file_prefix(canonical)
    suffix = f"{prefix}_" if prefix else ""

    train = np.load(folder / f"{suffix}train.npy")
    test = np.load(folder / f"{suffix}test.npy")
    labels_path = folder / f"{suffix}labels.npy"
    if not labels_path.exists():
        labels_path = folder / "labels.npy"
    labels = np.load(labels_path)

    if labels.ndim == 1 and expand_labels:
        labels = np.repeat(labels.reshape(-1, 1), train.shape[1], axis=1)

    feature_names = SWAT_FEATURE_COLUMNS if canonical == "SWaT" else [f"feature_{i}" for i in range(train.shape[1])]
    train_loader = DataLoader(train, batch_size=train.shape[0])
    test_loader = DataLoader(test, batch_size=test.shape[0])
    return train_loader, test_loader, labels, feature_names
