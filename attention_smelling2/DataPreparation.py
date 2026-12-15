"""Local DACOSx dataset loading, optional reproducible download, and deterministic sample_id generation."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests

from attention_smelling2 import (
    CANONICAL_CODE_SMELLS,
    LONG_LIST_KEY,
    LONG_METHOD_KEY,
    MULTI_ABSTRACTION_KEY,
)
from shared.config import ExperimentConfig
from shared.samples import PreparedSample, build_deterministic_sample_id, normalize_code_smell_key

METHOD_METRICS: tuple[str, ...] = ("LOC_method", "CC_method", "NOP_method")
CLASS_METRICS: tuple[str, ...] = (
    "LCOM5_type",
    "DIT_type",
    "FANIN_type",
    "FANOUT_type",
    "NOM_type",
    "WMC_type",
    "LOC_type",
)

_GDRIVE_ID_RE = re.compile(r"/d/([a-zA-Z0-9_-]+)")
_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRACK_ROOT = Path(__file__).resolve().parent


def _resolve_local_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate
    track_candidate = _TRACK_ROOT / candidate
    if track_candidate.exists():
        return track_candidate
    return repo_candidate


def _to_direct_download_url(source_url: str) -> str:
    if "drive.google.com" in source_url:
        match = _GDRIVE_ID_RE.search(source_url)
        if match:
            return f"https://drive.google.com/uc?id={match.group(1)}&export=download"
    return source_url


def download_dacosx_dataset(source_url: str, target_path: Path, *, timeout_seconds: float = 60.0) -> Path:
    """Download DACOSx master CSV reproducibly to the configured local path."""
    download_url = _to_direct_download_url(source_url)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(download_url, timeout=timeout_seconds)
    response.raise_for_status()
    target_path.write_bytes(response.content)
    return target_path


def _extract_metrics(row: pd.Series, metric_cols: Sequence[str]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for col in metric_cols:
        if col in row.index and pd.notna(row[col]):
            val = row[col]
            if hasattr(val, "item"):
                val = val.item()
            metrics[col] = val
    return metrics


def _select_balanced_slice(
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    limit: int | None,
) -> pd.DataFrame:
    if limit is None:
        return pd.concat([pos_df, neg_df], ignore_index=True)
    if limit <= 0:
        return pos_df.iloc[0:0]
    pos_take = min(len(pos_df), max(1, limit // 2)) if len(pos_df) > 0 and len(neg_df) > 0 else min(len(pos_df), limit)
    neg_take = min(len(neg_df), max(0, limit - pos_take))
    # Backfill if one class had fewer rows than requested
    remaining = limit - (pos_take + neg_take)
    if remaining > 0 and len(pos_df) > pos_take:
        extra_pos = min(remaining, len(pos_df) - pos_take)
        pos_take += extra_pos
        remaining -= extra_pos
    if remaining > 0 and len(neg_df) > neg_take:
        neg_take += min(remaining, len(neg_df) - neg_take)
    return pd.concat([pos_df.iloc[:pos_take], neg_df.iloc[:neg_take]], ignore_index=True)


def _rows_to_prepared_samples(
    df: pd.DataFrame,
    *,
    code_smell: str,
    target_col: str,
    metric_cols: Sequence[str],
    track: str,
    dataset: str,
) -> list[PreparedSample]:
    samples: list[PreparedSample] = []
    seen_counts: dict[str, int] = {}

    for _, row in df.iterrows():
        source_code = str(row["source_code"])
        expected_label = int(row[target_col])
        raw_id = row["sample_id"] if "sample_id" in row.index and pd.notna(row["sample_id"]) else None
        base_id = build_deterministic_sample_id(
            "dacosx",
            code_smell,
            raw_id=raw_id,
            source_code=source_code,
            expected_label=expected_label,
            occurrence_index=0,
        )
        occ = seen_counts.get(base_id, 0)
        seen_counts[base_id] = occ + 1
        sample_id = (
            base_id
            if occ == 0
            else build_deterministic_sample_id(
                "dacosx",
                code_smell,
                raw_id=raw_id,
                source_code=source_code,
                expected_label=expected_label,
                occurrence_index=occ,
            )
        )
        samples.append(
            PreparedSample(
                sample_id=sample_id,
                track=track,
                dataset=dataset,
                code_smell=code_smell,
                source_code=source_code,
                expected_label=expected_label,
                metrics=_extract_metrics(row, metric_cols),
            )
        )
    return samples


def prepare_dacosx_samples(
    config: ExperimentConfig,
    *,
    download_dataset: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, list[PreparedSample]]:
    """
    Load DACOSx dataset locally and produce deterministic PreparedSample lists per code smell.

    Never performs network calls when `config.is_mock` is True or `download_dataset` is False.
    """
    raw_path_str = config.data.raw_path
    if not raw_path_str:
        raise FileNotFoundError(
            "DACOSx 'data.raw_path' is not configured. Provide a local CSV path in the YAML config."
        )

    csv_path = _resolve_local_path(raw_path_str)
    if not csv_path.is_file():
        if download_dataset and not config.is_mock and config.data.source_url:
            if logger:
                logger.info("Downloading DACOSx dataset to %s", csv_path)
            download_dacosx_dataset(config.data.source_url, csv_path)
        else:
            hint = (
                "Re-run with --download-dataset (for non-mock runs) or place the CSV at the configured path."
                if (config.data.source_url and not config.is_mock)
                else "Place the local DACOSx CSV file at the configured 'data.raw_path'."
            )
            raise FileNotFoundError(
                f"Local DACOSx dataset file not found at '{csv_path}'. {hint}"
            )

    master_df = pd.read_csv(csv_path)
    required_cols = {"is_class", "source_code", "is_cm", "is_lp", "is_ma"}
    missing_cols = sorted(required_cols - set(master_df.columns))
    if missing_cols:
        raise ValueError(
            f"DACOSx CSV '{csv_path}' is missing required columns: {missing_cols}"
        )

    sort_col = "sample_id" if "sample_id" in master_df.columns else "source_code"
    df_methods = master_df[master_df["is_class"] == 0].sort_values(sort_col, kind="mergesort").reset_index(drop=True)
    df_classes = master_df[master_df["is_class"] == 1].sort_values(sort_col, kind="mergesort").reset_index(drop=True)

    clean_neg_pool = df_methods[
        (df_methods["is_cm"] == 0)
        & (df_methods["is_lp"] == 0)
        & (df_methods["is_ma"] == 0)
    ].copy()

    smoke_size_raw = config.extra.get("smoke_size")
    smoke_limit = int(smoke_size_raw) if smoke_size_raw is not None else (4 if config.is_mock else None)

    requested_smells = [normalize_code_smell_key(s) for s in config.code_smells]
    for smell in requested_smells:
        if smell not in CANONICAL_CODE_SMELLS:
            raise ValueError(
                f"Unsupported DACOSx code smell '{smell}'. Expected one of {CANONICAL_CODE_SMELLS}."
            )

    prepared: dict[str, list[PreparedSample]] = {}

    cm_neg = clean_neg_pool if smoke_limit is not None else clean_neg_pool.iloc[:10]
    if LONG_METHOD_KEY in requested_smells:
        cm_pos = df_methods[df_methods["is_cm"] == 1]
        cm_neg_slice = clean_neg_pool.iloc[: max(1, (smoke_limit or 20) // 2)] if smoke_limit is not None else cm_neg
        cm_df = _select_balanced_slice(cm_pos, cm_neg_slice, smoke_limit)
        prepared[LONG_METHOD_KEY] = _rows_to_prepared_samples(
            cm_df,
            code_smell=LONG_METHOD_KEY,
            target_col="is_cm",
            metric_cols=METHOD_METRICS,
            track=config.track,
            dataset=config.dataset,
        )
    else:
        cm_neg_slice = clean_neg_pool.iloc[0:0]

    if LONG_LIST_KEY in requested_smells:
        lp_pos = df_methods[df_methods["is_lp"] == 1]
        if "sample_id" in clean_neg_pool.columns and not cm_neg_slice.empty:
            lp_neg_pool = clean_neg_pool[~clean_neg_pool["sample_id"].isin(cm_neg_slice["sample_id"])]
        else:
            lp_neg_pool = clean_neg_pool.iloc[len(cm_neg_slice) :]
        lp_neg = lp_neg_pool if smoke_limit is not None else lp_neg_pool.iloc[:9]
        lp_df = _select_balanced_slice(lp_pos, lp_neg, smoke_limit)
        prepared[LONG_LIST_KEY] = _rows_to_prepared_samples(
            lp_df,
            code_smell=LONG_LIST_KEY,
            target_col="is_lp",
            metric_cols=METHOD_METRICS,
            track=config.track,
            dataset=config.dataset,
        )

    if MULTI_ABSTRACTION_KEY in requested_smells:
        ma_pos = df_classes[df_classes["is_ma"] == 1].head(77)
        ma_neg = df_classes[df_classes["is_ma"] == 0].head(52)
        ma_df = _select_balanced_slice(ma_pos, ma_neg, smoke_limit)
        prepared[MULTI_ABSTRACTION_KEY] = _rows_to_prepared_samples(
            ma_df,
            code_smell=MULTI_ABSTRACTION_KEY,
            target_col="is_ma",
            metric_cols=CLASS_METRICS,
            track=config.track,
            dataset=config.dataset,
        )

    # Preserve exact config order
    ordered = {smell: prepared[smell] for smell in requested_smells if smell in prepared}
    if logger:
        for smell, items in ordered.items():
            logger.info("Prepared DACOSx %s: %d sample(s)", smell, len(items))
    return ordered
