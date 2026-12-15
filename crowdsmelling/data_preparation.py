"""Local Crowdsmelling dataset loading, optional reproducible download, and deterministic sample_id generation."""

from __future__ import annotations

import logging
import re
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import requests

from crowdsmelling import CANONICAL_CODE_SMELLS, FEATURE_ENVY_KEY, GOD_CLASS_KEY, LONG_METHOD_KEY
from crowdsmelling.prompts import METRICS_DESCR_MAP
from shared.config import ExperimentConfig
from shared.samples import PreparedSample, build_deterministic_sample_id, normalize_code_smell_key

DEFAULT_DATASET_SOURCES: dict[str, str] = {
    LONG_METHOD_KEY: "https://drive.google.com/uc?id=1-2e7WrESm2TC59ZLyygQS6FfWKYsF9N1&export=download",
    GOD_CLASS_KEY: "https://drive.google.com/uc?id=1hMlj6g_cQBuEyBo2NdppRT2ULW876ju9&export=download",
    FEATURE_ENVY_KEY: "https://drive.google.com/uc?id=1FqQX2acoDGUAmj6i3VU4jKG4-ZbiG6e5&export=download",
    "jasml_zip": "https://drive.google.com/uc?id=1-D7de0s38uMXm2ysQz8GAAgNPJJ0KZGA&export=download",
}

TARGET_COLUMNS: dict[str, str] = {
    LONG_METHOD_KEY: "is_long_method",
    GOD_CLASS_KEY: "is_god_class",
    FEATURE_ENVY_KEY: "is_feature_envy",
}

_GDRIVE_ID_RE = re.compile(r"/d/([a-zA-Z0-9_-]+)")
_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRACK_ROOT = Path(__file__).resolve().parent


def _resolve_local_dir(raw_path: str) -> Path:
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


def download_crowdsmelling_dataset(
    target_dir: Path,
    smells: list[str],
    *,
    sources: Mapping[str, str] | None = None,
    timeout_seconds: float = 60.0,
) -> dict[str, Path]:
    """Download missing Crowdsmelling CSVs (and optional jasml zip) into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    source_map = dict(DEFAULT_DATASET_SOURCES)
    if sources:
        source_map.update(sources)

    downloaded: dict[str, Path] = {}
    for smell in smells:
        csv_path = target_dir / f"{smell}.csv"
        if csv_path.is_file():
            downloaded[smell] = csv_path
            continue
        url = source_map.get(smell)
        if not url:
            raise FileNotFoundError(
                f"No download source URL configured for Crowdsmelling code smell '{smell}'."
            )
        resp = requests.get(_to_direct_download_url(url), timeout=timeout_seconds)
        resp.raise_for_status()
        csv_path.write_bytes(resp.content)
        downloaded[smell] = csv_path

    jasml_url = source_map.get("jasml_zip")
    jasml_dir = target_dir / "jasml_sources"
    if jasml_url and not jasml_dir.exists():
        resp = requests.get(_to_direct_download_url(jasml_url), timeout=timeout_seconds)
        resp.raise_for_status()
        with zipfile.ZipFile(BytesIO(resp.content)) as zf:
            zf.extractall(jasml_dir)
    return downloaded


def _normalize_binary_label(raw_value: Any) -> int:
    if isinstance(raw_value, bool):
        return 1 if raw_value else 0
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        return 1 if float(raw_value) > 0 else 0
    text = str(raw_value).strip().lower()
    if text in ("1", "true", "yes", "sim"):
        return 1
    if text in ("0", "-1", "false", "no", "nao"):
        return 0
    raise ValueError(f"Cannot normalize Crowdsmelling target value: {raw_value!r}")


def _load_jasml_java_map(base_dir: Path) -> dict[str, str]:
    java_dir = base_dir / "jasml_sources"
    if not java_dir.is_dir():
        return {}
    java_map: dict[str, str] = {}
    for file_path in java_dir.rglob("*.java"):
        parts = [p for p in file_path.relative_to(java_dir).parts if p != "src"]
        if parts:
            fqn = ".".join(parts).removesuffix(".java")
            java_map[fqn] = file_path.read_text(encoding="utf-8", errors="replace")
    return java_map


def _normalize_raw_crowd_dataframe(
    df: pd.DataFrame,
    *,
    code_smell: str,
    target_col: str,
    java_map: Mapping[str, str],
) -> pd.DataFrame:
    """Normalize either pre-prepared Crowdsmelling CSVs or raw multi-annotator CSVs."""
    work = df.copy()
    if "project" in work.columns and (work["project"] == "jasml-0.10").any():
        work = work[work["project"] == "jasml-0.10"].drop(columns=["project"])

    if "complextype" in work.columns and "package" in work.columns:
        work["complextype"] = work.apply(
            lambda r: r["complextype"]
            if "." in str(r["complextype"])
            else f"{r['package']}.{r['complextype']}",
            axis=1,
        )

    # Aggregate raw multi-annotator rows if not already aggregated
    has_source_col = any(
        col in work.columns for col in ("method_source", "class_source_code", "source_code")
    )
    if not has_source_col and target_col in work.columns and "complextype" in work.columns:
        signed = work[target_col].map(lambda v: 1 if _normalize_binary_label(v) == 1 else -1)
        work = work.assign(_signed_vote=signed)
        group_cols = [c for c in ("package", "complextype", "method") if c in work.columns]
        other_cols = [c for c in work.columns if c not in group_cols + ["_signed_vote", target_col]]
        agg_spec: dict[str, Any] = {col: "last" for col in other_cols}
        agg_spec["_signed_vote"] = "sum"
        grouped = work.groupby(group_cols, as_index=False).agg(agg_spec)
        grouped[target_col] = grouped.pop("_signed_vote") > 0
        work = grouped

    if "class_source_code" not in work.columns and "complextype" in work.columns and java_map:
        work["class_source_code"] = work["complextype"].map(lambda c: java_map.get(str(c), ""))

    return work


def _extract_source_code(row: pd.Series, code_smell: str) -> str:
    if code_smell == GOD_CLASS_KEY:
        candidates = ("class_source_code", "source_code", "method_source")
    else:
        candidates = ("method_source", "source_code", "class_source_code")
    for col in candidates:
        if col in row.index and pd.notna(row[col]):
            val = str(row[col]).strip()
            if val:
                return str(row[col])
    return ""


def _extract_metrics(row: pd.Series) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for col in row.index:
        if col in METRICS_DESCR_MAP and pd.notna(row[col]):
            val = row[col]
            if hasattr(val, "item"):
                val = val.item()
            metrics[str(col)] = val
    return metrics


def _rows_to_prepared_samples(
    df: pd.DataFrame,
    *,
    code_smell: str,
    target_col: str,
    track: str,
    dataset: str,
) -> list[PreparedSample]:
    samples: list[PreparedSample] = []
    seen_counts: dict[str, int] = {}

    for _, row in df.iterrows():
        source_code = _extract_source_code(row, code_smell)
        if not source_code:
            continue
        expected_label = _normalize_binary_label(row[target_col])

        raw_id: str | None = None
        if "sample_id" in row.index and pd.notna(row["sample_id"]):
            raw_id = str(row["sample_id"]).strip()
        elif "complextype" in row.index and pd.notna(row["complextype"]):
            ctype = str(row["complextype"]).strip()
            method = str(row["method"]).strip() if "method" in row.index and pd.notna(row["method"]) else ""
            raw_id = f"{ctype}::{method}" if method else ctype

        base_id = build_deterministic_sample_id(
            "crowdsmelling",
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
                "crowdsmelling",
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
                metrics=_extract_metrics(row),
            )
        )
    return samples


def prepare_crowdsmelling_samples(
    config: ExperimentConfig,
    *,
    download_dataset: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, list[PreparedSample]]:
    """
    Load Crowdsmelling dataset locally and emit deterministic PreparedSample lists per code smell.

    Never invokes Google Colab, OpenAI APIs, or network downloads when `config.is_mock` is True
    or `download_dataset` is False.
    """
    raw_path_str = config.data.raw_path
    if not raw_path_str:
        raise FileNotFoundError(
            "Crowdsmelling 'data.raw_path' is not configured. Provide a local directory containing "
            "long_method.csv, god_class.csv, and feature_envy.csv."
        )

    requested_smells = [normalize_code_smell_key(s) for s in config.code_smells]
    for smell in requested_smells:
        if smell not in CANONICAL_CODE_SMELLS:
            raise ValueError(
                f"Unsupported Crowdsmelling code smell '{smell}'. Expected one of {CANONICAL_CODE_SMELLS}."
            )

    raw_dir = _resolve_local_dir(raw_path_str)
    missing_files = [raw_dir / f"{smell}.csv" for smell in requested_smells if not (raw_dir / f"{smell}.csv").is_file()]

    if missing_files:
        if download_dataset and not config.is_mock:
            sources = config.extra.get("dataset_sources") if isinstance(config.extra, dict) else None
            if logger:
                logger.info("Downloading missing Crowdsmelling CSVs into %s", raw_dir)
            download_crowdsmelling_dataset(raw_dir, requested_smells, sources=sources)
        else:
            missing_names = ", ".join(p.name for p in missing_files)
            hint = (
                f"Place [{missing_names}] inside '{raw_dir}' or run with --download-dataset (non-mock only)."
                if not config.is_mock
                else f"Place [{missing_names}] inside '{raw_dir}' for offline/smoke execution."
            )
            raise FileNotFoundError(
                f"Local Crowdsmelling dataset file(s) missing in '{raw_dir}': {missing_names}. {hint}"
            )

    java_map = _load_jasml_java_map(raw_dir)
    smoke_size_raw = config.extra.get("smoke_size")
    smoke_limit = int(smoke_size_raw) if smoke_size_raw is not None else (4 if config.is_mock else None)

    prepared: dict[str, list[PreparedSample]] = {}
    for smell in requested_smells:
        csv_path = raw_dir / f"{smell}.csv"
        df = pd.read_csv(csv_path)
        target_col = TARGET_COLUMNS[smell]
        if target_col not in df.columns:
            raise ValueError(
                f"Crowdsmelling CSV '{csv_path}' is missing required target column '{target_col}'."
            )

        norm_df = _normalize_raw_crowd_dataframe(
            df,
            code_smell=smell,
            target_col=target_col,
            java_map=java_map,
        )
        samples = _rows_to_prepared_samples(
            norm_df,
            code_smell=smell,
            target_col=target_col,
            track=config.track,
            dataset=config.dataset,
        )
        if not samples:
            raise ValueError(
                f"No valid samples with source code found in Crowdsmelling CSV '{csv_path}'."
            )

        if smoke_limit is not None:
            pos = [s for s in samples if s.expected_label == 1]
            neg = [s for s in samples if s.expected_label == 0]
            pos_take = min(len(pos), max(1, smoke_limit // 2)) if pos and neg else min(len(pos), smoke_limit)
            neg_take = min(len(neg), max(0, smoke_limit - pos_take))
            samples = pos[:pos_take] + neg[:neg_take]

        prepared[smell] = samples
        if logger:
            logger.info("Prepared Crowdsmelling %s: %d sample(s)", smell, len(samples))

    return prepared
