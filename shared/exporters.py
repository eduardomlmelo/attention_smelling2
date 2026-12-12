"""Canonical exporters for predictions.csv, metrics.json, summary_table.csv, and <run_id>.xlsx."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Sequence

import openpyxl
import yaml
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from shared import ArtifactValidationError, SchemaValidationError
from shared.run_manager import RunDirectory
from shared.schemas import (
    InstancePrediction,
    MetricsReport,
    TelemetrySummary,
    validate_predictions_batch,
)
from shared.secrets import REDACTED_VALUE, is_sensitive_key

PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "track",
    "dataset",
    "experiment",
    "code_smell",
    "model",
    "expected_label",
    "predicted_label",
    "is_correct",
    "parse_status",
    "raw_response",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "tokens_estimated",
    "cost_usd",
    "latency_seconds",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "experiment",
    "code_smell",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "auc_score",
    "tp",
    "fp",
    "tn",
    "fn",
    "total_samples",
    "valid_samples",
    "error_samples",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cost_usd",
    "total_time_seconds",
)

_EXCEL_INVALID_CHARS = re.compile(r"[\\/?*\[\]:]")


def _sanitize_excel_sheet_name(raw_name: str, existing: set[str]) -> str:
    cleaned = _EXCEL_INVALID_CHARS.sub("_", raw_name).strip() or "Sheet"
    candidate = cleaned[:31]
    if candidate not in existing:
        existing.add(candidate)
        return candidate
    idx = 2
    while True:
        suffix = f"_{idx}"
        trimmed = f"{cleaned[: 31 - len(suffix)]}{suffix}"
        if trimmed not in existing:
            existing.add(trimmed)
            return trimmed
        idx += 1


def _resolve_telemetry_for_row(
    report: MetricsReport,
    experiment: str,
    code_smell: str,
) -> TelemetrySummary | None:
    if code_smell == "ALL":
        return report.telemetry.get("by_experiment", {}).get(experiment)
    return report.telemetry.get("by_experiment_smell", {}).get(experiment, {}).get(code_smell)


def export_predictions_csv(
    predictions: Sequence[InstancePrediction],
    output_path: Path | str,
) -> Path:
    """Export normalized per-instance predictions to predictions.csv with strict column order."""
    validate_predictions_batch(predictions)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(PREDICTIONS_COLUMNS),
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for pred in predictions:
            row = {col: getattr(pred, col) for col in PREDICTIONS_COLUMNS}
            writer.writerow(row)
    return path


def export_metrics_json(report: MetricsReport, output_path: Path | str) -> Path:
    """Export validated MetricsReport to metrics.json."""
    report.validate()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def export_summary_table_csv(report: MetricsReport, output_path: Path | str) -> Path:
    """Export clean tabular summary per (experiment, code_smell) and ALL to summary_table.csv."""
    report.validate()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_COLUMNS), quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()

        for exp, smell_map in report.results.items():
            ordered_smells = [s for s in smell_map.keys() if s != "ALL"]
            if "ALL" in smell_map:
                ordered_smells.append("ALL")

            for smell in ordered_smells:
                m = smell_map[smell]
                tel = _resolve_telemetry_for_row(report, exp, smell)
                writer.writerow(
                    {
                        "experiment": exp,
                        "code_smell": smell,
                        "accuracy": m.accuracy,
                        "precision": m.precision,
                        "recall": m.recall,
                        "f1_score": m.f1_score,
                        "auc_score": m.auc_score,
                        "tp": m.tp,
                        "fp": m.fp,
                        "tn": m.tn,
                        "fn": m.fn,
                        "total_samples": m.total_samples,
                        "valid_samples": m.valid_samples,
                        "error_samples": m.error_samples,
                        "input_tokens": tel.input_tokens if tel else None,
                        "output_tokens": tel.output_tokens if tel else None,
                        "total_tokens": tel.total_tokens if tel else None,
                        "cost_usd": tel.cost_usd if tel else None,
                        "total_time_seconds": tel.total_time_seconds if tel else None,
                    }
                )
    return path


def _style_header_and_freeze(ws: Any, headers: Sequence[str]) -> None:
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    ws.append(list(headers))
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.freeze_panes = "A2"


def _apply_autofilter_and_widths(
    ws: Any,
    headers: Sequence[str],
    *,
    wide_columns: set[str] | None = None,
) -> None:
    if ws.max_row >= 1 and ws.max_column >= 1:
        last_col = get_column_letter(ws.max_column)
        ws.auto_filter.ref = f"A1:{last_col}{ws.max_row}"

    wide = wide_columns or set()
    for col_idx, header in enumerate(headers, start=1):
        col_letter = get_column_letter(col_idx)
        if header in wide:
            ws.column_dimensions[col_letter].width = 48
            for row_idx in range(2, ws.max_row + 1):
                ws.cell(row=row_idx, column=col_idx).alignment = Alignment(
                    wrap_text=True, vertical="top"
                )
        else:
            max_len = len(str(header))
            for row_idx in range(2, ws.max_row + 1):
                val = ws.cell(row=row_idx, column=col_idx).value
                if val is not None:
                    max_len = max(max_len, min(len(str(val)), 28))
            ws.column_dimensions[col_letter].width = max(max_len + 3, 12)


def export_run_xlsx(
    predictions: Sequence[InstancePrediction],
    report: MetricsReport,
    output_path: Path | str,
) -> Path:
    """Export a clean multi-sheet Excel workbook (<run_id>.xlsx) for a single run."""
    validate_predictions_batch(predictions)
    report.validate()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    default_ws = wb.active
    wb.remove(default_ws)

    # Preserve deterministic order of smells and experiments
    smells_order: list[str] = []
    experiments_order: list[str] = []
    for pred in predictions:
        if pred.code_smell not in smells_order:
            smells_order.append(pred.code_smell)
        if pred.experiment not in experiments_order:
            experiments_order.append(pred.experiment)

    used_sheet_names: set[str] = set()

    # 1. Per-smell clean tabs: sample_id | code | expected_label | expN_pred | expN_response | expN_status
    for smell in smells_order:
        sheet_name = _sanitize_excel_sheet_name(smell, used_sheet_names)
        ws = wb.create_sheet(title=sheet_name)

        headers = ["sample_id", "code", "expected_label"]
        wide_cols = {"code"}
        for exp in experiments_order:
            prefix = exp.lower()
            resp_col = f"{prefix}_response"
            headers.extend([f"{prefix}_pred", resp_col, f"{prefix}_status"])
            wide_cols.add(resp_col)

        _style_header_and_freeze(ws, headers)

        # Group by sample_id preserving first-seen order
        samples_order: list[str] = []
        by_sample: dict[str, dict[str, Any]] = {}
        for pred in predictions:
            if pred.code_smell != smell:
                continue
            if pred.sample_id not in by_sample:
                samples_order.append(pred.sample_id)
                by_sample[pred.sample_id] = {
                    "code": pred.code,
                    "expected_label": pred.expected_label,
                    "experiments": {},
                }
            elif not by_sample[pred.sample_id]["code"] and pred.code:
                by_sample[pred.sample_id]["code"] = pred.code
            by_sample[pred.sample_id]["experiments"][pred.experiment] = pred

        for sid in samples_order:
            entry = by_sample[sid]
            row: list[Any] = [sid, entry["code"], entry["expected_label"]]
            for exp in experiments_order:
                p = entry["experiments"].get(exp)
                if p is None:
                    row.extend([None, None, None])
                else:
                    row.extend([p.predicted_label, p.raw_response, p.parse_status])
            ws.append(row)

        _apply_autofilter_and_widths(ws, headers, wide_columns=wide_cols)

    # 2. Resumo_Metricas tab
    resumo_name = _sanitize_excel_sheet_name("Resumo_Metricas", used_sheet_names)
    resumo_ws = wb.create_sheet(title=resumo_name)
    resumo_headers = [
        "experiment",
        "code_smell",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "auc_score",
        "tp",
        "fp",
        "tn",
        "fn",
        "total_samples",
        "valid_samples",
        "error_samples",
    ]
    _style_header_and_freeze(resumo_ws, resumo_headers)

    for exp, smell_map in report.results.items():
        ordered = [s for s in smell_map.keys() if s != "ALL"]
        if "ALL" in smell_map:
            ordered.append("ALL")
        for smell in ordered:
            m = smell_map[smell]
            resumo_ws.append(
                [
                    exp,
                    smell,
                    m.accuracy,
                    m.precision,
                    m.recall,
                    m.f1_score,
                    m.auc_score,
                    m.tp,
                    m.fp,
                    m.tn,
                    m.fn,
                    m.total_samples,
                    m.valid_samples,
                    m.error_samples,
                ]
            )
    _apply_autofilter_and_widths(resumo_ws, resumo_headers)

    # 3. Custos_e_Tempo tab (separated from prediction responses)
    custos_name = _sanitize_excel_sheet_name("Custos_e_Tempo", used_sheet_names)
    custos_ws = wb.create_sheet(title=custos_name)
    custos_headers = [
        "experiment",
        "code_smell",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "estimated_calls",
        "cost_usd",
        "total_time_seconds",
        "avg_latency_seconds",
    ]
    _style_header_and_freeze(custos_ws, custos_headers)

    by_exp_smell = report.telemetry.get("by_experiment_smell", {})
    by_exp = report.telemetry.get("by_experiment", {})
    for exp in report.results.keys():
        smell_tel_map = by_exp_smell.get(exp, {})
        for smell, tel in smell_tel_map.items():
            custos_ws.append(
                [
                    exp,
                    smell,
                    tel.input_tokens,
                    tel.output_tokens,
                    tel.total_tokens,
                    tel.estimated_calls,
                    tel.cost_usd,
                    tel.total_time_seconds,
                    tel.avg_latency_seconds,
                ]
            )
        exp_tel = by_exp.get(exp)
        if exp_tel is not None:
            custos_ws.append(
                [
                    exp,
                    "ALL",
                    exp_tel.input_tokens,
                    exp_tel.output_tokens,
                    exp_tel.total_tokens,
                    exp_tel.estimated_calls,
                    exp_tel.cost_usd,
                    exp_tel.total_time_seconds,
                    exp_tel.avg_latency_seconds,
                ]
            )

    overall: TelemetrySummary = report.telemetry["overall"]
    custos_ws.append(
        [
            "TOTAL",
            "ALL",
            overall.input_tokens,
            overall.output_tokens,
            overall.total_tokens,
            overall.estimated_calls,
            overall.cost_usd,
            overall.total_time_seconds,
            overall.avg_latency_seconds,
        ]
    )
    _apply_autofilter_and_widths(custos_ws, custos_headers)

    wb.save(path)
    return path


def export_run_artifacts(
    *,
    run_dir: RunDirectory,
    predictions: Sequence[InstancePrediction],
    report: MetricsReport,
) -> dict[str, Path]:
    """Export all canonical output artifacts for a run into its RunDirectory."""
    predictions_csv = export_predictions_csv(predictions, run_dir.predictions_path)
    metrics_json = export_metrics_json(report, run_dir.metrics_path)
    summary_csv = export_summary_table_csv(report, run_dir.summary_path)
    xlsx = export_run_xlsx(predictions, report, run_dir.xlsx_path)
    return {
        "predictions_csv": predictions_csv,
        "metrics_json": metrics_json,
        "summary_csv": summary_csv,
        "xlsx": xlsx,
    }


def _assert_no_unredacted_secrets(obj: Any, path: str = "run_config") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{path}.{k}"
            if is_sensitive_key(str(k)) and v not in (None, "", REDACTED_VALUE):
                raise ArtifactValidationError(f"Unredacted secret found in snapshot at '{full}'.")
            _assert_no_unredacted_secrets(v, full)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_unredacted_secrets(item, f"{path}[{idx}]")


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    return int(raw)


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    return float(raw)


def _parse_bool(raw: str | None) -> bool:
    if isinstance(raw, bool):
        return raw
    val = (raw or "").strip().lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no", ""):
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def validate_run_directory(run_dir: Path | str | RunDirectory) -> dict[str, Any]:
    """Validate presence and canonical conformance of all artifacts in a RunDirectory."""
    target_dir = run_dir.path if isinstance(run_dir, RunDirectory) else Path(run_dir)
    if not target_dir.is_dir():
        raise ArtifactValidationError(f"Run directory does not exist: {target_dir}")

    resolved_run_id = run_dir.run_id if isinstance(run_dir, RunDirectory) else target_dir.name
    config_path = target_dir / "run_config.yaml"
    predictions_path = target_dir / "predictions.csv"
    metrics_path = target_dir / "metrics.json"
    summary_path = target_dir / "summary_table.csv"
    xlsx_path = target_dir / f"{resolved_run_id}.xlsx"

    for label, p in (
        ("run_config.yaml", config_path),
        ("predictions.csv", predictions_path),
        ("metrics.json", metrics_path),
        ("summary_table.csv", summary_path),
        (f"{resolved_run_id}.xlsx", xlsx_path),
    ):
        if not p.is_file():
            raise ArtifactValidationError(f"Missing required run artifact '{label}' in {target_dir}.")

    # 1. Validate run_config.yaml
    try:
        config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ArtifactValidationError(f"Invalid run_config.yaml: {exc}") from exc
    if not isinstance(config_data, dict):
        raise ArtifactValidationError("run_config.yaml must contain a top-level mapping.")
    for req_key in ("schema_version", "track", "dataset", "run_id", "seed", "experiments", "code_smells", "llm"):
        if req_key not in config_data:
            raise ArtifactValidationError(f"Missing required key '{req_key}' in run_config.yaml.")
    _assert_no_unredacted_secrets(config_data)

    # 2. Validate predictions.csv
    parsed_predictions: list[InstancePrediction] = []
    try:
        with predictions_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != PREDICTIONS_COLUMNS:
                raise ArtifactValidationError(
                    f"predictions.csv columns mismatch: expected {PREDICTIONS_COLUMNS}, got {reader.fieldnames}."
                )
            for row in reader:
                parsed_predictions.append(
                    InstancePrediction(
                        sample_id=row["sample_id"],
                        track=row["track"],
                        dataset=row["dataset"],
                        experiment=row["experiment"],
                        code_smell=row["code_smell"],
                        model=row["model"],
                        expected_label=int(row["expected_label"]),
                        predicted_label=_parse_optional_int(row["predicted_label"]),
                        is_correct=_parse_optional_int(row["is_correct"]),
                        parse_status=row["parse_status"],
                        raw_response=row["raw_response"],
                        input_tokens=_parse_optional_int(row["input_tokens"]),
                        output_tokens=_parse_optional_int(row["output_tokens"]),
                        total_tokens=_parse_optional_int(row["total_tokens"]),
                        tokens_estimated=_parse_bool(row["tokens_estimated"]),
                        cost_usd=_parse_optional_float(row["cost_usd"]),
                        latency_seconds=_parse_optional_float(row["latency_seconds"]),
                    )
                )
        validate_predictions_batch(parsed_predictions)
    except (ValueError, KeyError, SchemaValidationError) as exc:
        raise ArtifactValidationError(f"Invalid predictions.csv: {exc}") from exc

    # 3. Validate metrics.json
    try:
        metrics_raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        report = MetricsReport.from_dict(metrics_raw)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, SchemaValidationError) as exc:
        raise ArtifactValidationError(f"Invalid metrics.json: {exc}") from exc

    # 4. Validate summary_table.csv
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        summary_reader = csv.DictReader(f)
        if tuple(summary_reader.fieldnames or ()) != SUMMARY_COLUMNS:
            raise ArtifactValidationError(
                f"summary_table.csv columns mismatch: expected {SUMMARY_COLUMNS}, got {summary_reader.fieldnames}."
            )
        summary_rows = list(summary_reader)
    expected_summary_count = sum(len(smells_map) for smells_map in report.results.values())
    if len(summary_rows) != expected_summary_count:
        raise ArtifactValidationError(
            f"summary_table.csv row count mismatch: expected {expected_summary_count}, got {len(summary_rows)}."
        )

    # 5. Validate <run_id>.xlsx
    try:
        wb = openpyxl.load_workbook(xlsx_path, read_only=True)
        try:
            sheet_names = list(wb.sheetnames)
            if any(len(name) > 31 for name in sheet_names):
                raise ArtifactValidationError("Excel workbook contains sheet name exceeding 31 characters.")
            if "Resumo_Metricas" not in sheet_names or "Custos_e_Tempo" not in sheet_names:
                raise ArtifactValidationError(
                    "Excel workbook must include 'Resumo_Metricas' and 'Custos_e_Tempo' sheets."
                )
            for name in sheet_names:
                if name in ("Resumo_Metricas", "Custos_e_Tempo"):
                    continue
                ws = wb[name]
                header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), None)
                headers = list(header_row or ())
                if headers[:3] != ["sample_id", "code", "expected_label"]:
                    raise ArtifactValidationError(
                        f"Excel sheet '{name}' has invalid base columns: {headers[:3]}."
                    )
                exp_cols = headers[3:]
                if not exp_cols or len(exp_cols) % 3 != 0:
                    raise ArtifactValidationError(
                        f"Excel sheet '{name}' must have (pred, response, status) columns per experiment."
                    )
                for idx in range(0, len(exp_cols), 3):
                    p_col, r_col, s_col = exp_cols[idx : idx + 3]
                    if not (
                        str(p_col).endswith("_pred")
                        and str(r_col).endswith("_response")
                        and str(s_col).endswith("_status")
                    ):
                        raise ArtifactValidationError(
                            f"Excel sheet '{name}' has unexpected experiment columns: {exp_cols[idx : idx + 3]}."
                        )
        finally:
            wb.close()
    except ArtifactValidationError:
        raise
    except Exception as exc:
        raise ArtifactValidationError(f"Invalid Excel workbook '{xlsx_path}': {exc}") from exc

    return {
        "run_id": resolved_run_id,
        "track": config_data["track"],
        "prediction_count": len(parsed_predictions),
        "summary_rows": len(summary_rows),
        "sheets": sheet_names,
    }
