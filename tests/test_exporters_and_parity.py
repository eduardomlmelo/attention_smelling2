"""Contract tests for canonical CSV/JSON/XLSX exporters and cross-track parity."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import openpyxl
import pytest

from shared.config import apply_seed, load_config, save_run_config
from shared.exporters import (
    PREDICTIONS_COLUMNS,
    SUMMARY_COLUMNS,
    export_run_artifacts,
)
from shared.run_manager import create_run_directory
from shared.schemas import InstancePrediction, MetricsReport
from tests.conftest import build_sample_metrics_report_dict


class TestExportersContract:
    def test_export_predictions_metrics_summary_and_xlsx(
        self,
        valid_att2_config_dict,
        write_yaml_config,
        sample_att2_prediction_dicts,
        tmp_path: Path,
    ):
        cfg = load_config(write_yaml_config(valid_att2_config_dict))
        apply_seed(cfg.seed)
        run_dir = create_run_directory(tmp_path / "results", cfg.track, cfg.run_id)
        save_run_config(cfg, run_dir.path)

        predictions = [InstancePrediction.from_dict(d) for d in sample_att2_prediction_dicts]
        report = MetricsReport.from_dict(
            build_sample_metrics_report_dict(
                track=cfg.track,
                dataset=cfg.dataset,
                run_id=run_dir.run_id,
                backend=cfg.llm.backend,
                model=cfg.llm.model,
                smells=cfg.code_smells,
                is_mock=cfg.is_mock,
            )
        )

        artifacts = export_run_artifacts(run_dir=run_dir, predictions=predictions, report=report)

        # 1. All canonical files exist
        assert artifacts["predictions_csv"].is_file()
        assert artifacts["metrics_json"].is_file()
        assert artifacts["summary_csv"].is_file()
        assert artifacts["xlsx"].is_file()
        assert artifacts["xlsx"].name == f"{run_dir.run_id}.xlsx"

        # 2. predictions.csv column order & multiline quoting integrity
        with artifacts["predictions_csv"].open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        assert tuple(rows[0]) == PREDICTIONS_COLUMNS
        assert len(rows) == 1 + len(predictions)

        # 3. summary_table.csv column order & clean numeric rows
        with artifacts["summary_csv"].open("r", encoding="utf-8", newline="") as f:
            summary_rows = list(csv.DictReader(f))
        assert tuple(summary_rows[0].keys()) == SUMMARY_COLUMNS
        # 3 experiments * (3 smells + ALL) = 12 rows
        assert len(summary_rows) == 12
        assert any(r["experiment"] == "EXP1" and r["code_smell"] == "ALL" for r in summary_rows)

        # 4. metrics.json structure
        metrics_data = json.loads(artifacts["metrics_json"].read_text(encoding="utf-8"))
        assert metrics_data["schema_version"] == "1.0.0"
        assert metrics_data["track"] == "attention_smelling2"
        assert "EXP1" in metrics_data["results"]
        assert "ALL" in metrics_data["results"]["EXP1"]
        assert "overall" in metrics_data["telemetry"]
        assert "by_experiment" in metrics_data["telemetry"]
        assert "by_experiment_smell" in metrics_data["telemetry"]

        # 5. Individual Excel (<run_id>.xlsx) sheets and clean columns
        wb = openpyxl.load_workbook(artifacts["xlsx"])
        assert wb.sheetnames == [
            "Long Method",
            "Long Parameter List",
            "Multifaceted Abstraction",
            "Resumo_Metricas",
            "Custos_e_Tempo",
        ]

        lm_ws = wb["Long Method"]
        lm_headers = [cell.value for cell in lm_ws[1]]
        assert lm_headers == [
            "sample_id",
            "code",
            "expected_label",
            "exp1_pred",
            "exp1_response",
            "exp1_status",
            "exp2_pred",
            "exp2_response",
            "exp2_status",
            "exp3_pred",
            "exp3_response",
            "exp3_status",
        ]
        assert lm_ws.freeze_panes == "A2"
        assert lm_ws.auto_filter.ref is not None
        assert lm_ws.max_row == 3  # header + 2 samples

        # Verify Resumo_Metricas and Custos_e_Tempo are separate tabs
        resumo_headers = [cell.value for cell in wb["Resumo_Metricas"][1]]
        assert resumo_headers == [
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
        custos_headers = [cell.value for cell in wb["Custos_e_Tempo"][1]]
        assert custos_headers == [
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
        # Last row of Custos_e_Tempo is overall TOTAL
        custos_ws = wb["Custos_e_Tempo"]
        last_row_values = [cell.value for cell in custos_ws[custos_ws.max_row]]
        assert last_row_values[0] == "TOTAL"
        assert last_row_values[1] == "ALL"

    def test_sanitizes_long_smell_names_for_excel_31_char_limit(
        self,
        valid_att2_config_dict,
        write_yaml_config,
        sample_att2_prediction_dicts,
        tmp_path: Path,
    ):
        long_smell = "Very Long Code Smell Name Exceeding Thirty One Characters"
        valid_att2_config_dict["code_smells"] = [long_smell]
        cfg = load_config(write_yaml_config(valid_att2_config_dict))
        run_dir = create_run_directory(tmp_path / "results", cfg.track, cfg.run_id)
        save_run_config(cfg, run_dir.path)

        preds = []
        for item in sample_att2_prediction_dicts:
            if item["code_smell"] == "Long Method":
                clone = dict(item)
                clone["code_smell"] = long_smell
                preds.append(InstancePrediction.from_dict(clone))

        report = MetricsReport.from_dict(
            build_sample_metrics_report_dict(
                track=cfg.track,
                dataset=cfg.dataset,
                run_id=run_dir.run_id,
                backend=cfg.llm.backend,
                model=cfg.llm.model,
                smells=[long_smell],
            )
        )
        artifacts = export_run_artifacts(run_dir=run_dir, predictions=preds, report=report)
        wb = openpyxl.load_workbook(artifacts["xlsx"])
        assert all(len(name) <= 31 for name in wb.sheetnames)


class TestCrossTrackParityAndValidator:
    def test_top_level_shared_imports_and_parity_across_tracks(
        self,
        valid_att2_config_dict,
        valid_crowd_config_dict,
        write_yaml_config,
        sample_att2_prediction_dicts,
        sample_crowd_prediction_dicts,
        tmp_path: Path,
    ):
        from shared import (
            ArtifactValidationError,
            apply_seed,
            create_run_directory,
            export_run_artifacts,
            load_config,
            resolve_provider_secrets,
            save_run_config,
            validate_run_directory,
        )

        assert resolve_provider_secrets("mock") == {}

        tracks_payload = [
            (valid_att2_config_dict, sample_att2_prediction_dicts, "att2.yaml"),
            (valid_crowd_config_dict, sample_crowd_prediction_dicts, "crowd.yaml"),
        ]
        validated_summaries = []

        for cfg_dict, pred_dicts, fname in tracks_payload:
            cfg = load_config(write_yaml_config(cfg_dict, fname))
            apply_seed(cfg.seed)
            run_dir = create_run_directory(tmp_path / "results", cfg.track, cfg.run_id)
            save_run_config(cfg, run_dir.path)

            preds = [InstancePrediction.from_dict(d) for d in pred_dicts]
            report = MetricsReport.from_dict(
                build_sample_metrics_report_dict(
                    track=cfg.track,
                    dataset=cfg.dataset,
                    run_id=run_dir.run_id,
                    backend=cfg.llm.backend,
                    model=cfg.llm.model,
                    smells=cfg.code_smells,
                    is_mock=cfg.is_mock,
                )
            )
            export_run_artifacts(run_dir=run_dir, predictions=preds, report=report)
            summary = validate_run_directory(run_dir)
            validated_summaries.append(summary)

        assert validated_summaries[0]["track"] == "attention_smelling2"
        assert validated_summaries[1]["track"] == "crowdsmelling"
        assert validated_summaries[0]["prediction_count"] == validated_summaries[1]["prediction_count"]

        # Tampering with summary_table.csv must fail validation
        tampered_dir = tmp_path / "results" / "crowdsmelling" / "crowd_smoke_test"
        (tampered_dir / "summary_table.csv").unlink()
        with pytest.raises(ArtifactValidationError):
            validate_run_directory(tampered_dir)

