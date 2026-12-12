"""Unit and contract tests for configuration, deterministic seeding, secrets, and run directory."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from shared import ConfigValidationError, RunDirectoryError, SecretResolutionError
from shared.config import apply_seed, load_config, save_run_config
from shared.run_manager import create_run_directory, setup_run_logger
from shared.secrets import load_env_file, resolve_provider_secrets, sanitize_secrets


class TestConfigValidation:
    def test_load_valid_config(self, valid_att2_config_dict, write_yaml_config):
        cfg_path = write_yaml_config(valid_att2_config_dict)
        cfg = load_config(cfg_path)

        assert cfg.track == "attention_smelling2"
        assert cfg.dataset == "dacosx"
        assert cfg.run_id == "att2_smoke_test"
        assert cfg.seed == 42
        assert cfg.is_mock is True
        assert cfg.experiments == ["EXP1", "EXP2", "EXP3"]
        assert cfg.code_smells == [
            "Long Method",
            "Long Parameter List",
            "Multifaceted Abstraction",
        ]
        assert cfg.llm.backend == "mock"
        assert cfg.llm.model == "mock-gpt-4o"
        assert cfg.llm.max_output_tokens == 4096

    @pytest.mark.parametrize(
        "mutator, expected_field",
        [
            (lambda d: d.pop("seed"), "seed"),
            (lambda d: d.update({"seed": -1}), "seed"),
            (lambda d: d.update({"seed": True}), "seed"),
            (lambda d: d.update({"track": "unknown_track"}), "track"),
            (lambda d: d.update({"run_id": "../bad/path"}), "run_id"),
            (lambda d: d.update({"experiments": []}), "experiments"),
            (lambda d: d.update({"code_smells": []}), "code_smells"),
            (lambda d: d["llm"].update({"backend": "invalid_backend"}), "backend"),
            (lambda d: d["llm"].update({"max_output_tokens": 0}), "max_output_tokens"),
            (lambda d: d.update({"is_mock": False, "data": {}}), "data"),
        ],
    )
    def test_reject_invalid_configs(
        self,
        valid_att2_config_dict,
        write_yaml_config,
        mutator,
        expected_field,
    ):
        mutator(valid_att2_config_dict)
        cfg_path = write_yaml_config(valid_att2_config_dict, "invalid.yaml")
        with pytest.raises(ConfigValidationError) as exc_info:
            load_config(cfg_path)
        assert expected_field in str(exc_info.value)

    def test_reject_offline_config_without_raw_path(self, valid_att2_config_dict, write_yaml_config):
        valid_att2_config_dict["is_mock"] = True
        valid_att2_config_dict["data"] = {"source_url": "https://example.com/only-url.csv"}
        cfg_path = write_yaml_config(valid_att2_config_dict, "missing_raw_path.yaml")
        with pytest.raises(ConfigValidationError) as exc_info:
            load_config(cfg_path)
        assert "raw_path" in str(exc_info.value)

    def test_require_endpoint_url_for_jev_or_local(self, valid_att2_config_dict, write_yaml_config):
        valid_att2_config_dict["llm"]["backend"] = "jev"
        valid_att2_config_dict["llm"].pop("endpoint_url", None)
        cfg_path = write_yaml_config(valid_att2_config_dict, "missing_endpoint.yaml")
        with pytest.raises(ConfigValidationError) as exc_info:
            load_config(cfg_path)
        assert "endpoint_url" in str(exc_info.value)


class TestDeterministicSeed:
    def test_apply_seed_produces_repeatable_sequences(self):
        apply_seed(42)
        py_seq_1 = [random.randint(0, 10000) for _ in range(5)]
        np_seq_1 = np.random.randint(0, 10000, size=5).tolist()

        apply_seed(42)
        py_seq_2 = [random.randint(0, 10000) for _ in range(5)]
        np_seq_2 = np.random.randint(0, 10000, size=5).tolist()

        assert py_seq_1 == py_seq_2
        assert np_seq_1 == np_seq_2


class TestSecretsAndRedaction:
    def test_load_env_file_does_not_override_existing_env(self, tmp_path: Path, monkeypatch):
        env_file = tmp_path / ".env"
        env_file.write_text("AS_OPENAI_API_TOKEN=from-dotenv\nGEMINI_API_KEY=gemini-from-dotenv\n", encoding="utf-8")
        monkeypatch.setenv("AS_OPENAI_API_TOKEN", "from-shell")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        loaded = load_env_file(env_file)
        assert loaded is True
        import os

        assert os.environ["AS_OPENAI_API_TOKEN"] == "from-shell"
        assert os.environ["GEMINI_API_KEY"] == "gemini-from-dotenv"

    def test_resolve_openai_secret(self, clean_provider_env, monkeypatch):
        with pytest.raises(SecretResolutionError) as exc_info:
            resolve_provider_secrets("openai")
        assert "AS_OPENAI_API_TOKEN" in str(exc_info.value)

        monkeypatch.setenv("AS_OPENAI_API_TOKEN", "sk-secret-value")
        resolved = resolve_provider_secrets("openai")
        assert resolved["api_key"] == "sk-secret-value"

    def test_resolve_gemini_secret(self, clean_provider_env, monkeypatch):
        with pytest.raises(SecretResolutionError) as exc_info:
            resolve_provider_secrets("gemini")
        assert "GEMINI_API_KEY" in str(exc_info.value)

        monkeypatch.setenv("GEMINI_API_KEY", "gem-secret-value")
        resolved = resolve_provider_secrets("gemini")
        assert resolved["api_key"] == "gem-secret-value"

    def test_resolve_jev_and_local_secrets(self, clean_provider_env, monkeypatch):
        with pytest.raises(SecretResolutionError) as exc_info:
            resolve_provider_secrets("jev")
        assert "JEV_API_URL" in str(exc_info.value)

        # Endpoint URL from YAML satisfies requirement even without JEV_API_URL env
        resolved_from_arg = resolve_provider_secrets("local", endpoint_url="http://localhost:1234")
        assert resolved_from_arg["endpoint_url"] == "http://localhost:1234"
        assert resolved_from_arg["api_token"] is None

        monkeypatch.setenv("JEV_API_URL", "http://jev.local:8000")
        monkeypatch.setenv("JEV_API_TOKEN", "jev-tok")
        resolved_env = resolve_provider_secrets("jev")
        assert resolved_env["endpoint_url"] == "http://jev.local:8000"
        assert resolved_env["api_token"] == "jev-tok"

    def test_resolve_mock_requires_no_secrets(self, clean_provider_env):
        assert resolve_provider_secrets("mock") == {}

    def test_sanitize_secrets_preserves_token_counts_and_redacts_credentials(self):
        payload = {
            "llm": {
                "backend": "openai",
                "model": "gpt-4o",
                "max_output_tokens": 4096,
                "api_key": "sk-live-12345",
                "nested": {
                    "auth_token": "bearer-xyz",
                    "clientSecret": "shh",
                    "password": "pw",
                },
            },
            "input_tokens": 120,
        }
        sanitized = sanitize_secrets(payload)
        assert sanitized["llm"]["max_output_tokens"] == 4096
        assert sanitized["input_tokens"] == 120
        assert sanitized["llm"]["api_key"] == "***REDACTED***"
        assert sanitized["llm"]["nested"]["auth_token"] == "***REDACTED***"
        assert sanitized["llm"]["nested"]["clientSecret"] == "***REDACTED***"
        assert sanitized["llm"]["nested"]["password"] == "***REDACTED***"

    def test_save_run_config_redacts_secrets_and_adds_metadata(
        self,
        valid_att2_config_dict,
        write_yaml_config,
        tmp_path: Path,
    ):
        valid_att2_config_dict["llm"]["api_key"] = "super-secret-key"
        valid_att2_config_dict["hyperparameters"]["api_token"] = "secret-token-999"
        cfg = load_config(write_yaml_config(valid_att2_config_dict))

        run_dir = create_run_directory(
            output_root=tmp_path / "results",
            track=cfg.track,
            run_id=cfg.run_id,
        )
        snapshot_path = save_run_config(cfg, run_dir.path)

        raw_text = snapshot_path.read_text(encoding="utf-8")
        assert "super-secret-key" not in raw_text
        assert "secret-token-999" not in raw_text
        assert "***REDACTED***" in raw_text

        loaded = yaml.safe_load(raw_text)
        assert loaded["schema_version"] == "1.0.0"
        assert loaded["track"] == "attention_smelling2"
        assert loaded["seed"] == 42
        assert loaded["llm"]["max_output_tokens"] == 4096
        assert "created_at" in loaded


class TestRunDirectoryManager:
    def test_create_isolated_run_directory_and_prevent_silent_overwrite(self, tmp_path: Path):
        first = create_run_directory(tmp_path / "results", "attention_smelling2", "exp_run")
        assert first.path == tmp_path / "results" / "attention_smelling2" / "exp_run"
        assert first.path.is_dir()

        # Default collision_policy="suffix" creates non-destructive timestamped dir
        second = create_run_directory(tmp_path / "results", "attention_smelling2", "exp_run")
        assert second.path != first.path
        assert second.path.is_dir()
        assert second.run_id.startswith("exp_run_")

        # Explicit collision_policy="raise" fails fast
        with pytest.raises(RunDirectoryError):
            create_run_directory(
                tmp_path / "results",
                "attention_smelling2",
                "exp_run",
                collision_policy="raise",
            )

    def test_setup_run_logger_writes_to_isolated_log_file(self, tmp_path: Path):
        run_dir = create_run_directory(tmp_path / "results", "crowdsmelling", "log_run")
        logger = setup_run_logger(run_dir.log_path, logger_name="test.run.logger")
        logger.info("hello isolated log")
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)

        assert run_dir.log_path.is_file()
        assert "hello isolated log" in run_dir.log_path.read_text(encoding="utf-8")
        assert isinstance(logger, logging.Logger)
