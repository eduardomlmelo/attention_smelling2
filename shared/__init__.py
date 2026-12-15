"""
Shared reproducible experiment infrastructure for attention_smelling2 and crowdsmelling.
"""

from __future__ import annotations

SCHEMA_VERSION = "1.0.0"

VALID_TRACKS: tuple[str, ...] = ("attention_smelling2", "crowdsmelling")
VALID_BACKENDS: tuple[str, ...] = ("openai", "gemini", "jev", "local", "mock")
VALID_PARSE_STATUSES: tuple[str, ...] = ("ok", "parse_error", "empty", "api_error")
VALID_ERROR_POLICIES: tuple[str, ...] = ("exclude_invalid", "treat_as_incorrect")
VALID_CORRECTION_METHODS: tuple[str, ...] = ("holm", "bonferroni", "none")
VALID_MCNEMAR_MODES: tuple[str, ...] = ("auto", "exact", "asymptotic")
VALID_POSTHOC_POLICIES: tuple[str, ...] = ("always", "if_cochran_significant")
VALID_COMPARISON_AXES: tuple[str, ...] = (
    "by_model",
    "by_experiment",
    "by_model_experiment",
    "custom",
)
VALID_TEST_STATUSES: tuple[str, ...] = (
    "executed",
    "skipped_insufficient_runs",
    "skipped_cochran_not_significant",
    "insufficient_samples",
    "degenerate_perfect_agreement",
)
SENSITIVE_KEY_PATTERNS: tuple[str, ...] = (
    "token",
    "key",
    "secret",
    "password",
    "authorization",
    "credential",
)


class SharedFoundationError(Exception):
    """Base exception for shared experiment infrastructure."""


class ConfigValidationError(SharedFoundationError):
    """Raised when experiment YAML configuration is missing or invalid."""


class SecretResolutionError(SharedFoundationError):
    """Raised when required provider credentials are missing or invalid."""


class RunDirectoryError(SharedFoundationError):
    """Raised when creating or managing an isolated run directory fails."""


class SchemaValidationError(SharedFoundationError):
    """Raised when canonical prediction or metrics schemas are violated."""


class ArtifactValidationError(SharedFoundationError):
    """Raised when generated run artifacts fail contract verification."""


class BackendError(SharedFoundationError):
    """Base exception for the unified LLM backend layer."""


class BackendConfigError(BackendError):
    """Raised when LLM backend configuration or parameters are invalid."""


class PricingConfigError(BackendError):
    """Raised when the versioned pricing table is missing, malformed, or invalid."""


class StatisticalAnalysisError(SharedFoundationError):
    """Raised when paired alignment or statistical test execution fails validation."""


from shared.config import (  # noqa: E402
    DataConfig,
    ExperimentConfig,
    LLMConfig,
    apply_seed,
    load_config,
    save_run_config,
)
from shared.exporters import (  # noqa: E402
    PREDICTIONS_COLUMNS,
    SUMMARY_COLUMNS,
    export_metrics_json,
    export_predictions_csv,
    export_run_artifacts,
    export_run_xlsx,
    export_summary_table_csv,
    validate_run_directory,
)
from shared.run_manager import (  # noqa: E402
    RunDirectory,
    create_run_directory,
    setup_run_logger,
)
from shared.samples import (  # noqa: E402
    PreparedSample,
    build_deterministic_sample_id,
    normalize_code_smell_key,
)
from shared.schemas import (  # noqa: E402
    InstancePrediction,
    MetricsReport,
    SmellExperimentMetrics,
    TelemetrySummary,
    validate_predictions_batch,
)
from shared.secrets import (  # noqa: E402
    REDACTED_VALUE,
    is_sensitive_key,
    load_env_file,
    resolve_provider_secrets,
    sanitize_secrets,
)
from shared.backends import (  # noqa: E402
    CallTelemetry,
    LLMBackend,
    LLMRequest,
    LLMResponse,
    PricingTable,
    RunTelemetryTracker,
    create_backend,
    create_backend_from_yaml,
)
from shared.metrics import (  # noqa: E402
    aggregate_telemetry,
    build_metrics_report,
    compute_smell_metrics,
)
from shared.parser import (  # noqa: E402
    ParseResult,
    build_instance_prediction,
    parse_binary_response,
    parse_llm_response,
)
from shared.statistical_tests import (  # noqa: E402
    AlignedPairedDataset,
    AlignmentSummary,
    CochranQResult,
    McNemarResult,
    ScopeStatisticalResult,
    StatisticalTestsReport,
    align_paired_predictions,
    load_predictions_csv,
    run_cochran_q,
    run_mcnemar_pair,
    run_mcnemar_pairwise,
    run_statistical_analysis,
)
from shared.stats_exporters import (  # noqa: E402
    STATISTICAL_TESTS_CSV_COLUMNS,
    export_statistical_artifacts,
    export_statistical_tests_csv,
    export_statistical_tests_json,
)

__all__ = [
    "SCHEMA_VERSION",
    "VALID_TRACKS",
    "VALID_BACKENDS",
    "VALID_PARSE_STATUSES",
    "VALID_ERROR_POLICIES",
    "VALID_CORRECTION_METHODS",
    "VALID_MCNEMAR_MODES",
    "VALID_POSTHOC_POLICIES",
    "VALID_COMPARISON_AXES",
    "VALID_TEST_STATUSES",
    "SENSITIVE_KEY_PATTERNS",
    "REDACTED_VALUE",
    "SharedFoundationError",
    "ConfigValidationError",
    "SecretResolutionError",
    "RunDirectoryError",
    "SchemaValidationError",
    "ArtifactValidationError",
    "BackendError",
    "BackendConfigError",
    "PricingConfigError",
    "StatisticalAnalysisError",
    "DataConfig",
    "LLMConfig",
    "ExperimentConfig",
    "load_config",
    "apply_seed",
    "save_run_config",
    "load_env_file",
    "resolve_provider_secrets",
    "is_sensitive_key",
    "sanitize_secrets",
    "RunDirectory",
    "create_run_directory",
    "setup_run_logger",
    "PreparedSample",
    "build_deterministic_sample_id",
    "normalize_code_smell_key",
    "InstancePrediction",
    "SmellExperimentMetrics",
    "TelemetrySummary",
    "MetricsReport",
    "validate_predictions_batch",
    "PREDICTIONS_COLUMNS",
    "SUMMARY_COLUMNS",
    "export_predictions_csv",
    "export_metrics_json",
    "export_summary_table_csv",
    "export_run_xlsx",
    "export_run_artifacts",
    "validate_run_directory",
    "CallTelemetry",
    "LLMBackend",
    "LLMRequest",
    "LLMResponse",
    "PricingTable",
    "RunTelemetryTracker",
    "create_backend",
    "create_backend_from_yaml",
    "ParseResult",
    "parse_binary_response",
    "parse_llm_response",
    "build_instance_prediction",
    "compute_smell_metrics",
    "aggregate_telemetry",
    "build_metrics_report",
    "AlignmentSummary",
    "AlignedPairedDataset",
    "CochranQResult",
    "McNemarResult",
    "ScopeStatisticalResult",
    "StatisticalTestsReport",
    "load_predictions_csv",
    "align_paired_predictions",
    "run_cochran_q",
    "run_mcnemar_pair",
    "run_mcnemar_pairwise",
    "run_statistical_analysis",
    "STATISTICAL_TESTS_CSV_COLUMNS",
    "export_statistical_tests_json",
    "export_statistical_tests_csv",
    "export_statistical_artifacts",
]
