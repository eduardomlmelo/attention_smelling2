"""Offline tests for token estimation fallback, latency/run timing, and schema integration."""

from __future__ import annotations

from pathlib import Path

from shared import (
    DataConfig,
    ExperimentConfig,
    InstancePrediction,
    LLMConfig,
    MetricsReport,
    SmellExperimentMetrics,
    TelemetrySummary,
    create_run_directory,
    export_run_artifacts,
    save_run_config,
    validate_run_directory,
)
from shared.backends import (
    JevLocalBackend,
    MockBackend,
    OpenAIBackend,
    RunTelemetryTracker,
    create_backend,
    estimate_tokens,
    resolve_token_usage,
)
from tests.conftest import FakeHTTPResponse


class _StepClock:
    """Deterministic monotonic clock returning scripted timestamps."""

    def __init__(self, times: list[float]) -> None:
        self._times = list(times)
        self._last = times[-1] if times else 0.0

    def __call__(self) -> float:
        if self._times:
            self._last = self._times.pop(0)
        return self._last


def test_estimate_tokens_is_deterministic_and_handles_empty() -> None:
    """estimate_tokens returns 0 for empty/whitespace and deterministic ceil(len/4) otherwise."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("   \n\t ") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("public class Foo {}") == estimate_tokens("public class Foo {}")


def test_resolve_token_usage_native_vs_partial_vs_missing() -> None:
    """Native complete usage keeps tokens_estimated=False; partial or missing sets True."""
    # 1. Full native counts
    in_tok, out_tok, tot_tok, est = resolve_token_usage(
        input_text="hello world",
        output_text="ok",
        native_input_tokens=42,
        native_output_tokens=7,
        native_total_tokens=49,
    )
    assert (in_tok, out_tok, tot_tok, est) == (42, 7, 49, False)

    # 2. Completely omitted native usage
    in_tok, out_tok, tot_tok, est = resolve_token_usage(
        input_text="12345678",  # 2 tokens
        output_text="1234",     # 1 token
    )
    assert (in_tok, out_tok, tot_tok, est) == (2, 1, 3, True)

    # 3. Partial: only input_tokens and total_tokens provided
    in_tok, out_tok, tot_tok, est = resolve_token_usage(
        input_text="ignored",
        output_text="some text",
        native_input_tokens=10,
        native_output_tokens=None,
        native_total_tokens=15,
    )
    assert (in_tok, out_tok, tot_tok, est) == (10, 5, 15, True)

    # 4. Partial: only input_tokens provided (no output, no total)
    in_tok, out_tok, tot_tok, est = resolve_token_usage(
        input_text="ignored",
        output_text="12345678",  # 2 tokens
        native_input_tokens=10,
        native_output_tokens=None,
        native_total_tokens=None,
    )
    assert (in_tok, out_tok, tot_tok, est) == (10, 2, 12, True)


def test_empty_response_records_zero_output_tokens_and_latency(make_fake_session) -> None:
    """Empty model output sets status='empty', output_tokens=0 (when omitted), and preserves latency."""
    clock = _StepClock([10.0, 10.25])
    session = make_fake_session(
        [
            FakeHTTPResponse(
                status_code=200,
                json_data={"model": "local-m", "choices": [{"message": {"content": "   "}}]},
            )
        ]
    )
    backend = JevLocalBackend(
        endpoint_url="http://localhost:1234",
        model="local-m",
        session=session,
        clock=clock,
    )
    resp = backend.generate("12345678")
    assert resp.status == "empty"
    assert resp.text == ""
    assert resp.telemetry.input_tokens == 2
    assert resp.telemetry.output_tokens == 0
    assert resp.telemetry.total_tokens == 2
    assert resp.telemetry.tokens_estimated is True
    assert resp.telemetry.cost_usd == 0.0
    assert resp.telemetry.latency_seconds == 0.25


def test_run_telemetry_tracker_aggregates_calls_and_errors(make_fake_session) -> None:
    """RunTelemetryTracker sums tokens, costs, estimated flags, latency, and total_time_seconds."""
    tracker_clock = _StepClock([0.0, 100.0, 105.5])  # init=0.0, __enter__=100.0, __exit__=105.5 -> 5.5s
    call_clock = _StepClock([0.0, 0.2, 1.0, 1.4, 2.0, 2.3])

    session = make_fake_session(
        [
            # Call 1: native usage
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": '{"classification": "True"}'}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                },
            ),
            # Call 2: missing usage -> fallback estimator with tokens_estimated=True
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": "12345678"}}],  # 2 tokens
                },
            ),
            # Call 3: HTTP 400 error -> api_error, latency=0.3s, doesn't corrupt token/cost totals
            FakeHTTPResponse(status_code=400, text="Bad Request"),
        ]
    )

    with RunTelemetryTracker(clock=tracker_clock) as tracker:
        backend = OpenAIBackend(
            api_key="sk-test-1234",
            model="gpt-4o-mini",
            max_retries=0,
            session=session,
            telemetry_tracker=tracker,
            clock=call_clock,
        )
        r1 = backend.generate("12345678")  # native 100 + 20
        r2 = backend.generate("12345678")  # estimated 2 + 2
        r3 = backend.generate("12345678")  # api_error

    assert r1.telemetry.tokens_estimated is False
    assert r2.telemetry.tokens_estimated is True
    assert r3.status == "api_error"
    assert r3.telemetry.latency_seconds == 0.3

    snap = tracker.snapshot()
    assert snap.total_calls == 3
    assert snap.successful_calls == 2
    assert snap.failed_calls == 1
    assert snap.estimated_calls == 1
    assert snap.unpriced_calls == 1
    assert snap.input_tokens == 102
    assert snap.output_tokens == 22
    assert snap.total_tokens == 124
    assert snap.tokens_estimated is True
    assert snap.total_time_seconds == 5.5
    assert snap.avg_latency_seconds == 0.3  # (0.2 + 0.4 + 0.3) / 3

    expected_cost = round((100 * 0.15 + 20 * 0.60) / 1e6 + (2 * 0.15 + 2 * 0.60) / 1e6, 12)
    assert snap.cost_usd == expected_cost

    summary = tracker.to_telemetry_summary()
    assert isinstance(summary, TelemetrySummary)
    assert summary.total_tokens == 124
    assert summary.estimated_calls == 1
    assert summary.cost_usd == expected_cost
    assert summary.total_time_seconds == 5.5


def test_zero_call_run_produces_valid_telemetry_summary() -> None:
    """A run with zero completed calls produces valid zeroed TelemetrySummary."""
    clock = _StepClock([0.0, 50.0, 51.25])
    with RunTelemetryTracker(clock=clock) as tracker:
        pass
    snap = tracker.snapshot()
    assert snap.total_calls == 0
    assert snap.input_tokens == 0
    assert snap.output_tokens == 0
    assert snap.total_tokens == 0
    assert snap.tokens_estimated is False
    assert snap.cost_usd == 0.0
    assert snap.total_time_seconds == 1.25
    assert snap.avg_latency_seconds is None

    summary = tracker.to_telemetry_summary()
    assert summary.avg_latency_seconds is None
    assert summary.total_time_seconds == 1.25


def test_integration_with_canonical_001_schemas_and_exporters(
    tmp_path: Path,
    valid_att2_config_dict: dict,
) -> None:
    """LLMResponse telemetry and RunTelemetryTracker map directly to InstancePrediction and MetricsReport."""
    cfg_dict = dict(valid_att2_config_dict)
    cfg_dict["output_root"] = str(tmp_path / "results")
    cfg_dict["experiments"] = ["EXP1"]
    cfg_dict["code_smells"] = ["Long Method"]

    tracker = RunTelemetryTracker()
    backend: MockBackend = create_backend(  # type: ignore[assignment]
        LLMConfig(
            backend="mock",
            model="mock-v1",
            extra={"mock_response": "YES", "mock_omit_usage": True},
        ),
        telemetry_tracker=tracker,
        seed=42,
    )

    resp = backend.generate("public void bigMethod() {}")
    tracker.finish()

    pred = InstancePrediction(
        sample_id="LM_001",
        track="attention_smelling2",
        dataset="dacosx",
        experiment="EXP1",
        code_smell="Long Method",
        model=resp.model,
        code="public void bigMethod() {}",
        expected_label=1,
        predicted_label=1,
        is_correct=1,
        parse_status="ok",
        raw_response=resp.text,
        input_tokens=resp.telemetry.input_tokens,
        output_tokens=resp.telemetry.output_tokens,
        total_tokens=resp.telemetry.total_tokens,
        tokens_estimated=resp.telemetry.tokens_estimated,
        cost_usd=resp.telemetry.cost_usd,
        latency_seconds=resp.telemetry.latency_seconds,
    )

    summary = tracker.to_telemetry_summary()
    smell_metrics = SmellExperimentMetrics(
        accuracy=1.0,
        precision=1.0,
        recall=1.0,
        f1_score=1.0,
        auc_score=None,
        tp=1,
        fp=0,
        tn=0,
        fn=0,
        total_samples=1,
        valid_samples=1,
        error_samples=0,
    )
    report = MetricsReport(
        schema_version="1.0.0",
        run_id="mock_telemetry_integration",
        track="attention_smelling2",
        dataset="dacosx",
        backend="mock",
        model="mock-v1",
        seed=42,
        is_mock=True,
        created_at="2026-12-13T12:00:00+00:00",
        results={"EXP1": {"Long Method": smell_metrics, "ALL": smell_metrics}},
        telemetry={
            "overall": summary,
            "by_experiment": {"EXP1": summary},
            "by_experiment_smell": {"EXP1": {"Long Method": summary}},
        },
    )

    run_dir = create_run_directory(tmp_path / "results", "attention_smelling2", "mock_telemetry_integration")
    save_run_config(
        ExperimentConfig(
            track="attention_smelling2",
            dataset="dacosx",
            run_id="mock_telemetry_integration",
            seed=42,
            is_mock=True,
            experiments=["EXP1"],
            code_smells=["Long Method"],
            data=DataConfig(raw_path="data/raw/MasterDataset.csv"),
            llm=LLMConfig(backend="mock", model="mock-v1"),
            output_root=str(tmp_path / "results"),
        ),
        run_dir.path,
    )
    export_run_artifacts(run_dir=run_dir, predictions=[pred], report=report)
    validate_run_directory(run_dir)
