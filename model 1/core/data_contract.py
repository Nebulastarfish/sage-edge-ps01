"""Strict data contract, dataclasses, and schema validators for SAGE-EDGE."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterable


class EnergySource(str, Enum):
    """Allowed provenance values for energy and telemetry metrics."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    SIMULATED = "simulated"
    UNAVAILABLE = "unavailable"


VALID_ENERGY_SOURCES: frozenset[str] = frozenset(item.value for item in EnergySource)
VALID_PRECISIONS: frozenset[str] = frozenset({"fp32", "fp16", "int8", "mixed"})
VALID_QUANT_GRANULARITIES: frozenset[str] = frozenset(
    {"none", "per_tensor", "per_channel", "per_layer_mixed"}
)

MANIFEST_CANDIDATE_FIELDS: tuple[str, ...] = (
    "candidate_id",
    "architecture_id",
    "compression_level",
    "compression_method",
    "precision",
    "quant_granularity",
    "fine_tuned",
    "artifact_path",
    "artifact_size_kb",
    "tensor_memory_kb",
    "mac_count",
    "compression_ratio_vs_fp32",
    "sha256_short",
    "validation_accuracy_pct",
    "test_accuracy_pct",
    "median_latency_ms",
    "p95_latency_ms",
    "peak_memory_mb",
    "mae_vs_fp32",
    "cosine_sim_vs_fp32",
    "saturation_pct",
    "energy_per_inference_mj",
    "energy_source",
    "benchmark_run_id",
    "layers_meta",
)

RUNTIME_EVENT_FIELDS: tuple[str, ...] = (
    "timestamp",
    "profile_id",
    "policy_id",
    "cpu_percent",
    "memory_used_mb",
    "memory_available_mb",
    "process_rss_mb",
    "request_queue_length",
    "deadline_ms",
    "memory_budget_kb",
    "energy_budget_mj",
    "previous_candidate_id",
    "selected_candidate_id",
    "architecture_id",
    "precision",
    "compression_method",
    "switch_reason",
    "switch_success",
    "error_message",
    "live_inference_ms",
    "live_sample_batch_acc_pct",
    "energy_source",
    "decision_trigger",
    "profile_provenance",
    "latency_provenance",
    "previous_test_accuracy_pct",
    "selected_test_accuracy_pct",
    "accuracy_delta_pp",
)

INFERENCE_RECORD_FIELDS: tuple[str, ...] = (
    "request_id",
    "timestamp",
    "candidate_id",
    "input_reference",
    "batch_size",
    "prediction",
    "confidence",
    "latency_ms",
    "status",
    "error_message",
    "device_id",
)

BENCHMARK_RECORD_FIELDS: tuple[str, ...] = (
    "benchmark_run_id",
    "timestamp",
    "device_id",
    "software_versions",
    "candidate_id",
    "profile_id",
    "warmup_runs",
    "measured_runs",
    "accuracy_pct",
    "median_latency_ms",
    "p95_latency_ms",
    "throughput_per_sec",
    "peak_memory_mb",
    "deadline_miss_count",
    "energy_per_inference_mj",
    "energy_source",
)


@dataclass(frozen=True)
class CandidateRecord:
    """Single registered model candidate in candidate_manifest.json."""

    candidate_id: str
    architecture_id: str
    compression_level: str
    compression_method: str
    precision: str
    quant_granularity: str
    fine_tuned: bool
    artifact_path: str
    artifact_size_kb: float
    tensor_memory_kb: float
    mac_count: int
    compression_ratio_vs_fp32: float
    sha256_short: str
    validation_accuracy_pct: float
    test_accuracy_pct: float
    median_latency_ms: float
    p95_latency_ms: float
    peak_memory_mb: float
    mae_vs_fp32: float
    cosine_sim_vs_fp32: float
    saturation_pct: float
    energy_per_inference_mj: float
    energy_source: str
    benchmark_run_id: str
    layers_meta: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        validate_candidate_record(payload)
        return payload


@dataclass(frozen=True)
class RuntimeEvent:
    """Single adaptation/inference event appended to runtime_events.jsonl."""

    timestamp: str
    profile_id: str
    policy_id: str
    cpu_percent: float
    memory_used_mb: float
    memory_available_mb: float
    process_rss_mb: float
    request_queue_length: int
    deadline_ms: float
    memory_budget_kb: float
    energy_budget_mj: float
    previous_candidate_id: str | None
    selected_candidate_id: str | None
    architecture_id: str | None
    precision: str | None
    compression_method: str | None
    switch_reason: str
    switch_success: bool
    error_message: str | None
    live_inference_ms: float | None
    live_sample_batch_acc_pct: float | None
    energy_source: str
    decision_trigger: str
    profile_provenance: str
    latency_provenance: str
    previous_test_accuracy_pct: float | None
    selected_test_accuracy_pct: float
    accuracy_delta_pp: float | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        validate_runtime_event(payload)
        return payload


@dataclass(frozen=True)
class InferenceRecord:
    """Single real inference request record."""

    request_id: str
    timestamp: str
    candidate_id: str | None
    input_reference: str
    batch_size: int
    prediction: list[int] | int | None
    confidence: list[float] | float | None
    latency_ms: float | None
    status: str  # "ok" | "error"
    error_message: str | None
    device_id: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        validate_inference_record(payload)
        return payload


@dataclass(frozen=True)
class BenchmarkRecord:
    """Controlled benchmark run summary record."""

    benchmark_run_id: str
    timestamp: str
    device_id: str
    software_versions: dict[str, str]
    candidate_id: str
    profile_id: str
    warmup_runs: int
    measured_runs: int
    accuracy_pct: float
    median_latency_ms: float
    p95_latency_ms: float
    throughput_per_sec: float
    peak_memory_mb: float
    deadline_miss_count: int
    energy_per_inference_mj: float
    energy_source: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        validate_benchmark_record(payload)
        return payload


def _require_exact_fields(
    record: dict[str, Any], expected_fields: Iterable[str], label: str
) -> None:
    expected = set(expected_fields)
    actual = set(record.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(
            f"{label} schema mismatch. missing={missing}, extra={extra}"
        )


def validate_energy_source(value: str) -> None:
    """Validate provenance energy_source against strict enum."""
    if value not in VALID_ENERGY_SOURCES:
        raise ValueError(
            f"Invalid energy_source={value!r}. Expected one of {sorted(VALID_ENERGY_SOURCES)}"
        )


def validate_candidate_record(record: dict[str, Any]) -> None:
    """Validate a candidate manifest entry against the SAGE-EDGE data contract."""
    _require_exact_fields(record, MANIFEST_CANDIDATE_FIELDS, "CandidateRecord")
    if not isinstance(record["layers_meta"], list) or any(
        not isinstance(layer, dict) for layer in record["layers_meta"]
    ):
        raise ValueError("layers_meta must be a list of layer metadata objects")
    validate_energy_source(str(record["energy_source"]))
    if record["precision"] not in VALID_PRECISIONS:
        raise ValueError(f"Invalid precision={record['precision']!r}")
    if record["quant_granularity"] not in VALID_QUANT_GRANULARITIES:
        raise ValueError(f"Invalid quant_granularity={record['quant_granularity']!r}")
    if not isinstance(record["fine_tuned"], bool):
        raise ValueError("fine_tuned must be a boolean")
    for numeric_key in (
        "artifact_size_kb",
        "tensor_memory_kb",
        "compression_ratio_vs_fp32",
        "validation_accuracy_pct",
        "test_accuracy_pct",
        "median_latency_ms",
        "p95_latency_ms",
        "peak_memory_mb",
        "mae_vs_fp32",
        "cosine_sim_vs_fp32",
        "saturation_pct",
        "energy_per_inference_mj",
    ):
        if float(record[numeric_key]) < 0 and numeric_key != "cosine_sim_vs_fp32":
            raise ValueError(f"{numeric_key} must be non-negative")


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate top-level candidate_manifest.json structure."""
    if "candidates" not in manifest or not isinstance(manifest["candidates"], list):
        raise ValueError("Manifest must contain a 'candidates' list")
    seen_ids: set[str] = set()
    for item in manifest["candidates"]:
        validate_candidate_record(item)
        cid = item["candidate_id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate_id in manifest: {cid}")
        seen_ids.add(cid)


def validate_runtime_event(event: dict[str, Any]) -> None:
    """Validate a runtime event record against the SAGE-EDGE data contract."""
    _require_exact_fields(event, RUNTIME_EVENT_FIELDS, "RuntimeEvent")
    validate_energy_source(str(event["energy_source"]))
    if event["latency_provenance"] not in {"manifest", "measured"}:
        raise ValueError("latency_provenance must be manifest or measured")
    if event["profile_provenance"] not in {"simulated", "operator_provided", "live_observed"}:
        raise ValueError("Invalid profile_provenance")
    if event["previous_test_accuracy_pct"] is not None and not 0 <= float(event["previous_test_accuracy_pct"]) <= 100:
        raise ValueError("previous_test_accuracy_pct must be between 0 and 100")
    if not 0 <= float(event["selected_test_accuracy_pct"]) <= 100:
        raise ValueError("selected_test_accuracy_pct must be between 0 and 100")
    if not isinstance(event["switch_success"], bool):
        raise ValueError("switch_success must be a boolean")
    if event["precision"] is not None and event["precision"] not in VALID_PRECISIONS:
        raise ValueError(f"Invalid event precision={event['precision']!r}")


def validate_inference_record(record: dict[str, Any]) -> None:
    """Validate an InferenceRecord against the SAGE-EDGE data contract."""
    _require_exact_fields(record, INFERENCE_RECORD_FIELDS, "InferenceRecord")
    if record["status"] not in {"ok", "error"}:
        raise ValueError(f"Invalid inference status={record['status']!r}")
    if int(record["batch_size"]) < 0:
        raise ValueError("batch_size must be >= 0")


def validate_benchmark_record(record: dict[str, Any]) -> None:
    """Validate a BenchmarkRecord against the SAGE-EDGE data contract."""
    _require_exact_fields(record, BENCHMARK_RECORD_FIELDS, "BenchmarkRecord")
    validate_energy_source(str(record["energy_source"]))
    if int(record["measured_runs"]) <= 0:
        raise ValueError("measured_runs must be > 0")
