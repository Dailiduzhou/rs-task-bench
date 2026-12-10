"""Configuration and exchange formats for the offline benchmark."""

from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PathType = Literal["direct_downlink", "onboard_compress", "onboard_filter"]
EnergySourceType = Literal["measured_external", "measured_onboard", "estimated"]
MeasurementMode = Literal["per_sample", "batch_loop"]
TaskType = Literal["object_detection", "classification"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-fA-F]{64}$")]
Probability = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExperimentConfig(Schema):
    name: str
    seed: int
    warmup_runs: Count
    repeat_runs: PositiveInt
    interleave_paths: bool
    cooldown_s: float = Field(ge=0)
    measurement_mode: Literal["per_sample", "batch_loop", "auto"]
    min_energy_window_ms: float = Field(gt=0)


class DatasetConfig(Schema):
    name: str
    source_url: str
    manifest_file: str
    verify_sha256: bool = True


class EvaluatorConfig(Schema):
    task_type: TaskType
    backend: Literal["builtin", "onnx", "torch"]
    model_path: str
    model_sha256: Digest
    conf_threshold: Probability
    iou_threshold: Probability
    compute_image_metrics: bool
    extra_params: dict[str, Any] = Field(default_factory=dict)


class PowerConfig(Schema):
    backend: Literal["external_csv", "rapl", "jetson_ina", "nvml", "estimated", "auto"]
    idle_baseline_s: float = Field(ge=0)
    sample_interval_ms: float = Field(gt=0)
    device_profile_file: str
    external_csv_path: str | None = None


class PipelineConfig(Schema):
    path_id: str = Field(min_length=1)
    type: PathType
    description: str
    params: dict[str, Any] = Field(default_factory=dict)


class BenchmarkConfig(Schema):
    experiment: ExperimentConfig
    dataset: DatasetConfig
    evaluator: EvaluatorConfig
    power: PowerConfig
    pipelines: list[PipelineConfig]

    @model_validator(mode="after")
    def validate_paths(self) -> Self:
        if len({p.path_id for p in self.pipelines}) != len(self.pipelines):
            raise ValueError("path_id must be unique")
        if not any(p.type == "direct_downlink" for p in self.pipelines):
            raise ValueError("at least one direct_downlink baseline is required")
        return self


class Device(Schema):
    hostname_alias: str
    hardware_model: str
    accelerator: str
    power_supply_note: str


class Meter(Schema):
    name: str
    measurement_scope: str
    nominal_sample_hz: float = Field(ge=0)
    calibration_note: str


class EstimationFallback(Schema):
    enabled_if_no_sensor: bool
    assumed_idle_power_w: float = Field(ge=0)
    assumed_active_power_w: float = Field(ge=0)
    source_note: str


class DeviceProfileConfig(Schema):
    device: Device
    meter: Meter
    estimation_fallback: EstimationFallback


def load_benchmark_config(path: Path | str) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_device_profile(path: Path | str) -> DeviceProfileConfig:
    return DeviceProfileConfig.model_validate(
        yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    )


class BoundingBox(Schema):
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(allow_inf_nan=False)
    y2: float = Field(allow_inf_nan=False)
    label: str = "target"
    score: Probability | None = None

    @model_validator(mode="after")
    def check_area(self) -> Self:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("bounding box must have positive area")
        return self


class SampleAnnotation(Schema):
    sample_id: str
    task_type: TaskType
    boxes: list[BoundingBox] = Field(default_factory=list)
    label: str | None = None
    has_target: bool


class ManifestRecord(Schema):
    sample_id: str = Field(min_length=1)
    image_relpath: str
    annotation_relpath: str
    sha256: Digest
    width: PositiveInt
    height: PositiveInt
    channels: PositiveInt
    has_target: bool
    gt_target_count: Count
    split_tag: str


class MeasurementRawRecord(Schema):
    CSV_COLUMNS: ClassVar[tuple[str, ...]]
    run_id: str
    timestamp_utc: str
    path_id: str
    path_type: PathType
    sample_id: str
    repeat_idx: int
    is_warmup: bool
    measurement_mode: MeasurementMode
    loop_count: PositiveInt
    transmitted: bool
    input_bytes: Count
    output_bytes: Count
    decode_ms: float
    compute_ms: float
    encode_ms: float
    latency_ms: float
    peak_rss_mb: float
    avg_power_w: float
    energy_total_j: float
    energy_incremental_j: float
    energy_source_type: EnergySourceType
    filter_score: Probability | None = None
    gt_target_count: Count
    tp: Count
    fp: Count
    fn: Count
    missed_positive_sample: bool
    psnr_db: float | None = None
    ssim: float | None = None
    status: str = Field(pattern=r"^(ok|error_[a-z0-9_]+)$")


class SampleProfileRecord(Schema):
    CSV_COLUMNS: ClassVar[tuple[str, ...]]
    sample_id: str
    path_id: str
    path_type: PathType
    transmitted: bool
    input_bytes: Count
    output_bytes: Count
    volume_reduction_pct: float
    latency_ms_median: float
    latency_ms_p95: float
    energy_total_j_median: float
    energy_incremental_j_median: float
    energy_source_type: EnergySourceType
    gt_target_count: Count
    tp: Count
    fp: Count
    fn: Count
    sample_f1: Probability
    missed_positive_sample: bool


MeasurementRawRecord.CSV_COLUMNS = tuple(MeasurementRawRecord.model_fields)
SampleProfileRecord.CSV_COLUMNS = tuple(SampleProfileRecord.model_fields)


class PathSummaryRecord(Schema):
    path_id: str
    path_type: PathType
    sample_count: Count
    transmitted_count: Count
    total_input_bytes: Count
    total_output_bytes: Count
    output_ratio: float
    volume_reduction_pct: float
    compression_ratio: float | None
    latency_ms_median: float
    latency_ms_p95: float
    energy_total_j: float
    energy_incremental_j: float
    energy_source_type: EnergySourceType
    tp: Count
    fp: Count
    fn: Count
    missed_positive_samples: Count
    precision: Probability
    recall: Probability
    f1: Probability
    map_at_50: Probability | None = None
    accuracy: Probability | None = None
    quality_retention_ratio: float | None


class SummaryReport(Schema):
    run_id: str
    paths: list[PathSummaryRecord]
    energy_source_label: str | None = None


class DatasetSnapshot(Schema):
    name: str
    manifest_sha256: Digest
    sample_count: Count
    positive_sample_count: Count
    total_gt_targets: Count


class RunMetadata(Schema):
    schema_version: str = "1.0"
    run_id: str
    generated_at_utc: str
    tool_version: str
    git_commit: str | None
    seed: int
    protocol: dict[str, Any]
    device: dict[str, Any]
    power_measurement: dict[str, Any]
    dataset_snapshot: DatasetSnapshot
    evaluator_snapshot: dict[str, Any]
    known_failures: list[dict[str, Any]]
