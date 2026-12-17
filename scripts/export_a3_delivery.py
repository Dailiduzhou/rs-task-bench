"""Validate one A3 audit and export the paired A4 tables offline."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, mkdtemp

from rs_bench.aggregator import csv_records
from rs_bench.evaluator import compute_sample_f1
from rs_bench.models import MeasurementRawRecord, RunMetadata, SampleProfileRecord

# Frozen manifest order. Only the tests read manifest_a3_20.csv.
FROZEN_TASKS = (
    "S2V_0002",
    "S2V_0004",
    "S2V_0005",
    "S2V_0008",
    "S2V_0015",
    "S2V_0016",
    "S2V_0018",
    "S2V_0022",
    "S2V_0024",
    "S2V_0030",
    "S2V_0037",
    "S2V_0038",
    "S2V_0039",
    "S2V_0043",
    "S2V_0044",
    "S2V_0045",
    "S2V_0050",
    "S2V_0054",
    "S2V_0055",
    "S2V_0059",
)
DATASET = {
    "name": "sen2ms_open_water_vessel_a3_20",
    "manifest_sha256": "b409ed5b21c5af28e9d271c79a8b2b5c956fdfbaa9a78dbc3386a18a841c3341",
    "sample_count": len(FROZEN_TASKS),
    "positive_sample_count": 10,
    "total_gt_targets": 11,
}
PROTOCOL = {"seed": 42, "warmup_runs": 1, "repeat_runs": 3, "interleave_paths": True}
EVALUATOR = {
    "task_type": "object_detection",
    "backend": "builtin",
    "model_path": "data/models/sen2ms_ship_detector_frozen.json",
    "model_sha256": "886cfbcfe6a5599d299e2b2a4f4a1e7d660b262177c6d6599d91fc15a955a000",
    "conf_threshold": 0.40,
    "iou_threshold": 0.50,
}
PIPELINES = (
    {"path_id": "direct_png", "type": "direct_downlink", "params": {"format": "png"}},
    {
        "path_id": "compress_jpeg_q60",
        "type": "onboard_compress",
        "params": {"codec": "jpeg", "quality": 60},
    },
)
MODES = {p["path_id"]: p["type"] for p in PIPELINES}
COST_FILE = "task_costs.csv"
REPEAT_FILE = "latency_repeatability.csv"
COST_COLUMNS = (
    "run_id",
    "task_id",
    "processing_mode",
    "transmitted",
    "input_bytes",
    "output_bytes",
    "latency_s",
    "quality_f1",
    "gt_target_count",
    "tp",
    "fp",
    "fn",
    "energy_j",
    "energy_source_type",
)
REPEAT_COLUMNS = (
    "run_id",
    "task_id",
    "processing_mode",
    "repeat_count",
    "latency_min_s",
    "latency_median_s",
    "latency_max_s",
    "latency_range_over_median_pct",
)
OBSERVATIONS = (
    "path_type",
    "transmitted",
    "input_bytes",
    "output_bytes",
    "gt_target_count",
    "tp",
    "fp",
    "fn",
    "missed_positive_sample",
)


def read_metadata(path: Path) -> RunMetadata:
    meta = RunMetadata.model_validate_json(path.read_bytes(), strict=True)
    if not meta.run_id.strip():
        raise ValueError(f"{path}: expected a nonempty run_id")
    if meta.seed != PROTOCOL["seed"]:
        raise ValueError(f"{path}: expected seed=42")
    for section, actual, expected in (
        ("dataset_snapshot", meta.dataset_snapshot.model_dump(), DATASET),
        ("protocol", meta.protocol, PROTOCOL),
        ("evaluator_snapshot", meta.evaluator_snapshot, EVALUATOR),
    ):
        for field, value in expected.items():
            observed = actual.get(field)
            if type(observed) is not type(value) or observed != value:
                raise ValueError(f"{path}: expected {section}.{field}={value!r}")
    pipelines = meta.protocol.get("pipelines")
    if not isinstance(pipelines, list) or len(pipelines) != len(PIPELINES):
        raise ValueError(f"{path}: protocol.pipelines must contain exactly two paths")
    for index, expected in enumerate(PIPELINES):
        pipeline = pipelines[index]
        if (
            not isinstance(pipeline, dict)
            or {key: value for key, value in pipeline.items() if key != "description"} != expected
            or any(
                type(pipeline["params"][key]) is not type(value)
                for key, value in expected["params"].items()
            )
        ):
            raise ValueError(f"{path}: expected protocol.pipelines[{index}]={expected!r}")
    if meta.power_measurement.get("energy_source_type") != "estimated":
        raise ValueError(f"{path}: energy_source_type must be estimated")
    if meta.known_failures:
        raise ValueError(f"{path}: known_failures includes {meta.known_failures[0]}")
    return meta


def read_groups(path: Path, run_id: str):
    groups = defaultdict(dict)
    for number, data in enumerate(csv_records(path, MeasurementRawRecord.CSV_COLUMNS), 2):
        # Failed measurements can be sparse. Report their status before parsing numbers.
        if data["status"] != "ok":
            raise ValueError(
                f"{path}:{number}: {data['sample_id']}/{data['path_id']} status={data['status']}"
            )
        row = MeasurementRawRecord.model_validate(data)
        key = row.sample_id, row.path_id
        if row.run_id != run_id:
            raise ValueError(f"{path}:{number}: run_id differs from metadata")
        if row.energy_source_type != "estimated":
            raise ValueError(f"{path}:{number}: energy_source_type must be estimated")
        if row.is_warmup != (row.repeat_idx == 0) or row.repeat_idx in groups[key]:
            raise ValueError(f"{key}: invalid or duplicate repeat_idx={row.repeat_idx}")
        for field in (
            "decode_ms",
            "compute_ms",
            "encode_ms",
            "latency_ms",
            "energy_total_j",
            "energy_incremental_j",
        ):
            value = getattr(row, field)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}: invalid {field} at repeat_idx={row.repeat_idx}")
        total = row.decode_ms + row.compute_ms + row.encode_ms
        if not math.isclose(row.latency_ms, total, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"{key}: latency_ms differs from decode_ms + compute_ms + encode_ms "
                f"at repeat_idx={row.repeat_idx}"
            )
        groups[key][row.repeat_idx] = row
    return groups


def read_profiles(path: Path):
    profiles = {}
    for data in csv_records(path, SampleProfileRecord.CSV_COLUMNS):
        profile = SampleProfileRecord.model_validate(data)
        key = profile.sample_id, profile.path_id
        if key in profiles:
            raise ValueError(f"{path}: duplicate profile {key}")
        if not profile.sample_id.strip() or MODES.get(profile.path_id) != profile.path_type:
            raise ValueError(f"{path}: invalid sample or path {key}")
        if profile.energy_source_type != "estimated":
            raise ValueError(f"{path}: {key} energy_source_type must be estimated")
        if not profile.transmitted or not profile.input_bytes or not profile.output_bytes:
            raise ValueError(f"{key}: expected a transmitted payload")
        if profile.gt_target_count != profile.tp + profile.fn or profile.missed_positive_sample:
            raise ValueError(f"{key}: inconsistent detection counts or missed_positive_sample")
        if profile.sample_f1 != compute_sample_f1(profile.tp, profile.fp, profile.fn):
            raise ValueError(f"{key}: sample_f1 differs from detection counts")
        profiles[key] = profile
    return profiles


def validate_group(profile: SampleProfileRecord, rounds: dict[int, MeasurementRawRecord]):
    key = profile.sample_id, profile.path_id
    if rounds.keys() != {0, 1, 2, 3}:
        raise ValueError(f"{key}: expected warmup 0 and repeats 1,2,3, got {sorted(rounds)}")
    for idx, row in rounds.items():
        for field in OBSERVATIONS:
            if getattr(row, field) != getattr(profile, field):
                raise ValueError(f"{key}: {field} differs from profile at repeat_idx={idx}")

    formal = [rounds[i] for i in (1, 2, 3)]
    for field in ("latency_ms", "energy_total_j", "energy_incremental_j"):
        actual = median(getattr(row, field) for row in formal)
        if actual != getattr(profile, f"{field}_median"):
            raise ValueError(f"{key}: {field}_median differs from formal measurements")
    return sorted(row.latency_ms for row in formal)


def build_tables(run_dir: Path):
    meta = read_metadata(run_dir / "device_and_run_metadata.json")
    groups = read_groups(run_dir / "measurements_raw.csv", meta.run_id)
    profiles = read_profiles(run_dir / "sample_profiles.csv")
    expected = {(task, mode) for task in FROZEN_TASKS for mode in MODES}
    for name, table in (("profiles", profiles), ("raw", groups)):
        if table.keys() != expected:
            raise ValueError(
                f"{name}: missing or unexpected pairs {sorted(expected ^ table.keys())}"
            )

    counts = [profiles[task, "direct_png"].gt_target_count for task in FROZEN_TASKS]
    if sum(count > 0 for count in counts) != meta.dataset_snapshot.positive_sample_count:
        raise ValueError("profiles: positive_sample_count differs from dataset_snapshot")
    if sum(counts) != meta.dataset_snapshot.total_gt_targets:
        raise ValueError("profiles: total_gt_targets differs from dataset_snapshot")

    costs, repeats = [], []
    for task in FROZEN_TASKS:
        direct, compressed = (profiles[task, mode] for mode in MODES)
        if (direct.input_bytes, direct.gt_target_count) != (
            compressed.input_bytes,
            compressed.gt_target_count,
        ):
            raise ValueError(f"{task}: input_bytes or gt_target_count differs between modes")
        for p in (direct, compressed):
            times = validate_group(p, groups[task, p.path_id])
            key = meta.run_id, task, p.path_id
            costs.append(
                (
                    *key,
                    p.transmitted,
                    p.input_bytes,
                    p.output_bytes,
                    p.latency_ms_median / 1000,
                    p.sample_f1,
                    p.gt_target_count,
                    p.tp,
                    p.fp,
                    p.fn,
                    p.energy_total_j_median,
                    p.energy_source_type,
                )
            )
            if task in FROZEN_TASKS[:5]:
                low, middle, high = times
                if middle == 0:
                    raise ValueError(f"{key}: zero median latency, repeatability is undefined")
                repeats.append(
                    (
                        *key,
                        len(times),
                        low / 1000,
                        middle / 1000,
                        high / 1000,
                        (high - low) / middle * 100,
                    )
                )
    return costs, repeats


def export_delivery(run_dir: Path) -> None:
    try:
        for name in ("device_and_run_metadata.json", "measurements_raw.csv", "sample_profiles.csv"):
            if (run_dir / name).is_symlink():
                raise ValueError(f"{name}: expected an audit file inside the run directory")
        costs, repeats = build_tables(run_dir)
    except (OSError, ValueError, csv.Error) as exc:
        # A failed re-export must not present a previous run's tables as current.
        previous = [run_dir / name for name in (COST_FILE, REPEAT_FILE)]
        stale = [path for path in previous if not path.is_symlink() and path.is_file()]
        if stale:
            backup = Path(mkdtemp(prefix="invalid-delivery-", dir=run_dir))
            for path in stale:
                path.rename(backup / path.name)
            raise ValueError(f"{exc}. Previous delivery moved to {backup}") from exc
        raise
    tables = (
        (REPEAT_FILE, REPEAT_COLUMNS, repeats),
        (COST_FILE, COST_COLUMNS, costs),
    )
    with TemporaryDirectory(dir=run_dir) as tmp:
        for name, header, rows in tables:
            with (Path(tmp) / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
        for name, _, _ in tables:
            (Path(tmp) / name).replace(run_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        export_delivery(args.run_dir)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(f"A3 delivery rejected: {exc}")


if __name__ == "__main__":
    main()
