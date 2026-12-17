import csv
import json
import random
import runpy
import subprocess
import sys
from pathlib import Path
from statistics import median

import pytest

from rs_bench.aggregator import AggregationError, summarize_run
from rs_bench.dataset import verify_dataset_and_models, verify_file_sha256
from rs_bench.models import MeasurementRawRecord, load_benchmark_config, load_device_profile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/public_vessel"
MANIFEST = DATA / "manifest_a3_20.csv"
DIGEST = "b409ed5b21c5af28e9d271c79a8b2b5c956fdfbaa9a78dbc3386a18a841c3341"
FIRST_FIVE = ["S2V_0002", "S2V_0004", "S2V_0005", "S2V_0008", "S2V_0015"]
MODES = ["direct_png", "compress_jpeg_q60"]
SCRIPT = ROOT / "scripts/export_a3_delivery.py"
exporter = runpy.run_path(str(SCRIPT))
export_delivery = exporter["export_delivery"]
RAW = "measurements_raw.csv"
META = "device_and_run_metadata.json"
PROFILES = "sample_profiles.csv"
COSTS = "task_costs.csv"
REPEATS = "latency_repeatability.csv"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_frozen_a3_inputs():
    source = read_rows(DATA / "manifest.csv")
    rng = random.Random(42)
    positives = rng.sample([r for r in source if r["has_target"] == "true"], 10)
    negatives = rng.sample([r for r in source if r["has_target"] == "false"], 10)
    rows = read_rows(MANIFEST)
    assert list(rows[0]) == list(source[0])
    assert rows == sorted(positives + negatives, key=lambda row: row["sample_id"])
    ids = [row["sample_id"] for row in rows]
    assert len(ids) == len(set(ids)) == 20
    assert tuple(ids) == exporter["FROZEN_TASKS"]
    assert ids[:5] == FIRST_FIVE
    config = load_benchmark_config(ROOT / "configs/benchmark_a3.yaml")
    snapshot = verify_dataset_and_models(config, ROOT)
    assert snapshot.manifest_sha256 == DIGEST
    assert (snapshot.sample_count, snapshot.positive_sample_count) == (20, 10)
    checksums = (DATA / "annotations_a3_20.sha256").read_text().splitlines()
    for row, line in zip(rows, checksums, strict=True):
        digest, name = line.split("  ")
        assert name == row["annotation_relpath"]
        verify_file_sha256(DATA / name, digest, row["sample_id"])


def test_a3_config():
    public = load_benchmark_config(ROOT / "configs/benchmark_public_vessel.yaml")
    cfg = load_benchmark_config(ROOT / "configs/benchmark_a3.yaml")
    assert ROOT / cfg.dataset.manifest_file == MANIFEST
    assert cfg.dataset.verify_sha256 and cfg.dataset.source_url == public.dataset.source_url
    assert [p.path_id for p in cfg.pipelines] == MODES
    assert cfg.pipelines == [p for p in public.pipelines if p.path_id in MODES]
    assert cfg.evaluator == public.evaluator
    assert (cfg.evaluator.conf_threshold, cfg.evaluator.iou_threshold) == (0.40, 0.50)
    assert cfg.experiment.model_dump(exclude={"name"}) == public.experiment.model_dump(
        exclude={"name"}
    ) | {"seed": 42, "warmup_runs": 1, "repeat_runs": 3, "interleave_paths": True}
    assert cfg.power == public.power.model_copy(
        update={"backend": "estimated", "device_profile_file": "configs/device_profile_a3.yaml"}
    )
    profile = load_device_profile(ROOT / cfg.power.device_profile_file)
    assert "unspecified" not in profile.model_dump_json()
    assert "i5-1135G7" in profile.device.hardware_model
    assert profile.device.accelerator == "none" and "AC" in profile.device.power_supply_note
    power = profile.estimation_fallback
    assert (power.assumed_idle_power_w, power.assumed_active_power_w) == (3.0, 6.5)
    assert "未在此设备实测" in power.source_note


@pytest.fixture
def audit(tmp_path):
    # Synthetic measurements, in reverse task order. Never open a benchmark output.
    cfg = load_benchmark_config(ROOT / "configs/benchmark_a3.yaml")
    rows = []
    for i, sample in enumerate(reversed(read_rows(MANIFEST))):
        gt = int(sample["gt_target_count"])
        for j, mode in enumerate(cfg.pipelines):
            for idx, t in enumerate((9999, 14, 10, 12)):
                latency = t + i + j / 2
                rows.append(
                    {
                        "run_id": "synthetic",
                        "timestamp_utc": "now",
                        "path_id": mode.path_id,
                        "path_type": mode.type,
                        "sample_id": sample["sample_id"],
                        "repeat_idx": idx,
                        "is_warmup": idx == 0,
                        "measurement_mode": "per_sample",
                        "loop_count": 1,
                        "transmitted": True,
                        "input_bytes": 4500 + i,
                        "output_bytes": (4500 if j == 0 else 950) + i,
                        "decode_ms": latency,
                        "compute_ms": 0,
                        "encode_ms": 0,
                        "latency_ms": latency,
                        "peak_rss_mb": 20,
                        "avg_power_w": 6.5,
                        "energy_total_j": latency * 0.0065,
                        "energy_incremental_j": latency * 0.0035,
                        "energy_source_type": "estimated",
                        "gt_target_count": gt,
                        "tp": int(gt > 0),
                        "fp": j,
                        "fn": max(0, gt - 1),
                        "missed_positive_sample": False,
                        "status": "ok",
                    }
                )
    write_rows(tmp_path / RAW, rows, MeasurementRawRecord.CSV_COLUMNS)
    metadata = {
        "run_id": "synthetic",
        "generated_at_utc": "now",
        "seed": 42,
        "tool_version": "test",
        "git_commit": None,
        "protocol": cfg.experiment.model_dump()
        | {"pipelines": [p.model_dump() for p in cfg.pipelines]},
        "device": {},
        "power_measurement": {"energy_source_type": "estimated"},
        "dataset_snapshot": {
            "name": cfg.dataset.name,
            "sample_count": 20,
            "positive_sample_count": 10,
            "total_gt_targets": 11,
            "manifest_sha256": DIGEST,
        },
        "evaluator_snapshot": cfg.evaluator.model_dump(),
        "known_failures": [],
    }
    (tmp_path / META).write_text(json.dumps(metadata))
    summary_dir = tmp_path / "summary"
    summarize_run(tmp_path / RAW, tmp_path / META, summary_dir)
    (summary_dir / PROFILES).rename(tmp_path / PROFILES)
    return tmp_path


def test_delivery_cli_and_repeatability(audit):
    inputs = {name: (audit / name).read_bytes() for name in (RAW, PROFILES, META)}
    subprocess.run([sys.executable, SCRIPT, "--run-dir", audit], check=True, cwd=audit)
    assert all((audit / name).read_bytes() == data for name, data in inputs.items())
    raw, profiles, costs, repeats = [
        read_rows(audit / name) for name in (RAW, PROFILES, COSTS, REPEATS)
    ]
    assert ",".join(costs[0]) == (
        "run_id,task_id,processing_mode,transmitted,input_bytes,output_bytes,latency_s,"
        "quality_f1,gt_target_count,tp,fp,fn,energy_j,energy_source_type"
    )
    assert ",".join(repeats[0]) == (
        "run_id,task_id,processing_mode,repeat_count,latency_min_s,latency_median_s,"
        "latency_max_s,latency_range_over_median_pct"
    )
    keys = [(r["run_id"], r["task_id"], r["processing_mode"]) for r in costs]
    assert len(keys) == len(set(keys)) == 40
    assert keys == [
        ("synthetic", s["sample_id"], mode) for s in read_rows(MANIFEST) for mode in MODES
    ]
    assert [(r["task_id"], r["processing_mode"]) for r in repeats] == [
        (task, mode) for task in FIRST_FIVE for mode in MODES
    ]
    summary = json.loads((audit / "summary/summary.json").read_text())
    assert summary["energy_source_label"] == "[ESTIMATED]"
    summary_rows = read_rows(audit / "summary/summary_table.csv")
    assert {r["energy_source_label"] for r in summary_rows} == {"[ESTIMATED]"}
    for table in (raw, profiles, costs, summary["paths"], summary_rows):
        assert {r["energy_source_type"] for r in table} == {"estimated"}
    by_pair = {(p["sample_id"], p["path_id"]): p for p in profiles}
    for i, (cost, key) in enumerate(zip(costs, keys, strict=True)):
        profile = by_pair[key[1:]]
        group = [r for r in raw if (r["run_id"], r["sample_id"], r["path_id"]) == key]
        assert len(group) == 4 and all(r["status"] == "ok" for r in group)
        formal = [r for r in group if r["is_warmup"] == "False"]
        assert len(formal) == 3
        assert max(float(r["latency_ms"]) for r in group) >= 9999
        times = [float(r["latency_ms"]) / 1000 for r in formal]
        assert (
            float(cost["latency_s"]) == float(profile["latency_ms_median"]) / 1000 == median(times)
        )
        assert (
            float(cost["energy_j"])
            == float(profile["energy_total_j_median"])
            == median(float(r["energy_total_j"]) for r in formal)
        )
        tp, fp, fn = (int(formal[0][field]) for field in ("tp", "fp", "fn"))
        denominator = 2 * tp + fp + fn
        expected_f1 = 2 * tp / denominator if denominator else 1.0
        assert float(cost["quality_f1"]) == float(profile["sample_f1"]) == expected_f1
        for field in (
            "transmitted",
            "input_bytes",
            "output_bytes",
            "gt_target_count",
            "tp",
            "fp",
            "fn",
        ):
            assert all(cost[field] == profile[field] == row[field] for row in group)
        if key[1] in FIRST_FIVE:
            row = repeats[i]
            assert row["run_id"] == key[0] and row["repeat_count"] == "3"
            assert float(row["latency_min_s"]) == min(times)
            assert float(row["latency_median_s"]) == median(times)
            assert float(row["latency_max_s"]) == max(times)
            assert float(row["latency_range_over_median_pct"]) == pytest.approx(
                (max(times) - min(times)) / median(times) * 100
            )


def assert_rejected(audit, match):
    inputs = {name: (audit / name).read_bytes() for name in (RAW, PROFILES, META)}
    with pytest.raises(ValueError, match=match):
        export_delivery(audit)
    assert all((audit / name).read_bytes() == data for name, data in inputs.items())
    assert not (audit / COSTS).exists() and not (audit / REPEATS).exists()


@pytest.mark.parametrize(
    "name,index,field,value,match",
    [
        (RAW, 0, "status", "error_decode", "error_decode"),
        (RAW, 3, "status", "error_oom", "error_oom"),
        (RAW, 2, "run_id", "other", "run_id"),
        (RAW, 3, "repeat_idx", 2, "duplicate"),
        (RAW, 0, "is_warmup", False, "repeat_idx"),
        (RAW, 0, "energy_source_type", "measured_onboard", "energy_source_type"),
        (RAW, 2, "energy_source_type", "measured_external", "energy_source_type"),
        (PROFILES, 1, "energy_source_type", "measured_onboard", "energy_source_type"),
        (PROFILES, 0, "latency_ms_median", 9999, "latency_ms_median"),
        (PROFILES, 0, "energy_total_j_median", 123, "energy_total_j_median"),
        (PROFILES, 0, "sample_f1", 0.25, "sample_f1"),
        (RAW, 2, "output_bytes", 123, "output_bytes"),
        (RAW, 2, "fp", 123, "fp"),
        (RAW, 2, "latency_ms", "nan", "latency_ms"),
        (RAW, 0, "decode_ms", "nan", "invalid decode_ms"),
        (RAW, 1, "compute_ms", "inf", "invalid compute_ms"),
        (RAW, 2, "encode_ms", -1, "invalid encode_ms"),
    ],
)
def test_invalid_observations(audit, name, index, field, value, match):
    rows = read_rows(audit / name)
    rows[index][field] = value
    write_rows(audit / name, rows)
    assert_rejected(audit, match)
    if name == RAW and field == "energy_source_type" and index == 2:
        with pytest.raises(AggregationError, match="mixed energy_source_type"):
            summarize_run(audit / RAW, audit / META, audit / "mixed")


@pytest.mark.parametrize(
    "name,index,match",
    [
        (RAW, 0, "warmup"),
        (RAW, 3, "repeats"),
        (PROFILES, 0, "pairs"),
        (PROFILES, None, "duplicate"),
    ],
)
def test_incomplete_or_duplicate(audit, name, index, match):
    rows = read_rows(audit / name)
    if index is None:
        rows.append(rows[0])
    else:
        rows.pop(index)
    write_rows(audit / name, rows)
    assert_rejected(audit, match)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("power_measurement", "energy_source_type", "measured_external"),
        ("dataset_snapshot", "name", "other"),
        ("dataset_snapshot", "manifest_sha256", "0" * 64),
        ("dataset_snapshot", "sample_count", 19),
        ("dataset_snapshot", "positive_sample_count", 9),
        ("dataset_snapshot", "total_gt_targets", 12),
        ("evaluator_snapshot", "task_type", "classification"),
        ("evaluator_snapshot", "backend", "onnx"),
        ("evaluator_snapshot", "model_path", "other.json"),
        ("evaluator_snapshot", "model_sha256", "0" * 64),
        ("evaluator_snapshot", "conf_threshold", 0.41),
        ("evaluator_snapshot", "iou_threshold", 0.51),
        ("protocol", "seed", 43),
        ("protocol", "interleave_paths", False),
        ("protocol", "interleave_paths", 1),
        ("protocol", "repeat_runs", 5),
        ("protocol", "warmup_runs", 3),
        ("protocol", "warmup_runs", True),
        ("protocol", "pipelines", None),
        ("protocol", "pipelines", [None, {}]),
    ],
)
def test_invalid_metadata(audit, section, field, value):
    metadata = json.loads((audit / META).read_text())
    metadata[section][field] = value
    (audit / META).write_text(json.dumps(metadata))
    assert_rejected(audit, field)


def test_invalid_run_seed(audit):
    metadata = json.loads((audit / META).read_text())
    metadata["seed"] = 43
    (audit / META).write_text(json.dumps(metadata))
    assert_rejected(audit, "seed")


@pytest.mark.parametrize("change", ["quality", "float", "extra_param", "order", "missing", "extra"])
def test_invalid_pipelines(audit, change):
    metadata = json.loads((audit / META).read_text())
    pipelines = metadata["protocol"]["pipelines"]
    if change == "quality":
        pipelines[1]["params"]["quality"] = 61
    elif change == "float":
        pipelines[1]["params"]["quality"] = 60.0
    elif change == "extra_param":
        pipelines[0]["params"]["extra"] = True
    elif change == "order":
        pipelines.reverse()
    elif change == "missing":
        del pipelines[0]["params"]
    else:
        pipelines.append(pipelines[0])
    (audit / META).write_text(json.dumps(metadata))
    assert_rejected(audit, "pipelines")


def test_pipeline_description_is_not_identity(audit):
    metadata = json.loads((audit / META).read_text())
    metadata["protocol"]["pipelines"][0]["description"] = "updated"
    (audit / META).write_text(json.dumps(metadata))
    export_delivery(audit)


def test_replaced_task_in_both_inputs(audit):
    for name in (RAW, PROFILES):
        rows = read_rows(audit / name)
        for row in rows:
            if row["sample_id"] == FIRST_FIVE[0]:
                row["sample_id"] = "S2V_9999"
        write_rows(audit / name, rows)
    assert_rejected(audit, "S2V_9999")


@pytest.mark.parametrize(
    "task,match", [("S2V_0059", "positive_sample_count"), ("S2V_0002", "total_gt_targets")]
)
def test_inconsistent_dataset_counts(audit, task, match):
    for name in (RAW, PROFILES):
        rows = read_rows(audit / name)
        for row in rows:
            if row["sample_id"] == task:
                row.update(gt_target_count=1, tp=0, fn=1)
                if name == PROFILES:
                    row["sample_f1"] = 0
        write_rows(audit / name, rows)
    assert_rejected(audit, match)


def test_nonmedian_latency_must_match_components(audit):
    rows = read_rows(audit / RAW)
    for row in rows:
        if row["sample_id"] == FIRST_FIVE[0] and row["repeat_idx"] == "1":
            row["latency_ms"] = 100
    write_rows(audit / RAW, rows)
    assert_rejected(audit, "latency_ms differs")


def test_consistent_extreme_latency_is_preserved(audit):
    rows = read_rows(audit / RAW)
    for row in rows:
        if row["sample_id"] == FIRST_FIVE[0] and row["repeat_idx"] == "1":
            row.update(
                decode_ms=0.1, compute_ms=0.2, encode_ms=99999.70000000001, latency_ms=100000
            )
    write_rows(audit / RAW, rows)
    export_delivery(audit)
    assert float(read_rows(audit / REPEATS)[0]["latency_max_s"]) == 100


def test_zero_repeatability_median(audit):
    for name, field in [(RAW, "latency_ms"), (PROFILES, "latency_ms_median")]:
        rows = read_rows(audit / name)
        for row in rows:
            if row["sample_id"] == FIRST_FIVE[0]:
                row[field] = 0
                if name == RAW:
                    row["decode_ms"] = 0
        write_rows(audit / name, rows)
    assert_rejected(audit, "zero median")


def test_failed_reexport_preserves_audit_and_isolates_previous_tables(audit):
    export_delivery(audit)
    previous = {name: (audit / name).read_bytes() for name in (COSTS, REPEATS)}
    rows = read_rows(audit / RAW)
    rows[-1].update(status="error_decode", latency_ms="", energy_total_j="")
    write_rows(audit / RAW, rows)
    before = (audit / RAW).read_bytes()
    result = subprocess.run(
        [sys.executable, SCRIPT, "--run-dir", audit],
        check=False,
        cwd=audit,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "error_decode" in result.stderr
    assert (audit / RAW).read_bytes() == before
    (backup,) = audit.glob("invalid-delivery-*")
    for name, data in previous.items():
        assert not (audit / name).exists()
        assert (backup / name).read_bytes() == data


@pytest.mark.parametrize("name", [RAW, META, PROFILES])
def test_symlink_isolates_previous_tables(audit, name):
    export_delivery(audit)
    previous = {file: (audit / file).read_bytes() for file in (COSTS, REPEATS)}
    target = (audit / name).rename(audit / "original")
    (audit / name).symlink_to(target)
    assert_rejected(audit, name)
    assert (audit / name).readlink() == target
    (backup,) = audit.glob("invalid-delivery-*")
    for file, data in previous.items():
        assert (backup / file).read_bytes() == data


@pytest.mark.parametrize("name", [RAW, META, PROFILES])
def test_missing_audit_file(audit, name):
    (audit / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        export_delivery(audit)
    assert not (audit / COSTS).exists() and not (audit / REPEATS).exists()
