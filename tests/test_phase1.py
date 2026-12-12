import csv
import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from rs_bench.dataset import (
    DatasetVerificationError,
    compute_sha256,
    load_manifest,
    verify_dataset_and_models,
    verify_file_sha256,
)
from rs_bench.models import (
    BenchmarkConfig,
    MeasurementRawRecord,
    SampleProfileRecord,
    load_benchmark_config,
    load_device_profile,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_benchmark_config(ROOT / "configs/benchmark_sample.yaml")


def test_fixed_inputs(config):
    snap = verify_dataset_and_models(config, ROOT)
    assert (snap.sample_count, snap.positive_sample_count, snap.total_gt_targets) == (24, 12, 24)
    manifest = ROOT / config.dataset.manifest_file
    assert snap.manifest_sha256 == compute_sha256(manifest)
    assert all((r.width, r.height, r.channels) == (256, 256, 3) for r in load_manifest(manifest))
    assert load_device_profile(
        ROOT / config.power.device_profile_file
    ).estimation_fallback.enabled_if_no_sensor


def test_public_vessel_inputs():
    config = load_benchmark_config(ROOT / "configs/benchmark_public_vessel.yaml")
    snap = verify_dataset_and_models(config, ROOT)
    assert (snap.sample_count, snap.positive_sample_count, snap.total_gt_targets) == (60, 36, 39)
    records = load_manifest(ROOT / config.dataset.manifest_file)
    assert all((r.width, r.height, r.channels) == (128, 128, 3) for r in records)


def test_output_headers():
    assert MeasurementRawRecord.CSV_COLUMNS == (
        "run_id",
        "timestamp_utc",
        "path_id",
        "path_type",
        "sample_id",
        "repeat_idx",
        "is_warmup",
        "measurement_mode",
        "loop_count",
        "transmitted",
        "input_bytes",
        "output_bytes",
        "decode_ms",
        "compute_ms",
        "encode_ms",
        "latency_ms",
        "peak_rss_mb",
        "avg_power_w",
        "energy_total_j",
        "energy_incremental_j",
        "energy_source_type",
        "filter_score",
        "gt_target_count",
        "tp",
        "fp",
        "fn",
        "missed_positive_sample",
        "psnr_db",
        "ssim",
        "status",
    )
    assert SampleProfileRecord.CSV_COLUMNS == (
        "sample_id",
        "path_id",
        "path_type",
        "transmitted",
        "input_bytes",
        "output_bytes",
        "volume_reduction_pct",
        "latency_ms_median",
        "latency_ms_p95",
        "energy_total_j_median",
        "energy_incremental_j_median",
        "energy_source_type",
        "gt_target_count",
        "tp",
        "fp",
        "fn",
        "sample_f1",
        "missed_positive_sample",
    )


@pytest.mark.parametrize("change", ["duplicate", "no_direct"])
def test_pipeline_validation(config, change):
    data = config.model_dump()
    paths = data["pipelines"]
    if change == "duplicate":
        paths.append(paths[0])
    else:
        paths.pop(0)
    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate(data)


@pytest.mark.parametrize("missing", [True, False])
def test_hash_diagnostics(tmp_path, missing):
    path = tmp_path / "payload"
    if not missing:
        path.write_bytes(b"changed")
    with pytest.raises(DatasetVerificationError) as exc:
        verify_file_sha256(path, "0" * 64, "example")
    for fragment in (str(path), "0" * 64, "unavailable" if missing else compute_sha256(path)):
        assert fragment in str(exc.value)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("width", "expected"),
        ("gt_target_count", "gt_target_count"),
        ("has_target", "has_target"),
        ("annotation_relpath", "absent.json"),
        ("single_class", "positive and negative"),
        ("image", "expected SHA256"),
        ("weights", "expected SHA256"),
        ("extra_checksum", "absent.bin"),
        ("partial_model", "require model_path"),
        ("annotation_id", "sample_id"),
    ],
)
def test_corrupt_inputs(tmp_path, config, change, error):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    manifest = tmp_path / config.dataset.manifest_file
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    row = rows[0]
    if change in {"width", "gt_target_count", "has_target", "annotation_relpath"}:
        row[change] = {
            "width": "1",
            "gt_target_count": "0",
            "has_target": "false",
            "annotation_relpath": "absent.json",
        }[change]
    elif change == "single_class":
        rows = rows[:1]
    elif change == "image":
        (manifest.parent / row["image_relpath"]).write_bytes(b"changed")
    elif change == "weights":
        (tmp_path / config.evaluator.model_path).unlink()
    elif change == "partial_model":
        config.pipelines[1].params["model_path"] = "missing.json"
    elif change == "annotation_id":
        path = manifest.parent / row["annotation_relpath"]
        data = json.loads(path.read_text())
        data["sample_id"] = "other"
        path.write_text(json.dumps(data))
    else:
        (tmp_path / "data/models/checksums.sha256").write_text("0" * 64 + "  absent.bin\n")
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(DatasetVerificationError, match=error):
        verify_dataset_and_models(config, tmp_path)


def test_classification_annotations(tmp_path, config):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    config.evaluator.task_type = "classification"
    manifest = tmp_path / config.dataset.manifest_file
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = manifest.parent / row["annotation_relpath"]
        truth = json.loads(path.read_text())
        truth.pop("boxes")
        truth["task_type"] = "classification"
        truth["label"] = "ship" if truth["has_target"] else "background"
        row["gt_target_count"] = str(int(truth["has_target"]))
        path.write_text(json.dumps(truth))
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert verify_dataset_and_models(config, tmp_path).total_gt_targets == 12
