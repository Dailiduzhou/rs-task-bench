import csv
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner

from rs_bench.aggregator import AggregationError, format_energy_source_label, summarize_run
from rs_bench.cli import app
from rs_bench.models import MeasurementRawRecord, RunMetadata, SampleProfileRecord, SummaryReport
from rs_bench.plotter import generate_plots

ROOT = Path(__file__).resolve().parents[1]


def write_rows(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def audit(tmp_path):
    raw = tmp_path / "measurements_raw.csv"
    meta = tmp_path / "device_and_run_metadata.json"
    metadata = {
        "run_id": "demo",
        "generated_at_utc": "now",
        "tool_version": "1",
        "git_commit": None,
        "seed": 0,
        "protocol": {},
        "device": {},
        "power_measurement": {"energy_source_type": "estimated"},
        "dataset_snapshot": {
            "name": "tiny",
            "sample_count": 1,
            "positive_sample_count": 1,
            "total_gt_targets": 1,
            "manifest_sha256": "a" * 64,
        },
        "evaluator_snapshot": {"map_at_50_by_path": {"direct": 0.9}},
        "known_failures": [],
    }
    meta.write_text(json.dumps(metadata))
    rows = [
        {
            "run_id": "demo",
            "timestamp_utc": "now",
            "path_id": "direct",
            "path_type": "direct_downlink",
            "sample_id": "one",
            "repeat_idx": i,
            "is_warmup": i <= 0,
            "measurement_mode": "per_sample",
            "loop_count": 1,
            "transmitted": True,
            "input_bytes": 100,
            "output_bytes": 100,
            "decode_ms": t,
            "compute_ms": 0,
            "encode_ms": 0,
            "latency_ms": t,
            "peak_rss_mb": 20,
            "avg_power_w": 2,
            "energy_total_j": t / 1000,
            "energy_incremental_j": t / 2000,
            "energy_source_type": "estimated",
            "gt_target_count": 1,
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "missed_positive_sample": False,
            "status": "ok",
        }
        for i, t in enumerate((9999, 9999, 10, 12, 14), -1)
    ]
    failed = {
        "run_id": "demo",
        "sample_id": "failed",
        "path_id": "direct",
        "path_type": "direct_downlink",
        "is_warmup": False,
        "repeat_idx": 3,
        "energy_source_type": "estimated",
        "status": "error_decode",
    }
    rows.append(failed)
    write_rows(raw, MeasurementRawRecord.CSV_COLUMNS, rows)
    return raw, meta, rows


def test_audit_aggregation(audit, tmp_path):
    raw, meta, rows = audit
    rows.append(
        rows[2]
        | {
            "path_type": "onboard_filter",
            "path_id": "drop",
            "transmitted": False,
            "output_bytes": 0,
            "missed_positive_sample": True,
            "tp": 0,
            "fn": 1,
        }
    )
    write_rows(raw, MeasurementRawRecord.CSV_COLUMNS, rows)
    original = raw.read_bytes()
    result = summarize_run(raw, meta, tmp_path)
    direct, drop = result.summary.paths
    assert raw.read_bytes() == original
    assert (direct.latency_ms_median, direct.latency_ms_p95) == pytest.approx((12, 13.8))
    assert result.sample_profiles[0].latency_ms_median == 12
    assert direct.sample_count == direct.transmitted_count == 1
    assert direct.total_input_bytes == direct.total_output_bytes == 100
    assert (direct.energy_total_j, direct.energy_incremental_j) == pytest.approx((0.012, 0.006))
    assert direct.map_at_50 == 0.9 and direct.quality_retention_ratio == 1
    assert drop.volume_reduction_pct == 100 and drop.compression_ratio is None
    assert drop.missed_positive_samples == drop.fn == 1 and drop.quality_retention_ratio == 0
    assert result.summary.energy_source_label == "[ESTIMATED]"
    with (tmp_path / "summary_table.csv").open() as stream:
        assert {r["energy_source_label"] for r in csv.DictReader(stream)} == {"[ESTIMATED]"}


@pytest.mark.parametrize(
    "invalid", ["warmup_only", "all_errors", "error_source", "metadata_source", "header"]
)
def test_invalid_audit(audit, tmp_path, invalid):
    raw, meta, rows = audit
    fields = MeasurementRawRecord.CSV_COLUMNS
    if invalid == "warmup_only":
        rows = rows[:2]
    elif invalid == "all_errors":
        rows = [*rows[:2], rows[-1]]
    elif invalid == "error_source":
        rows[-1]["energy_source_type"] = "measured_onboard"
    elif invalid == "metadata_source":
        doc = json.loads(meta.read_text())
        doc["power_measurement"]["energy_source_type"] = "measured_external"
        meta.write_text(json.dumps(doc))
    else:
        fields = fields[:-1]
        rows = []
    write_rows(raw, fields, rows)
    with pytest.raises(AggregationError):
        summarize_run(raw, meta, tmp_path)
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize(
    "source,expected_label",
    [
        ("measured_external", "[Measured - External]"),
        ("measured_onboard", "[Measured - Onboard]"),
        ("estimated", "[ESTIMATED]"),
    ],
)
def test_plot_all_energy_sources_and_external_config(audit, tmp_path, monkeypatch, source, expected_label):
    raw, meta, rows = audit
    doc = json.loads(meta.read_text())
    doc["power_measurement"] = {
        "energy_source_type": source,
        "meter_name": "TestMeter",
        "measurement_scope": "whole_board_dc_input" if source == "measured_external" else "cpu_package_only",
        "idle_power_w_mean": 3.0,
        "estimation_parameters": (
            {"assumed_idle_power_w": 3.0, "assumed_active_power_w": 6.5}
            if source == "estimated"
            else None
        ),
    }
    meta.write_text(json.dumps(doc))
    updated = [r | {"energy_source_type": source} for r in rows]
    write_rows(raw, MeasurementRawRecord.CSV_COLUMNS, updated)
    result = summarize_run(raw, meta, tmp_path)
    assert result.summary.energy_source_label == expected_label
    plots = generate_plots(tmp_path, tmp_path / f"plots_{source}")
    assert len(plots) == 3
    for plot_path in plots:
        with Image.open(plot_path) as img:
            assert img.format == "PNG"
            img.verify()

    if source == "estimated":
        ext_cfg = tmp_path / "external_benchmark.yaml"
        ext_cfg.write_text((ROOT / "configs/benchmark_sample.yaml").read_text(encoding="utf-8"))
        monkeypatch.chdir(ROOT)
        cli = CliRunner()
        res = cli.invoke(app, ["verify-dataset", "--config", str(ext_cfg)])
        assert res.exit_code == 0, res.output
        assert "Samples: 24" in res.output


def test_plot_rejects_mixed_profile(audit, tmp_path):
    raw, meta, _ = audit
    result = summarize_run(raw, meta, tmp_path)
    profile = result.sample_profiles[0].model_dump() | {"energy_source_type": "measured_external"}
    write_rows(tmp_path / "sample_profiles.csv", SampleProfileRecord.CSV_COLUMNS, [profile])
    with pytest.raises(AggregationError, match="energy_source_type"):
        generate_plots(tmp_path, tmp_path / "plots")
    assert not (tmp_path / "plots").exists()
    assert format_energy_source_label("measured_external") == "[Measured - External]"
    assert format_energy_source_label("measured_onboard") == "[Measured - Onboard]"


def test_offline_cli_workflow(tmp_path, monkeypatch):
    cfg = yaml.safe_load((ROOT / "configs/benchmark_sample.yaml").read_text())
    cfg["experiment"].update(
        warmup_runs=1, repeat_runs=1, measurement_mode="per_sample", cooldown_s=0
    )
    cfg["power"].update(
        backend="estimated",
        idle_baseline_s=0,
        device_profile_file=str(ROOT / "configs/device_profile.yaml"),
    )
    samples = ROOT / "data/samples"
    manifest = (samples / "manifest.csv").read_text().splitlines()
    (tmp_path / "manifest.csv").write_text("\n".join([*manifest[:3], *manifest[13:15]]) + "\n")
    for name in ("images", "annotations"):
        (tmp_path / name).symlink_to(samples / name)
    (tmp_path / "data").symlink_to(ROOT / "data")
    cfg["dataset"]["manifest_file"] = "manifest.csv"
    cfg["pipelines"] = [cfg["pipelines"][i] for i in (0, 1, 5)]
    config = tmp_path / "benchmark.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "results"
    cli = CliRunner()

    def invoke(*args):
        result = cli.invoke(app, [str(a) for a in args])
        assert result.exit_code == 0, result.output
        return result.output

    monkeypatch.delenv("DISPLAY", raising=False)
    assert "positive: 2, negative: 2" in invoke("verify-dataset", "--config", config)
    assert "[ESTIMATED]" in invoke("run", "--config", config, "--out", out)
    raw, meta = out / "measurements_raw.csv", out / "device_and_run_metadata.json"
    assert not RunMetadata.model_validate_json(meta.read_bytes()).known_failures
    files = [out / f for f in ("sample_profiles.csv", "summary.json", "summary_table.csv")]
    original = [f.read_bytes() for f in files]
    invoke("summarize", "--raw", raw, "--metadata", meta, "--out", out)
    assert original == [f.read_bytes() for f in files]
    assert len(SummaryReport.model_validate_json(files[1].read_bytes()).paths) == 3
    with files[0].open() as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == SampleProfileRecord.CSV_COLUMNS
        assert len([SampleProfileRecord.model_validate(r) for r in reader]) == 12
    invoke("plot", "--run-dir", out, "--out", out / "plots")
    for name in ("volume_vs_quality", "latency_distribution", "energy_comparison"):
        with Image.open(out / "plots" / f"{name}.png") as img:
            assert img.format == "PNG"
            img.verify()
    cfg["evaluator"]["model_sha256"] = "0" * 64
    config.write_text(yaml.safe_dump(cfg))
    failure = cli.invoke(app, ["verify-dataset", "--config", str(config)])
    assert failure.exit_code == 1 and "0" * 64 in failure.output
