import ast
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from rs_bench import power
from rs_bench.models import load_benchmark_config, load_device_profile
from rs_bench.power import (
    EstimatedPowerMonitor,
    ExternalCSVPowerMonitor,
    JetsonINAPowerMonitor,
    NVMLPowerMonitor,
    PowerMeasurementError,
    RAPLPowerMonitor,
    compute_counter_delta,
    compute_incremental_energy,
    create_power_monitor,
    integrate_power_trapezoidal,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_benchmark_config(ROOT / "configs/benchmark_sample.yaml").power
PROFILE = load_device_profile(ROOT / CONFIG.device_profile_file)


@pytest.mark.parametrize(
    "samples,expected",
    [
        ([(0, 4), (0.25, 4), (2, 4)], 8),
        ([(1, 2), (1.5, 3), (4, 8)], 15),
        ([], 0),
        ([(4, 2)], 0),
    ],
)
def test_integral(samples, expected):
    assert abs(integrate_power_trapezoidal(samples) - expected) < 1e-6


def test_increment_and_invalid_readings():
    assert abs(compute_incremental_energy(15, 2, 3) - 9) < 1e-6
    assert compute_incremental_energy(2, 3, 1) == 0.0
    for bad in [[(1, 2), (1, 3)], [(1, 2), (0, 2)], [(0, float("nan"))]]:
        with pytest.raises(PowerMeasurementError):
            integrate_power_trapezoidal(bad)
    assert compute_counter_delta(98, 5, 100) == 7
    assert compute_counter_delta(12, 20) == 8
    with pytest.raises(PowerMeasurementError):
        compute_counter_delta(98, 5)


def test_rapl_wrap_and_package_scope(tmp_path):
    def domain(name, energy, rail):
        path = tmp_path / name
        path.mkdir()
        (path / "name").write_text(rail)
        (path / "max_energy_range_uj").write_text("1000")
        (path / "energy_uj").write_text(str(energy))
        return path / "energy_uj"

    package = domain("intel-rapl:0", 990, "package-0")
    second = domain("intel-rapl:1", 100, "package-1")
    child = domain("intel-rapl:0:0", 500, "core")
    psys = domain("intel-rapl:2", 0, "psys")
    monitor = RAPLPowerMonitor(CONFIG, PROFILE, sysfs_root=tmp_path)
    with monitor.measure_window() as win:
        package.write_text("20")
        second.write_text("111")
        child.write_text("800")
        psys.write_text("900")
    assert win.energy_total_j == pytest.approx(41e-6)
    assert win.sample_count == 2 and win.energy_source_type == "measured_onboard"


@pytest.mark.parametrize("utc", [False, True])
def test_external_log_interpolation(tmp_path, utc, monkeypatch):
    path = tmp_path / "meter.csv"
    if utc:
        path.write_text(
            "timestamp_utc,voltage_v,current_a\n1970-01-01T00:00:00Z,2,1\n"
            "1970-01-01T00:00:02Z,2,3\n1970-01-01T00:00:04Z,2,2\n"
        )
    else:
        path.write_text("timestamp_s,power_w\n0,2\n2,6\n4,4\n")
    monitor = ExternalCSVPowerMonitor(
        CONFIG.model_copy(update={"external_csv_path": path.name}),
        PROFILE,
        tmp_path,
        time_offset_s=-100,
    )
    # Linear endpoints at 0.5s (3W) and 3s (5W), with the 6W knot at 2s.
    expected = 1.5 * (3 + 6) / 2 + (6 + 5) / 2
    assert abs(monitor.integrate_window(0.5, 3) - expected) < 1e-6
    with pytest.raises(PowerMeasurementError):
        monitor.integrate_window(-1, 2)
    timestamps = iter([100.5, 103])
    monkeypatch.setattr(power, "_now", lambda: next(timestamps))
    with monitor.measure_window() as result:
        pass
    assert result.energy_source_type == "measured_external" and result.sample_count == 3
    assert result.energy_total_j == pytest.approx(expected)
    assert result.avg_power_w == pytest.approx(expected / 2.5)


def test_estimated_provenance(monkeypatch):
    monitor = create_power_monitor(CONFIG.model_copy(update={"backend": "estimated"}), PROFILE)
    times = iter([1, 1.5, 2, 4])
    monkeypatch.setattr(power, "_now", lambda: next(times))
    monkeypatch.setattr(power.time, "sleep", lambda _: None)
    idle = monitor.measure_idle_baseline(0.5)
    with monitor.measure_window() as win:
        pass
    assert idle.idle_power_w_std == 0 and idle.idle_power_w_mean == 3
    assert idle.energy_source_type == win.energy_source_type == "estimated"
    assert (win.energy_total_j, win.energy_incremental_j, win.avg_power_w) == (13, 7, 6.5)
    metadata = monitor.get_metadata_snapshot()
    assert metadata["energy_source_type"] == "estimated"
    assert metadata["estimation_parameters"] == PROFILE.estimation_fallback.model_dump()


def test_auto_probe_fallback(monkeypatch):
    attempts = []

    def unavailable(name):
        def fail(*args):
            attempts.append(name)
            raise PowerMeasurementError(name)

        return fail

    order = [
        "ExternalCSVPowerMonitor",
        "RAPLPowerMonitor",
        "JetsonINAPowerMonitor",
        "NVMLPowerMonitor",
    ]
    for name in order:
        monkeypatch.setattr(power, name, unavailable(name))
    cfg = CONFIG.model_copy(update={"external_csv_path": "missing.csv"})
    monitor = create_power_monitor(cfg, PROFILE)
    assert attempts == order and isinstance(monitor, EstimatedPowerMonitor)
    assert monitor.get_metadata_snapshot()["energy_source_type"] == "estimated"
    profile = PROFILE.model_copy(deep=True)
    profile.estimation_fallback.enabled_if_no_sensor = False
    with pytest.raises(PowerMeasurementError, match="No available sensor"):
        create_power_monitor(cfg, profile)


def test_jetson_polling_units_and_scope(tmp_path):
    (tmp_path / "in_power0_input").write_text("3000")
    (tmp_path / "rail_name_0").write_text("VDD_IN")
    (tmp_path / "in_power1_input").write_text("900")
    monitor = JetsonINAPowerMonitor(
        CONFIG.model_copy(update={"sample_interval_ms": 1}), PROFILE, sysfs_root=tmp_path
    )
    idle = monitor.measure_idle_baseline(0.015)
    assert idle.idle_power_w_mean == pytest.approx(3)
    (tmp_path / "in_power0_input").write_text("5000")
    with monitor.measure_window() as win:
        time.sleep(0.015)
    assert win.sample_count >= 3
    assert win.avg_power_w == pytest.approx(5)
    assert win.energy_incremental_j == pytest.approx(2 * win.duration_s)
    assert "VDD_IN" in monitor.get_metadata_snapshot()["measurement_scope"]


@pytest.mark.parametrize("counter", [True, False])
def test_nvml_energy_or_power(monkeypatch, counter):
    class Unsupported(Exception):
        pass

    readings = iter([0, 2**64 - 2, 3])
    closed = []

    def energy(_):
        if not counter:
            raise Unsupported()
        return next(readings)

    api = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: closed.append(True),
        nvmlDeviceGetHandleByIndex=lambda idx: idx,
        nvmlDeviceGetTotalEnergyConsumption=energy,
        nvmlDeviceGetPowerUsage=lambda _: 35000,
        NVMLError=Unsupported,
    )
    monkeypatch.setitem(sys.modules, "pynvml", api)
    monitor = NVMLPowerMonitor(CONFIG, PROFILE)
    with monitor.measure_window() as win:
        pass
    assert win.energy_source_type == "measured_onboard"
    if counter:
        assert win.energy_total_j == pytest.approx(0.005)
    else:
        assert win.avg_power_w == pytest.approx(35)
    monitor.close()
    assert closed == [True]


def test_power_independent():
    tree = ast.parse(Path(power.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] + [getattr(node, "module", "") or ""]
            assert all(
                not {"PIL", "pipelines", "evaluator"}.intersection(name.split("."))
                for name in names
            )


def test_runner_power_boundary_batch_averaging_and_failures(tmp_path, monkeypatch):
    """A deterministic 3-call window makes a missed division by K observable."""
    import csv
    from contextlib import contextmanager

    from PIL import Image, UnidentifiedImageError

    from rs_bench import runner
    from rs_bench.models import MeasurementRawRecord
    from rs_bench.pipelines import PipelineOutput
    from rs_bench.power import PowerWindowResult

    cfg = load_benchmark_config(ROOT / "configs/benchmark_sample.yaml")
    cfg.pipelines = cfg.pipelines[:1]
    cfg.experiment.warmup_runs = 1
    cfg.experiment.repeat_runs = 1
    cfg.experiment.cooldown_s = 0
    cfg.experiment.min_energy_window_ms = 3
    cfg.power.idle_baseline_s = 0

    class Instrument(EstimatedPowerMonitor):
        active = False

        @contextmanager
        def measure_window(self):
            assert not self.active
            self.active = True
            try:
                yield PowerWindowResult(0, 0.003, 0.003, 5, 0.015, 0.006, "estimated", 0)
            finally:
                self.active = False

    monitor = Instrument(cfg.power, PROFILE)
    tick = 0
    calls = []
    failures = {"RS_0001": MemoryError, "RS_0002": UnidentifiedImageError, "RS_0003": ValueError}

    class Pipeline:
        path_id = "direct_png"
        path_type = "direct_downlink"

        def run_onboard(self, path):
            nonlocal tick
            assert monitor.active
            tick += 1_000_000
            if path.stem in failures:
                raise failures[path.stem]("injected")
            calls.append(path.stem)
            return PipelineOutput(True, 10, 10, 0.1, 0.3, 0.6, b"0123456789")

        def reconstruct_on_ground(self, output):
            assert not monitor.active
            return Image.new("RGB", (10, 10))

    class Judge:
        config = cfg.evaluator

        def evaluate_sample(self, img, ann, reference_image):
            from rs_bench.evaluator import SampleEvaluation

            assert not monitor.active and reference_image is None
            if ann.sample_id == "RS_0004":
                raise RuntimeError("injected")
            count = len(ann.boxes)
            return SampleEvaluation(ann.sample_id, count, fn=count)

    monkeypatch.setattr(runner, "TaskEvaluator", lambda *a: Judge())
    monkeypatch.setattr(runner, "build_pipeline", lambda *a: Pipeline())
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter_ns=lambda: tick))
    result = runner.run_benchmark(cfg, tmp_path, ROOT, power_monitor=monitor)
    assert result.metadata.evaluator_snapshot["map_at_50_by_path"] == {"direct_png": None}
    with result.raw_path.open() as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == MeasurementRawRecord.CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 48
    assert len(calls) == 21 * 3 * 2
    assert len(result.metadata.known_failures) == 8
    assert {e["status"] for e in result.metadata.known_failures} == {
        "error_oom",
        "error_decode",
        "error_pipeline",
        "error_eval",
    }
    assert all("injected" in e["error"] for e in result.metadata.known_failures)
    for row in rows:
        assert (row["is_warmup"] == "True") == (row["repeat_idx"] == "0")
        if row["status"] in {"ok", "error_eval"}:
            assert row["measurement_mode"] == "batch_loop" and int(row["loop_count"]) == 3
            for field, expected in [
                ("decode_ms", 0.1),
                ("compute_ms", 0.3),
                ("encode_ms", 0.6),
                ("latency_ms", 1),
                ("energy_total_j", 0.005),
                ("energy_incremental_j", 0.002),
            ]:
                assert float(row[field]) == pytest.approx(expected)
        else:
            assert row["energy_total_j"] == row["transmitted"] == ""
        if row["status"] != "ok":
            assert row["tp"] == row["fp"] == row["fn"] == ""
