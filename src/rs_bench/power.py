"""Energy measurements in joules on a monotonic clock, with explicit provenance."""

import bisect
import csv
import itertools
import math
import re
import statistics
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import DeviceProfileConfig, EnergySourceType, PowerConfig


class PowerMeasurementError(RuntimeError):
    """The requested instrument or measurement is unavailable."""


def integrate_power_trapezoidal(samples: Sequence[tuple[float, float]]) -> float:
    areas = []
    previous = None
    for t, power in samples:
        if not math.isfinite(t) or not math.isfinite(power):
            raise PowerMeasurementError("Non-finite timestamp or power")
        if previous is not None:
            t0, p0 = previous
            if t <= t0:
                raise PowerMeasurementError("Power timestamps must be strictly increasing")
            areas.append((t - t0) * (power + p0) / 2)
        previous = t, power
    return math.fsum(areas)


def compute_incremental_energy(
    energy_total_j: float, idle_power_w: float, duration_s: float
) -> float:
    return max(0.0, energy_total_j - idle_power_w * duration_s)


def compute_counter_delta(start_val: int, end_val: int, max_range: int | None = None) -> int:
    if end_val >= start_val:
        return end_val - start_val
    if max_range is None or max_range < start_val or max_range <= 0:
        raise PowerMeasurementError("Counter decreased without a valid wrap range")
    return max_range - start_val + end_val


@dataclass
class PowerWindowResult:
    start_s: float
    end_s: float
    duration_s: float
    avg_power_w: float
    energy_total_j: float
    energy_incremental_j: float
    energy_source_type: EnergySourceType
    sample_count: int


@dataclass
class IdleBaselineResult:
    duration_s: float
    idle_power_w_mean: float
    idle_power_w_std: float
    sample_count: int
    energy_source_type: EnergySourceType


@dataclass
class _Reading:
    energy: float
    powers: list[float]
    count: int


def _now() -> float:
    return time.perf_counter_ns() / 1e9


class PowerMonitor(ABC):
    energy_source_type: EnergySourceType
    meter_name: str
    measurement_scope: str

    def __init__(self, power_config: PowerConfig, device_profile: DeviceProfileConfig):
        self.config = power_config
        self.profile = device_profile
        self.interval = power_config.sample_interval_ms / 1000
        self.baseline: IdleBaselineResult | None = None
        self.probe_errors: list[str] = []

    @abstractmethod
    def _observe(self, idle: bool):
        """Context yielding a callable which integrates the requested interval."""

    @contextmanager
    def _window(self, idle: bool):
        with self._observe(idle) as read:
            start = _now()
            win = PowerWindowResult(start, start, 0, 0, 0, 0, self.energy_source_type, 0)
            yield win
            win.end_s = _now()
            win.duration_s = win.end_s - start
            reading = read(start, win.end_s)
        win.energy_total_j = reading.energy
        win.avg_power_w = reading.energy / win.duration_s
        idle_w = self.baseline.idle_power_w_mean if self.baseline is not None else 0.0
        win.energy_incremental_j = compute_incremental_energy(
            reading.energy, idle_w, win.duration_s
        )
        win.sample_count = reading.count
        if idle:
            self.baseline = IdleBaselineResult(
                win.duration_s,
                win.avg_power_w,
                statistics.pstdev(reading.powers) if reading.powers else 0.0,
                reading.count,
                self.energy_source_type,
            )

    def measure_window(self):
        """The yielded result is populated when the context exits normally."""
        return self._window(False)

    def measure_idle_baseline(self, duration_s: float) -> IdleBaselineResult:
        with self._window(True):
            time.sleep(duration_s)
        assert self.baseline is not None
        return self.baseline

    def close(self) -> None:
        """Release instrument resources when measurement finishes."""

    def get_metadata_snapshot(self) -> dict[str, Any]:
        idle = self.baseline
        return {
            "energy_source_type": self.energy_source_type,
            "meter_name": self.meter_name,
            "measurement_scope": self.measurement_scope,
            "nominal_sample_hz": 1 / self.interval,
            "idle_baseline_s": idle.duration_s if idle else None,
            "idle_power_w_mean": idle.idle_power_w_mean if idle else None,
            "idle_power_w_std": idle.idle_power_w_std if idle else None,
            "idle_sample_count": idle.sample_count if idle else None,
            "estimation_parameters": None,
            "auto_probe_errors": list(self.probe_errors),
        }


class EstimatedPowerMonitor(PowerMonitor):
    meter_name = "none (estimated)"
    measurement_scope = "assumed_device_power"
    energy_source_type = "estimated"

    def __init__(self, power_config, device_profile):
        super().__init__(power_config, device_profile)
        self.assumptions = device_profile.estimation_fallback
        self.baseline = IdleBaselineResult(
            0, self.assumptions.assumed_idle_power_w, 0, 0, self.energy_source_type
        )

    @contextmanager
    def _observe(self, idle):
        power = (
            self.assumptions.assumed_idle_power_w
            if idle
            else self.assumptions.assumed_active_power_w
        )
        yield lambda start, end: _Reading(power * (end - start), [], 0)

    def get_metadata_snapshot(self):
        return {
            **super().get_metadata_snapshot(),
            "nominal_sample_hz": 0.0,
            "estimation_parameters": self.assumptions.model_dump(),
        }


class ExternalCSVPowerMonitor(PowerMonitor):
    """UTC logs use wall-clock synchronization. Numeric seconds are elapsed log
    time anchored to the first window. time_offset_s overrides either mapping
    with log_time = perf_counter_time + time_offset_s. integrate_window uses
    log timestamps directly and rejects windows outside the recorded trace.
    """

    energy_source_type = "measured_external"

    def __init__(self, power_config, device_profile, base_dir=None, *, time_offset_s=None):
        super().__init__(power_config, device_profile)
        self.meter_name = device_profile.meter.name
        self.measurement_scope = device_profile.meter.measurement_scope
        if not power_config.external_csv_path:
            raise PowerMeasurementError("Missing external_csv_path")
        path = (base_dir or Path.cwd()) / power_config.external_csv_path
        self.path = path
        self.times, self.powers = [], []
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                utc = "timestamp_s" not in (reader.fieldnames or ())
                for row in reader:
                    if utc:
                        dt = datetime.fromisoformat(row["timestamp_utc"])
                        if dt.tzinfo is None:
                            raise ValueError("timestamp_utc requires a UTC offset")
                        t = dt.timestamp()
                    else:
                        t = float(row["timestamp_s"])
                    p = (
                        float(row["power_w"])
                        if "power_w" in row
                        else float(row["voltage_v"]) * float(row["current_a"])
                    )
                    if (
                        not math.isfinite(t)
                        or not math.isfinite(p)
                        or (self.times and t <= self.times[-1])
                    ):
                        raise ValueError("Expected finite readings and increasing timestamps")
                    self.times.append(t)
                    self.powers.append(p)
        except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
            raise PowerMeasurementError(f"{path}: {exc}") from exc
        if len(self.times) < 2:
            raise PowerMeasurementError(f"{path}: at least two power samples required")
        self.offset = time_offset_s
        if utc and self.offset is None:
            self.offset = time.time() - _now()

    def _interpolate(self, t):
        right = bisect.bisect_left(self.times, t)
        if self.times[right] == t:
            return self.powers[right]
        left = right - 1
        fraction = (t - self.times[left]) / (self.times[right] - self.times[left])
        return self.powers[left] + fraction * (self.powers[right] - self.powers[left])

    def _slice(self, start, end):
        if not self.times[0] <= start < end <= self.times[-1]:
            raise PowerMeasurementError(f"{self.path}: window [{start}, {end}] outside trace")
        i, j = bisect.bisect_right(self.times, start), bisect.bisect_left(self.times, end)
        powers = [self._interpolate(start), *self.powers[i:j], self._interpolate(end)]
        times = [start, *self.times[i:j], end]
        return _Reading(integrate_power_trapezoidal(list(zip(times, powers))), powers, len(times))

    def integrate_window(self, start_s: float, end_s: float) -> float:
        return self._slice(start_s, end_s).energy

    @contextmanager
    def _observe(self, idle):
        def read(start, end):
            if self.offset is None:
                self.offset = self.times[0] - start
            return self._slice(start + self.offset, end + self.offset)

        yield read

    def get_metadata_snapshot(self):
        return {
            **super().get_metadata_snapshot(),
            "nominal_sample_hz": self.profile.meter.nominal_sample_hz,
            "csv_path": str(self.path),
            "time_offset_s": self.offset,
            "calibration_note": self.profile.meter.calibration_note,
        }


class _OnboardMonitor(PowerMonitor):
    """Power sensors poll continuously. Counters need only the two endpoints
    during active work, and interval differences to characterize idle variance.
    """

    energy_source_type = "measured_onboard"
    counter_ranges: list[int] | None = None
    joules_per_tick: float

    @abstractmethod
    def _read(self):
        """Return watts, or a sequence of integer energy counters."""

    @contextmanager
    def _observe(self, idle):
        samples = []
        errors = []
        stop = threading.Event()

        def poll():
            try:
                while not stop.wait(self.interval):
                    value = self._read()
                    samples.append((_now(), value))
            except Exception as exc:  # noqa: BLE001 -- propagate sensor exceptions to caller
                errors.append(exc)

        thread = None
        if idle or self.counter_ranges is None:
            thread = threading.Thread(target=poll, daemon=True)
            thread.start()

        def finish(start, end):
            last = self._read()
            stop.set()
            if thread is not None:
                thread.join()
            if errors:
                raise PowerMeasurementError("Sensor polling failed") from errors[0]
            points = [
                (start, first),
                *((t, v) for t, v in samples if start < t < end),
                (end, last),
            ]
            if self.counter_ranges is None:
                return _Reading(
                    integrate_power_trapezoidal(points), [v for _, v in points], len(points)
                )
            energies, rates = [], []
            for (t0, v0), (t1, v1) in itertools.pairwise(points):
                energy = self.joules_per_tick * sum(
                    compute_counter_delta(a, b, r)
                    for a, b, r in zip(v0, v1, self.counter_ranges, strict=True)
                )
                energies.append(energy)
                rates.append(energy / (t1 - t0))
            return _Reading(math.fsum(energies), rates, len(points))

        try:
            first = self._read()
            yield finish
        finally:
            stop.set()
            if thread is not None:
                thread.join()


class RAPLPowerMonitor(_OnboardMonitor):
    meter_name = "Intel RAPL"
    joules_per_tick = 1e-6

    def __init__(self, power_config, device_profile, sysfs_root=Path("/sys/class/powercap")):
        super().__init__(power_config, device_profile)
        root = Path(sysfs_root)
        domains = sorted(
            {
                p.resolve()
                for parent in (root, root / "intel-rapl")
                for p in parent.glob("intel-rapl:*")
                if re.fullmatch(r"intel-rapl:\d+", p.name)
            }
        )
        # Some systems expose a top-level psys domain alongside the packages.
        self.domains = [
            p
            for p in domains
            if not (p / "name").exists() or (p / "name").read_text().strip().startswith("package")
        ]
        if not self.domains:
            raise PowerMeasurementError(f"No readable RAPL package domains under {root}")
        self.measurement_scope = "cpu_package_only: " + ", ".join(p.name for p in self.domains)
        self.counter_ranges = [int((p / "max_energy_range_uj").read_text()) for p in self.domains]
        self._read()

    def _read(self):
        return [int((p / "energy_uj").read_text()) for p in self.domains]


class JetsonINAPowerMonitor(_OnboardMonitor):
    meter_name = "Jetson INA3221"

    def __init__(self, power_config, device_profile, sysfs_root=Path("/sys")):
        super().__init__(power_config, device_profile)
        root = Path(sysfs_root)
        # Kernel hwmon uses microwatts, legacy Tegra IIO exposes milliwatts.
        devices = list((root / "class/hwmon").glob("hwmon*"))
        devices += list((root / "bus/i2c/drivers").glob("*ina3221*/*/iio:device*"))
        if root != Path("/sys"):
            devices += [root, *(p.parent for p in root.rglob("in_power*_input"))]
            devices += [p.parent for p in root.rglob("power*_input")]
        candidates = []
        for device in sorted(set(devices)):
            name = device / "name"
            identity = str(device.resolve()) + (name.read_text().strip() if name.is_file() else "")
            if "ina3221" not in identity.lower() and root == Path("/sys"):
                continue
            for pattern, micro in (
                ("in_power*_input", False),
                ("power*_input", True),
                ("curr*_input", True),
            ):
                for path in sorted(device.glob(pattern)):
                    index = re.search(r"\d+", path.name)[0]
                    voltage = None
                    if path.name.startswith("curr"):
                        voltage = device / f"in{index}_input"
                        if not voltage.is_file():
                            continue
                    labels = (device / f"in{index}_label", device / f"rail_name_{index}")
                    rail = next((p.read_text().strip() for p in labels if p.is_file()), path.name)
                    preferred = rail.upper() in {"VDD_IN", "POM_5V_IN", "VIN_SYS_5V0"}
                    candidates.append((not preferred, str(path), path, voltage, micro, rail))
        if not candidates:
            raise PowerMeasurementError(f"No INA3221 power channels under {root}")
        _, _, self.path, self.voltage, micro, rail = min(candidates, key=lambda c: c[:2])
        self.scale = 1e-6 if micro else 1e-3
        self.measurement_scope = f"{rail} ({self.path})"
        self._read()

    def _read(self):
        power = float(self.path.read_text())
        if self.voltage is not None:
            power *= float(self.voltage.read_text())
        return power * self.scale


class NVMLPowerMonitor(_OnboardMonitor):
    meter_name = "NVIDIA NVML"
    measurement_scope = "gpu_device_0"
    joules_per_tick = 1e-3

    def __init__(self, power_config, device_profile):
        super().__init__(power_config, device_profile)
        try:
            import pynvml
        except ImportError as exc:
            raise PowerMeasurementError("NVML requires uv sync --frozen --extra nvml") from exc
        self.api = pynvml
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as exc:
            raise PowerMeasurementError(f"NVML initialization failed: {exc}") from exc
        try:
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
                self.counter_ranges = [1 << 64]
            except (AttributeError, pynvml.NVMLError):
                pynvml.nvmlDeviceGetPowerUsage(self.handle)
        except Exception as exc:
            self.close()
            raise PowerMeasurementError(f"NVML sensor unavailable: {exc}") from exc

    def _read(self):
        if self.counter_ranges is not None:
            return [self.api.nvmlDeviceGetTotalEnergyConsumption(self.handle)]
        return self.api.nvmlDeviceGetPowerUsage(self.handle) / 1000

    def close(self):
        self.api.nvmlShutdown()


def create_power_monitor(
    power_config: PowerConfig, device_profile: DeviceProfileConfig, base_dir: Path | None = None
) -> PowerMonitor:
    constructors = {
        "external_csv": lambda: ExternalCSVPowerMonitor(power_config, device_profile, base_dir),
        "rapl": lambda: RAPLPowerMonitor(power_config, device_profile),
        "jetson_ina": lambda: JetsonINAPowerMonitor(power_config, device_profile),
        "nvml": lambda: NVMLPowerMonitor(power_config, device_profile),
        "estimated": lambda: EstimatedPowerMonitor(power_config, device_profile),
    }
    backend = power_config.backend
    if backend != "auto":
        try:
            return constructors[backend]()
        except (OSError, ValueError) as exc:
            raise PowerMeasurementError(f"{backend}: {exc}") from exc
    failures = []
    for name in ("external_csv", "rapl", "jetson_ina", "nvml"):
        if name == "external_csv" and not power_config.external_csv_path:
            continue
        try:
            monitor = constructors[name]()
        except (PowerMeasurementError, OSError, ValueError) as exc:
            failures.append(f"{name}: {exc}")
        else:
            monitor.probe_errors = failures
            return monitor
    if not device_profile.estimation_fallback.enabled_if_no_sensor:
        raise PowerMeasurementError("No available sensor: " + "; ".join(failures))
    monitor = constructors["estimated"]()
    monitor.probe_errors = failures
    return monitor
