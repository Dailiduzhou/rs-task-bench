"""Run the offline protocol and persist the raw observations and provenance."""

import csv
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import psutil
from PIL import Image, UnidentifiedImageError

from . import __version__
from .dataset import load_annotation, load_manifest, verify_dataset_and_models
from .evaluator import TaskEvaluator, compute_map_at_iou
from .models import BenchmarkConfig, MeasurementRawRecord, RunMetadata, load_device_profile
from .pipelines import build_pipeline
from .power import PowerMeasurementError, PowerMonitor, create_power_monitor


@dataclass
class RunResult:
    raw_path: Path
    metadata_path: Path
    metadata: RunMetadata


def _utc_now():
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    else:
        torch.manual_seed(seed)


def _git_commit(root):
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _device_snapshot(profile):
    cpu = platform.processor() or platform.machine()
    try:
        info = Path("/proc/cpuinfo").read_text()
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in info.splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    except OSError:
        pass
    device = dict(
        profile.device.model_dump(),
        os=platform.platform(),
        cpu_model=cpu,
        ram_total_mb=psutil.virtual_memory().total / 2**20,
        python_version=platform.python_version(),
    )
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        device["cpu_governor"] = governor.read_text().strip()
    except OSError:
        pass
    for name in ("sensors_battery", "sensors_temperatures"):
        sensor = getattr(psutil, name, None)
        if sensor is None:
            continue
        try:
            value = sensor()
        except (OSError, NotImplementedError):
            continue
        if value:
            if name == "sensors_battery":
                device["power_plugged"] = value.power_plugged
            else:
                device["temperature_c"] = {
                    chip: [s.current for s in entries if np.isfinite(s.current)]
                    for chip, entries in value.items()
                }
    return device


def _schedule(experiment, paths):
    for idx in range(1 - experiment.warmup_runs, 1):
        for pipeline in paths:
            yield idx, pipeline
    if experiment.interleave_paths:
        for idx in range(1, experiment.repeat_runs + 1):
            offset = (idx - 1) % len(paths)
            for pipeline in paths[offset:] + paths[:offset]:
                yield idx, pipeline
    else:
        for pipeline in paths:
            for idx in range(1, experiment.repeat_runs + 1):
                yield idx, pipeline


class _SampleFailure(Exception):
    def __init__(self, status, cause):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.status = status


def _failed(status, exc):
    if isinstance(exc, MemoryError):
        status = "error_oom"
    elif isinstance(exc, (UnidentifiedImageError, Image.DecompressionBombError)):
        status = "error_decode"
    return _SampleFailure(status, exc)


def _peak_rss_mb() -> float:
    """Process resident high-water mark as of the onboard boundary."""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def _measure_onboard(experiment, pipeline, path, monitor, row):
    totals = [0.0, 0.0, 0.0]
    target_ns = experiment.min_energy_window_ms * 1e6
    mode = experiment.measurement_mode
    with monitor.measure_window() as win:
        start = time.perf_counter_ns()
        for count in range(1, 1_000_001):
            try:
                output = pipeline.run_onboard(path)
            except Exception as exc:
                raise _failed(
                    "error_decode" if isinstance(exc, OSError) else "error_pipeline", exc
                ) from exc
            totals[0] += output.decode_ms
            totals[1] += output.compute_ms
            totals[2] += output.encode_ms
            elapsed = time.perf_counter_ns() - start
            if mode == "auto":
                mode = "batch_loop" if elapsed < target_ns else "per_sample"
            if mode == "per_sample" or elapsed >= target_ns:
                break
        else:
            raise _SampleFailure(
                "error_pipeline", RuntimeError("Batch loop limit before minimum duration")
            )
    timings = [value / count for value in totals]
    if win.energy_source_type != monitor.energy_source_type:
        raise PowerMeasurementError("Power window source differs from configured instrument")
    row.update(
        measurement_mode=mode,
        loop_count=count,
        transmitted=output.transmitted,
        input_bytes=output.input_bytes,
        output_bytes=output.output_bytes,
        decode_ms=timings[0],
        compute_ms=timings[1],
        encode_ms=timings[2],
        latency_ms=sum(timings),
        peak_rss_mb=_peak_rss_mb(),
        avg_power_w=win.avg_power_w,
        energy_total_j=win.energy_total_j / count,
        energy_incremental_j=win.energy_incremental_j / count,
        filter_score=output.filter_score,
    )
    return output


def _ground_evaluation(evaluator, pipeline, path, output, annotation):
    try:
        image = pipeline.reconstruct_on_ground(output)
        if (image is not None) != output.transmitted:
            raise ValueError("Reconstructed image conflicts with transmission decision")
        reference = None
        if (
            output.transmitted
            and pipeline.path_type == "onboard_compress"
            and evaluator.config.compute_image_metrics
        ):
            with Image.open(path) as original:
                reference = original.convert("RGB")
    except Exception as exc:
        raise _failed("error_decode", exc) from exc
    try:
        return evaluator.evaluate_sample(image, annotation, reference_image=reference)
    except Exception as exc:
        raise _failed("error_eval", exc) from exc


@dataclass
class _RunLog:
    run_id: str
    failures: list = field(default_factory=list)
    scores: dict = field(default_factory=lambda: defaultdict(list))

    def run_path(
        self, idx, pipeline, samples, annotations, directory, experiment, monitor, evaluator, writer
    ):
        predictions, classifications = {}, []
        complete = True
        for sample in samples:
            key = sample.sample_id
            path = directory / sample.image_relpath
            row = {
                "run_id": self.run_id,
                "path_id": pipeline.path_id,
                "path_type": pipeline.path_type,
                "sample_id": key,
                "gt_target_count": sample.gt_target_count,
                "repeat_idx": idx,
                "is_warmup": idx <= 0,
                "energy_source_type": monitor.energy_source_type,
            }
            try:
                output = _measure_onboard(experiment, pipeline, path, monitor, row)
                res = _ground_evaluation(evaluator, pipeline, path, output, annotations[key])
            except _SampleFailure as exc:
                # Unknown observations stay empty on error rows. A failed
                # measurement must never masquerade as zero energy or a drop.
                row.update(status=exc.status, timestamp_utc=_utc_now())
                self.failures.append(
                    {
                        k: row[k]
                        for k in ("path_id", "sample_id", "repeat_idx", "is_warmup", "status")
                    }
                    | {"error": str(exc)}
                )
                complete = False
            else:
                row.update(
                    tp=res.tp,
                    fp=res.fp,
                    fn=res.fn,
                    missed_positive_sample=res.missed_positive_sample,
                    psnr_db=res.psnr_db,
                    ssim=res.ssim,
                    timestamp_utc=_utc_now(),
                    status="ok",
                )
                row = MeasurementRawRecord.model_validate(row).model_dump()
                if idx > 0:
                    predictions[key] = res.predicted_boxes
                    classifications.append(res.correct_classification)
            writer.writerow(row)
        if idx <= 0:
            return
        score = None
        if complete:
            if evaluator.config.task_type == "object_detection":
                score = compute_map_at_iou(predictions, annotations, iou_threshold=0.5)
            else:
                score = mean(classifications)
        self.scores[pipeline.path_id].append(score)

    def quality_snapshot(self, config):
        metric = (
            "map_at_50_by_path" if config.task_type == "object_detection" else "accuracy_by_path"
        )
        return {
            **config.model_dump(),
            metric: {
                path: mean(values) if None not in values else None
                for path, values in self.scores.items()
            },
        }


def run_benchmark(
    config: BenchmarkConfig,
    out_dir: Path,
    base_dir: Path | None = None,
    power_monitor: PowerMonitor | None = None,
) -> RunResult:
    """Run full path traversals. Formal dataset scores are averaged over repeats.
    A path with incomplete formal evaluations has a null dataset score. Failed
    CSV rows retain available observations and leave unavailable columns empty.
    """
    root = base_dir or Path.cwd()
    snapshot = verify_dataset_and_models(config, root)
    exp = config.experiment
    _seed(exp.seed)
    profile = load_device_profile(root / config.power.device_profile_file)
    device = _device_snapshot(profile)
    commit = _git_commit(root)
    manifest = root / config.dataset.manifest_file
    samples = load_manifest(manifest)
    annotations = {
        s.sample_id: load_annotation(manifest.parent / s.annotation_relpath, s.sample_id)
        for s in samples
    }
    evaluator = TaskEvaluator(config.evaluator, root)
    paths = [build_pipeline(p, root) for p in config.pipelines]
    log = _RunLog(f"run_{uuid4().hex}")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "measurements_raw.csv"
    meta_path = out_dir / "device_and_run_metadata.json"
    with ExitStack() as stack:
        monitor = power_monitor
        if monitor is None:
            monitor = create_power_monitor(config.power, profile, root)
            stack.callback(monitor.close)
        monitor.measure_idle_baseline(config.power.idle_baseline_s)
        # Stage both artifacts so an instrument failure cannot pair new raw
        # rows with the metadata of an earlier run in this directory.
        staging = Path(stack.enter_context(TemporaryDirectory(dir=out_dir)))
        staged_raw = staging / raw_path.name
        staged_metadata = staging / meta_path.name
        with staged_raw.open("w", newline="", encoding="utf-8") as raw:
            writer = csv.DictWriter(raw, fieldnames=MeasurementRawRecord.CSV_COLUMNS)
            writer.writeheader()
            for block, (idx, pipeline) in enumerate(_schedule(exp, paths)):
                if block and exp.cooldown_s:
                    time.sleep(exp.cooldown_s)
                log.run_path(
                    idx,
                    pipeline,
                    samples,
                    annotations,
                    manifest.parent,
                    exp,
                    monitor,
                    evaluator,
                    writer,
                )
                raw.flush()
        metadata = RunMetadata(
            run_id=log.run_id,
            generated_at_utc=_utc_now(),
            tool_version=__version__,
            git_commit=commit,
            seed=exp.seed,
            protocol={**exp.model_dump(), "pipelines": [p.model_dump() for p in config.pipelines]},
            device=device,
            power_measurement=monitor.get_metadata_snapshot(),
            dataset_snapshot=snapshot,
            evaluator_snapshot=log.quality_snapshot(config.evaluator),
            known_failures=log.failures,
        )
        staged_metadata.write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
        staged_raw.replace(raw_path)
        staged_metadata.replace(meta_path)
    return RunResult(raw_path, meta_path, metadata)
