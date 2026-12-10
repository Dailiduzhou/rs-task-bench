"""Render benchmark comparisons on a headless device."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .aggregator import (
    AggregationError,
    csv_records,
    format_energy_source_label,
    read_formal_measurements,
)
from .models import RunMetadata, SampleProfileRecord, SummaryReport


def _volume(paths):
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    has_map = any(p.map_at_50 is not None for p in paths)
    for idx, p in enumerate(paths):
        color = f"C{idx % 10}"
        label = p.path_id
        if p.path_type == "onboard_filter":
            label += f" ({p.missed_positive_samples} missed pos)"
        ax.scatter(p.volume_reduction_pct, p.f1, color=color, marker="o", s=65, label=f"{label} [F1]")
        if p.map_at_50 is not None:
            ax.scatter(
                p.volume_reduction_pct,
                p.map_at_50,
                color=color,
                marker="D",
                s=50,
                facecolors="none",
                linewidths=1.5,
                label=f"{label} [mAP@0.5]",
            )
    ax.set(
        xlabel="Downlink volume reduction (%)",
        ylabel="Downstream F1 / mAP@0.5" if has_map else "Downstream F1",
        ylim=(-0.03, 1.05),
        title="Downlink volume reduction vs downstream task quality",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)
    return fig


def _latency(paths, groups):
    fig, (dist, stages) = plt.subplots(
        1, 2, figsize=(max(11, len(paths) * 2), 5), layout="constrained"
    )
    ids = [p.path_id for p in paths]
    dist.boxplot([[r.latency_ms for r in groups[key]] for key in ids])
    dist.set_xticks(
        range(1, len(ids) + 1),
        [f"{p.path_id}\n{p.latency_ms_median:.3g} / {p.latency_ms_p95:.3g}" for p in paths],
        rotation=35,
        ha="right",
    )
    dist.set(
        title="Formal repeats", ylabel="Onboard latency (ms)", xlabel="Path and median / P95 (ms)"
    )
    bottom = np.zeros(len(ids))
    for field in ("decode_ms", "compute_ms", "encode_ms"):
        values = [np.mean([getattr(r, field) for r in groups[key]]) for key in ids]
        stages.bar(ids, values, bottom=bottom, label=field.removesuffix("_ms").capitalize())
        bottom += values
    stages.tick_params(axis="x", labelrotation=40)
    stages.set(title="Mean onboard stage time", ylabel="Time (ms)")
    stages.legend()
    return fig


def _energy(paths, source, power):
    label = format_energy_source_label(source)
    legend_tag = "[Estimated]" if source == "estimated" else label
    fig, ax = plt.subplots(figsize=(max(9, len(paths) * 1.5), 5), layout="constrained")
    x = np.arange(len(paths))
    ax.bar(x - 0.2, [p.energy_total_j for p in paths], 0.4, label=f"Total {legend_tag}")
    ax.bar(x + 0.2, [p.energy_incremental_j for p in paths], 0.4, label=f"Incremental {legend_tag}")
    ax.set_xticks(x, [p.path_id for p in paths], rotation=30, ha="right")
    ax.set(title=f"Onboard energy per traversal {label}", ylabel="Energy (J)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    if source == "estimated":
        params = power.get("estimation_parameters") or {}
        ax.set_xlabel(
            "[Estimated] Device profile assumptions (run metadata: estimation_parameters)\n"
            f"Idle: {params.get('assumed_idle_power_w', 'unspecified')} W; "
            f"active: {params.get('assumed_active_power_w', 'unspecified')} W"
        )
    else:
        meter = power.get("meter_name", "unspecified")
        scope = power.get("measurement_scope", "unspecified")
        idle_w = power.get("idle_power_w_mean")
        idle_txt = f"{idle_w:.3f} W" if isinstance(idle_w, (int, float)) else "unspecified"
        ax.set_xlabel(f"{label} Meter: {meter} | Scope: {scope} | Idle baseline: {idle_txt}")
    return fig


def generate_plots(run_dir: Path, out_dir: Path) -> list[Path]:
    metadata = RunMetadata.model_validate_json(
        (run_dir / "device_and_run_metadata.json").read_bytes()
    )
    groups, source = read_formal_measurements(run_dir / "measurements_raw.csv", metadata)
    summary = SummaryReport.model_validate_json((run_dir / "summary.json").read_bytes())
    profiles = [
        SampleProfileRecord.model_validate(row)
        for row in csv_records(run_dir / "sample_profiles.csv", SampleProfileRecord.CSV_COLUMNS)
    ]
    paths = summary.paths
    if summary.run_id != metadata.run_id:
        raise AggregationError("summary run_id differs from metadata")
    if any(r.energy_source_type != source for r in [*paths, *profiles]):
        raise AggregationError("mixed energy_source_type across plot inputs")
    if summary.energy_source_label not in (None, format_energy_source_label(source)):
        raise AggregationError("summary energy_source_label differs from formal measurements")
    if not paths:
        raise AggregationError("No successful formal measurements to plot")
    if set(groups) != {p.path_id for p in paths} or {
        (p.path_id, p.sample_id) for p in profiles
    } != {(r.path_id, r.sample_id) for group in groups.values() for r in group}:
        raise AggregationError("Path or sample IDs differ across plot inputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, draw, args in (
        ("volume_vs_quality", _volume, (paths,)),
        ("latency_distribution", _latency, (paths, groups)),
        ("energy_comparison", _energy, (paths, source, metadata.power_measurement)),
    ):
        target = out_dir / f"{name}.png"
        fig = draw(*args)
        try:
            fig.savefig(target, dpi=150, bbox_inches="tight")
        finally:
            plt.close(fig)
        outputs.append(target)
    return outputs
