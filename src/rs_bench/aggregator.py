"""Rebuild the dataset traversal and timing distributions from the audit files."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import TypeAdapter

from .evaluator import compute_prf1, compute_sample_f1
from .models import (
    EnergySourceType,
    MeasurementRawRecord,
    PathSummaryRecord,
    RunMetadata,
    SampleProfileRecord,
    SummaryReport,
)
from .pipelines.base import (
    compute_compression_ratio,
    compute_output_ratio,
    compute_volume_reduction_pct,
)


class AggregationError(ValueError):
    """The audit files cannot be combined into a consistent report."""


@dataclass
class AggregationResult:
    sample_profiles: list[SampleProfileRecord]
    summary: SummaryReport


def format_energy_source_label(source_type: EnergySourceType) -> str:
    return {
        "estimated": "[ESTIMATED]",
        "measured_onboard": "[Measured - Onboard]",
        "measured_external": "[Measured - External]",
    }[source_type]


def csv_records(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        missing = set(columns) - set(header)
        if missing or len(set(header)) != len(header):
            raise AggregationError(
                f"{path}: invalid header, missing {sorted(missing)} or duplicate columns"
            )
        for row in reader:
            if None in row or None in row.values():
                raise AggregationError(f"{path}:{reader.line_num}: invalid number of fields")
            yield {key: row[key] if row[key] != "" else None for key in columns}


def read_formal_measurements(raw_csv, metadata):
    """Validate provenance even on sparse failed rows, then retain successful repeats."""
    by_path = {}
    source = None
    parse_bool = TypeAdapter(bool)
    parse_source = TypeAdapter(EnergySourceType)
    try:
        for number, row in enumerate(csv_records(raw_csv, MeasurementRawRecord.CSV_COLUMNS), 2):
            if row["run_id"] != metadata.run_id:
                raise AggregationError(f"{raw_csv}:{number}: run_id differs from metadata")
            if parse_bool.validate_python(row["is_warmup"]):
                continue
            observed = parse_source.validate_python(row["energy_source_type"])
            if source is not None and observed != source:
                raise AggregationError(f"{raw_csv}:{number}: mixed energy_source_type")
            source = observed
            path_rows = by_path.setdefault(row["path_id"], [])
            if row["status"] == "ok":
                record = MeasurementRawRecord.model_validate(row)
                if path_rows and path_rows[0].path_type != record.path_type:
                    raise AggregationError(f"Inconsistent path_type for {record.path_id}")
                path_rows.append(record)
            elif not (row["status"] or "").startswith("error_"):
                raise AggregationError(f"{raw_csv}:{number}: invalid status {row['status']!r}")
    except AggregationError:
        raise
    except (ValueError, csv.Error) as exc:
        raise AggregationError(f"{raw_csv}: {exc}") from exc
    if source is None:
        raise AggregationError(f"{raw_csv}: no formal measurements after excluding warmups")
    if metadata.power_measurement.get("energy_source_type", source) != source:
        raise AggregationError(
            "energy_source_type differs between metadata and formal measurements"
        )
    valid = {key: rows for key, rows in by_path.items() if rows}
    if not valid:
        raise AggregationError(
            f"{raw_csv}: no successful formal measurements after excluding warmups and errors"
        )
    return valid, source


def _profile(rows):
    # Keep payload, transmission decision and quality counts from one observed repeat.
    sample = min(rows, key=lambda row: row.repeat_idx)
    latencies = [r.latency_ms for r in rows]
    return SampleProfileRecord(
        **sample.model_dump(
            include={
                "sample_id",
                "path_id",
                "path_type",
                "transmitted",
                "input_bytes",
                "output_bytes",
                "gt_target_count",
                "tp",
                "fp",
                "fn",
                "missed_positive_sample",
                "energy_source_type",
            }
        ),
        volume_reduction_pct=compute_volume_reduction_pct(sample.input_bytes, sample.output_bytes),
        latency_ms_median=float(np.median(latencies)),
        latency_ms_p95=float(np.percentile(latencies, 95)),
        energy_total_j_median=float(np.median([r.energy_total_j for r in rows])),
        energy_incremental_j_median=float(np.median([r.energy_incremental_j for r in rows])),
        sample_f1=compute_sample_f1(sample.tp, sample.fp, sample.fn),
    )


def _path_summary(rows, profiles, snapshot):
    first = profiles[0]
    input_bytes = sum(p.input_bytes for p in profiles)
    output_bytes = sum(p.output_bytes for p in profiles)
    tp, fp, fn = (sum(getattr(p, field) for p in profiles) for field in ("tp", "fp", "fn"))
    precision, recall, f1 = compute_prf1(tp, fp, fn)
    latencies = [r.latency_ms for r in rows]
    return PathSummaryRecord(
        path_id=first.path_id,
        path_type=first.path_type,
        sample_count=len(profiles),
        transmitted_count=sum(p.transmitted for p in profiles),
        total_input_bytes=input_bytes,
        total_output_bytes=output_bytes,
        output_ratio=compute_output_ratio(input_bytes, output_bytes),
        volume_reduction_pct=compute_volume_reduction_pct(input_bytes, output_bytes),
        compression_ratio=compute_compression_ratio(input_bytes, output_bytes),
        latency_ms_median=float(np.median(latencies)),
        latency_ms_p95=float(np.percentile(latencies, 95)),
        energy_total_j=sum(p.energy_total_j_median for p in profiles),
        energy_incremental_j=sum(p.energy_incremental_j_median for p in profiles),
        energy_source_type=first.energy_source_type,
        tp=tp,
        fp=fp,
        fn=fn,
        missed_positive_samples=sum(p.missed_positive_sample for p in profiles),
        precision=precision,
        recall=recall,
        f1=f1,
        map_at_50=(snapshot.get("map_at_50_by_path") or {}).get(first.path_id),
        accuracy=(snapshot.get("accuracy_by_path") or {}).get(first.path_id),
        quality_retention_ratio=None,
    )


def _write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize_run(raw_csv: Path, metadata_json: Path, out_dir: Path) -> AggregationResult:
    try:
        metadata = RunMetadata.model_validate_json(metadata_json.read_bytes())
    except ValueError as exc:
        raise AggregationError(f"{metadata_json}: {exc}") from exc
    by_path, source = read_formal_measurements(raw_csv, metadata)

    profiles, summaries = [], []
    configured = [p["path_id"] for p in metadata.protocol.get("pipelines", [])]
    for path in dict.fromkeys([*configured, *by_path]):
        if path not in by_path:
            continue
        by_sample = defaultdict(list)
        for row in by_path[path]:
            by_sample[row.sample_id].append(row)
        samples = [_profile(group) for group in by_sample.values()]
        profiles.extend(samples)
        summaries.append(_path_summary(by_path[path], samples, metadata.evaluator_snapshot))
    baseline = next((s.f1 for s in summaries if s.path_type == "direct_downlink"), None)
    for summary in summaries:
        summary.quality_retention_ratio = summary.f1 / baseline if baseline else None

    label = format_energy_source_label(source)
    report = SummaryReport(run_id=metadata.run_id, paths=summaries, energy_source_label=label)
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as tmp:
        stage = Path(tmp)
        _write_csv(
            stage / "sample_profiles.csv",
            SampleProfileRecord.CSV_COLUMNS,
            (p.model_dump() for p in profiles),
        )
        _write_csv(
            stage / "summary_table.csv",
            [*PathSummaryRecord.model_fields, "energy_source_label"],
            (s.model_dump() | {"energy_source_label": label} for s in summaries),
        )
        (stage / "summary.json").write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        inputs = {raw_csv.resolve(), metadata_json.resolve()}
        if any((out_dir / p.name).resolve() in inputs for p in stage.iterdir()):
            raise AggregationError("Output would overwrite an audit input")
        for p in stage.iterdir():
            p.replace(out_dir / p.name)
    return AggregationResult(profiles, report)
