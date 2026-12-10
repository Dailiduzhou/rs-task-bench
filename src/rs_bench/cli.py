"""Command line entry points for the offline benchmark."""

import csv
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
import yaml

from .aggregator import summarize_run
from .dataset import verify_dataset_and_models
from .models import load_benchmark_config
from .runner import run_benchmark

app = typer.Typer(help="Verify, run and audit an offline remote sensing benchmark.")
PathOption = Annotated[Path, typer.Option()]


@contextmanager
def _diagnostics():
    try:
        yield
    except (OSError, ValueError, RuntimeError, csv.Error, yaml.YAMLError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _config(path: Path):
    resolved = path.resolve()
    cfg = load_benchmark_config(resolved)
    default_root = resolved.parent.parent if resolved.parent.name == "configs" else resolved.parent
    manifest = Path(cfg.dataset.manifest_file)
    if manifest.is_absolute():
        return cfg, default_root
    for candidate in (default_root, resolved.parent, Path.cwd()):
        if (candidate / manifest).exists():
            return cfg, candidate
    return cfg, default_root


def _summarize(raw, metadata, out):
    result = summarize_run(raw, metadata, out)
    typer.echo(f"Energy source: {result.summary.energy_source_label}")
    typer.echo("path_id\tsamples\tinput_B\toutput_B\tmedian_ms\tF1\ttotal_J")
    for p in result.summary.paths:
        typer.echo(
            f"{p.path_id}\t{p.sample_count}\t{p.total_input_bytes}\t{p.total_output_bytes}"
            f"\t{p.latency_ms_median:.4g}\t{p.f1:.4f}\t{p.energy_total_j:.4g}"
        )
    typer.echo(f"Summary: {out / 'summary.json'}")


@app.command()
def verify_dataset(config: PathOption):
    """Verify the local manifest, annotations, images and frozen weights."""
    with _diagnostics():
        cfg, root = _config(config)
        snap = verify_dataset_and_models(cfg, root)
        typer.echo(
            f"Samples: {snap.sample_count} (positive: {snap.positive_sample_count}, "
            f"negative: {snap.sample_count - snap.positive_sample_count})\n"
            f"GT targets: {snap.total_gt_targets}\nManifest SHA256: {snap.manifest_sha256}"
        )


@app.command()
def run(config: PathOption, out: PathOption):
    """Measure all configured paths and export their profiles and summaries."""
    with _diagnostics():
        cfg, root = _config(config)
        result = run_benchmark(cfg, out, root)
        _summarize(result.raw_path, result.metadata_path, out)
        if result.metadata.known_failures:
            typer.echo(
                f"Failed observations: {len(result.metadata.known_failures)} "
                f"(see {result.metadata_path})",
                err=True,
            )


@app.command()
def summarize(raw: PathOption, metadata: PathOption, out: PathOption):
    """Rebuild profiles and summaries from the two audit files."""
    with _diagnostics():
        _summarize(raw, metadata, out)


@app.command()
def plot(run_dir: PathOption, out: PathOption):
    """Render the volume, latency and energy comparisons as PNG files."""
    from .plotter import generate_plots

    with _diagnostics():
        for path in generate_plots(run_dir, out):
            typer.echo(path)
