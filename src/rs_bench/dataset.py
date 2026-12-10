"""Verify local benchmark inputs before any measurement starts."""

import csv
import hashlib
import re
from pathlib import Path

from PIL import Image
from pydantic import ValidationError

from .models import BenchmarkConfig, DatasetSnapshot, ManifestRecord, SampleAnnotation


class DatasetVerificationError(ValueError):
    """A local benchmark input is missing, malformed, or inconsistent."""


def compute_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file_sha256(path: Path, expected_sha256: str, label: str) -> None:
    try:
        actual = compute_sha256(path)
    except OSError as exc:
        raise DatasetVerificationError(
            f"{label} {path}: expected SHA256 {expected_sha256}, actual unavailable ({exc})"
        ) from exc
    if actual != expected_sha256.lower():
        raise DatasetVerificationError(
            f"{label} {path}: expected SHA256 {expected_sha256}, actual {actual}"
        )


def load_manifest(manifest_path: Path) -> list[ManifestRecord]:
    records = []
    seen = set()
    try:
        with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != list(ManifestRecord.model_fields):
                raise DatasetVerificationError(
                    f"{manifest_path}: invalid header {reader.fieldnames}"
                )
            for row in reader:
                try:
                    record = ManifestRecord.model_validate(row)
                except ValidationError as exc:
                    raise DatasetVerificationError(
                        f"{manifest_path}:{reader.line_num}: {exc}"
                    ) from exc
                if record.sample_id in seen:
                    raise DatasetVerificationError(f"{manifest_path}: duplicate {record.sample_id}")
                seen.add(record.sample_id)
                records.append(record)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DatasetVerificationError(f"{manifest_path}: {exc}") from exc
    if not records:
        raise DatasetVerificationError(f"{manifest_path}: empty dataset")
    return records


def load_annotation(annotation_path: Path, sample_id: str) -> SampleAnnotation:
    try:
        annotation = SampleAnnotation.model_validate_json(annotation_path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise DatasetVerificationError(f"{annotation_path}: {exc}") from exc
    if annotation.sample_id != sample_id:
        raise DatasetVerificationError(
            f"{annotation_path}: expected sample_id {sample_id}, actual {annotation.sample_id}"
        )
    return annotation


def _verify_sample(record: ManifestRecord, directory: Path, config: BenchmarkConfig) -> None:
    image_path = directory / record.image_relpath
    if config.dataset.verify_sha256:
        verify_file_sha256(image_path, record.sha256, record.sample_id)
    try:
        with Image.open(image_path) as image:
            image.load()
            shape = (*image.size, len(image.getbands()))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise DatasetVerificationError(f"{image_path}: {exc}") from exc
    expected_shape = (record.width, record.height, record.channels)
    if expected_shape != shape:
        raise DatasetVerificationError(f"{image_path}: expected {expected_shape}, actual {shape}")

    path = directory / record.annotation_relpath
    annotation = load_annotation(path, record.sample_id)
    if annotation.task_type != config.evaluator.task_type:
        raise DatasetVerificationError(f"{path}: task_type differs from configured evaluator")
    if annotation.task_type == "object_detection":
        count = len(annotation.boxes)
        if any(box.x2 > record.width or box.y2 > record.height for box in annotation.boxes):
            raise DatasetVerificationError(
                f"{path}: bounding box outside {record.width}x{record.height}"
            )
    else:
        if not annotation.label:
            raise DatasetVerificationError(f"{path}: classification requires a label")
        count = int(annotation.has_target)
        if annotation.label.casefold() in {"negative", "background"} and count:
            raise DatasetVerificationError(f"{path}: background label conflicts with has_target")
    if (
        record.gt_target_count != count
        or record.has_target != bool(count)
        or annotation.has_target != bool(count)
    ):
        raise DatasetVerificationError(
            f"{path}: manifest gt_target_count={record.gt_target_count}, "
            f"has_target={record.has_target}; annotation count={count}, "
            f"has_target={annotation.has_target}"
        )


def _verify_models(config: BenchmarkConfig, root: Path) -> None:
    evaluator = config.evaluator
    verify_file_sha256(root / evaluator.model_path, evaluator.model_sha256, "evaluator")
    for pipeline in config.pipelines:
        params = pipeline.params
        if pipeline.type == "direct_downlink" or not {"model_path", "model_sha256"} & params.keys():
            continue
        path, digest = params.get("model_path"), params.get("model_sha256")
        if not isinstance(path, str) or not path or not isinstance(digest, str):
            raise DatasetVerificationError(
                f"{pipeline.path_id}: require model_path and model_sha256"
            )
        verify_file_sha256(root / path, digest, pipeline.path_id)

    listing = root / "data/models/checksums.sha256"
    if listing.exists():
        try:
            lines = listing.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            raise DatasetVerificationError(f"{listing}: {exc}") from exc
        for i, line in enumerate(lines, 1):
            if not line.strip() or line.startswith("#"):
                continue
            match = re.fullmatch(r"([a-fA-F0-9]{64}) [ *](.+)", line)
            if not match:
                raise DatasetVerificationError(f"{listing}:{i}: malformed sha256sum entry")
            digest, name = match.groups()
            verify_file_sha256(listing.parent / name, digest, f"{listing}:{i}")


def verify_dataset_and_models(
    config: BenchmarkConfig, base_dir: Path | None = None
) -> DatasetSnapshot:
    """Resolve config paths from base_dir (default cwd), sample paths from the manifest."""
    root = Path.cwd() if base_dir is None else base_dir
    manifest = root / config.dataset.manifest_file
    records = load_manifest(manifest)
    manifest_digest = compute_sha256(manifest)
    for record in records:
        _verify_sample(record, manifest.parent, config)
    positives = sum(record.has_target for record in records)
    if any(p.type == "onboard_filter" for p in config.pipelines) and positives in (0, len(records)):
        raise DatasetVerificationError(
            f"{manifest}: filtering requires positive and negative samples"
        )
    _verify_models(config, root)
    return DatasetSnapshot(
        name=config.dataset.name,
        manifest_sha256=manifest_digest,
        sample_count=len(records),
        positive_sample_count=positives,
        total_gt_targets=sum(r.gt_target_count for r in records),
    )
