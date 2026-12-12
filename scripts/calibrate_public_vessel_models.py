"""Fit the builtin detector and screener for 10 m Sentinel-2 chips on a calibration set.

The calibration set must be disjoint from the benchmark manifest (see
prepare_public_vessel_subset.py). The fitted JSON files are then frozen by
their SHA256 in the benchmark config; rerun this only to reproduce them.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from rs_bench.dataset import load_annotation, load_manifest
from rs_bench.evaluator import TaskEvaluator, _match, _score
from rs_bench.models import EvaluatorConfig
from rs_bench.pipelines.filter import _window_mean

DOI = "10.5281/zenodo.15571607"
WEIGHTS = [0.299, 0.587, 0.114]
WINDOWS = [5, 7, 9, 11, 15]
CONTRASTS = [8, 12, 16, 20, 25, 30, 40]
MIN_AREAS = [1, 2, 3, 4, 6]
MAX_AREAS = [60, 120, 230, 400]
CONFIDENCES = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
THRESHOLDS = [round(0.05 * step, 2) for step in range(1, 20)]
SCREENER_WINDOWS = [5, 7, 9, 11, 15, 21]
NORMALIZATIONS = [10, 15, 20, 25, 30, 40, 50]


def load(directory):
    manifest = directory / "manifest.csv"
    samples = load_manifest(manifest)
    return [
        (
            sample.sample_id,
            Image.open(manifest.parent / sample.image_relpath).convert("RGB"),
            load_annotation(manifest.parent / sample.annotation_relpath, sample.sample_id),
        )
        for sample in samples
    ]


def detector_spec(window, contrast, min_area, max_area):
    return {
        "backend": "builtin",
        "algorithm": "local_luminance_contrast_components",
        "version": 1,
        "input_range": [0, 255],
        "luminance_weights": WEIGHTS,
        "background_window_px": window,
        "min_contrast_dn": contrast,
        "min_component_area_px": min_area,
        "max_component_area_px": max_area,
        "label": "ship",
    }


def detect(spec, images):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "detector.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        evaluator = TaskEvaluator(
            EvaluatorConfig(
                task_type="object_detection",
                backend="builtin",
                model_path="detector.json",
                model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                conf_threshold=0.0,
                iou_threshold=0.5,
                compute_image_metrics=False,
            ),
            Path(directory),
        )
    return [evaluator._detect(image) for image in images]


def counts(detections, annotations, conf):
    tp = fp = 0
    for boxes, annotation in zip(detections, annotations):
        remaining = list(annotation.boxes)
        for box in boxes:
            if _score(box) < conf:
                break
            if _match(box, remaining, 0.5):
                tp += 1
            else:
                fp += 1
    fn = sum(len(a.boxes) for a in annotations) - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1,
    }


def fit_detector(images, annotations):
    best = None
    for window in WINDOWS:
        for contrast in CONTRASTS:
            for min_area in MIN_AREAS:
                for max_area in MAX_AREAS:
                    spec = detector_spec(window, contrast, min_area, max_area)
                    detections = detect(spec, images)
                    for conf in CONFIDENCES:
                        score = counts(detections, annotations, conf)
                        key = (score["f1"], score["recall"], -score["fp"], contrast)
                        if best is None or key > best[0]:
                            best = (key, spec | {"conf_threshold": conf}, score)
    return best[1] | {"calibration": {}}, best[2]


def screener_scores(images, foreground, background):
    scores = []
    for image in images:
        luminance = np.asarray(image) @ np.asarray(WEIGHTS, dtype=np.float64)
        peak = (_window_mean(luminance, foreground) - _window_mean(luminance, background)).max()
        scores.append(peak)
    return np.asarray(scores)


def operating_points(scores, positive):
    positive_count, negative_count = int(positive.sum()), int((~positive).sum())
    recalls = {t: float((scores[positive] >= t).sum()) / positive_count for t in THRESHOLDS}
    drops = {t: float((scores[~positive] < t).sum()) / negative_count for t in THRESHOLDS}
    permissive = max(t for t in THRESHOLDS if recalls[t] >= 0.99)
    recall_oriented = max(t for t in THRESHOLDS if recalls[t] >= 0.9)
    return {
        name: {
            "threshold": value,
            "positive_recall": recalls[value],
            "negative_drop_rate": drops[value],
        }
        for name, value in (("permissive", permissive), ("recall_oriented", recall_oriented))
    }


def fit_screener(images, annotations):
    positive = np.asarray([bool(a.boxes) for a in annotations])
    best = None
    for foreground in (1, 3):
        for background in SCREENER_WINDOWS:
            peaks = screener_scores(images, foreground, background)
            for normalization in NORMALIZATIONS:
                scores = np.clip(peaks / normalization, 0.0, 1.0)
                recall = float((scores[positive] >= 0.5).mean())
                drop = float((scores[~positive] < 0.5).mean())
                key = (recall + drop, -background, -foreground)
                if best is None or key > best[0]:
                    best = (
                        key,
                        {
                            "backend": "builtin",
                            "algorithm": "peak_local_luminance_contrast",
                            "version": 1,
                            "input_range": [0, 255],
                            "luminance_weights": WEIGHTS,
                            "foreground_window_px": foreground,
                            "background_window_px": background,
                            "score_normalization_dn": normalization,
                            "score_range": [0.0, 1.0],
                        },
                        scores,
                    )
    scores, spec = best[2], best[1]
    return spec, operating_points(scores, positive)


def provenance(samples, **result):
    return {
        "dataset": f"zenodo:{DOI} water-only chips, calibration partition, seed 42",
        "chips": len(samples),
        "positive_chips": sum(bool(a.boxes) for _, _, a in samples),
        "boxes": sum(len(a.boxes) for _, _, a in samples),
    } | result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/models"
    )
    args = parser.parse_args()
    samples = load(args.calibration_dir)
    images = [image for _, image, _ in samples]
    annotations = [annotation for _, _, annotation in samples]

    detector, score = fit_detector(images, annotations)
    detector["calibration"] = provenance(
        samples,
        objective="maximize F1 at IoU 0.5",
        conf_threshold=detector.pop("conf_threshold"),
        **{k: round(v, 4) for k, v in score.items()},
    )
    screener, thresholds = fit_screener(images, annotations)
    screener["calibration"] = provenance(
        samples,
        objective="maximize positive recall + negative drop rate at 0.5",
        operating_points=thresholds,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, spec in (
        ("sen2ms_ship_detector_frozen.json", detector),
        ("sen2ms_light_screener_frozen.json", screener),
    ):
        path = args.out / name
        path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(name, hashlib.sha256(path.read_bytes()).hexdigest())
    print(json.dumps({"detector": detector, "screener": screener}, indent=1))


if __name__ == "__main__":
    main()
