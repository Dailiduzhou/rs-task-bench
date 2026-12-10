"""Frozen, source-independent RGB task evaluation."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from skimage.measure import label, regionprops
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .dataset import verify_file_sha256
from .models import BoundingBox, EvaluatorConfig, SampleAnnotation


@dataclass
class SampleEvaluation:
    sample_id: str
    gt_target_count: int
    tp: int = 0
    fp: int = 0
    fn: int = 0
    missed_positive_sample: bool = False
    predicted_boxes: list[BoundingBox] = field(default_factory=list)
    predicted_label: str | None = None
    correct_classification: bool | None = None
    psnr_db: float | None = None
    ssim: float | None = None


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    a, b = box_a, box_b
    width = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    height = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    intersection = width * height
    area = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1)
    return intersection / (area - intersection)


def compute_sample_f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 1.0


def compute_prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Micro-averaged detection counts, with undefined global ratios set to zero."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return precision, recall, f1


def _score(box: BoundingBox) -> float:
    return box.score if box.score is not None else 0.0


def _match(box: BoundingBox, remaining: list[BoundingBox], threshold: float) -> bool:
    overlaps = (
        (compute_iou(box, gt), i) for i, gt in enumerate(remaining) if gt.label == box.label
    )
    overlap, index = max(overlaps, key=lambda pair: pair[0], default=(-1, -1))
    if overlap < threshold:
        return False
    remaining.pop(index)
    return True


def compute_map_at_iou(
    predictions_by_sample: dict[str, list[BoundingBox]],
    annotations_by_sample: dict[str, SampleAnnotation],
    iou_threshold: float = 0.5,
) -> float:
    """All-point interpolated AP with a global ranking and the complete GT denominator."""
    remaining = {key: list(ann.boxes) for key, ann in annotations_by_sample.items()}
    n_gt = sum(map(len, remaining.values()))
    ranked = [(key, box) for key, boxes in predictions_by_sample.items() for box in boxes]
    ranked.sort(key=lambda pair: _score(pair[1]), reverse=True)
    if not n_gt:
        return float(not ranked)
    hits = np.array([_match(box, remaining[key], iou_threshold) for key, box in ranked], dtype=bool)
    precision = hits.cumsum() / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(envelope[hits].sum() / n_gt)


def _image_metrics(reference: Image.Image, image: Image.Image) -> tuple[float, float]:
    """Use a finite 100 dB sentinel for an exactly lossless reconstruction."""
    a, b = np.asarray(reference), np.asarray(image)
    if np.array_equal(a, b):
        return 100.0, 1.0
    side = min(7, *a.shape[:2])
    window = side if side % 2 else side - 1
    return (
        float(peak_signal_noise_ratio(a, b, data_range=255)),
        float(
            structural_similarity(
                a,
                b,
                data_range=255,
                channel_axis=2,
                win_size=window,
                use_sample_covariance=window > 1,
            )
        ),
    )


class TaskEvaluator:
    """Neural models take float32 RGB NCHW in [0,1]. extra_params may specify
    input_size [width,height], channel mean/std and an ordered list of labels.
    Detectors return [N,6] (xyxy input pixels, probability, class index) or
    boxes/scores/labels. Classifiers return class logits (or probabilities
    with output_type=probability). A single output value denotes binary class 1.
    Builtin classification JSON uses algorithm=mean_luminance_threshold,
    luminance_weights, threshold_dn, positive_label and optional negative_label.
    """

    def __init__(self, config: EvaluatorConfig, base_dir: Path | None = None):
        self.config = config
        path = (base_dir or Path.cwd()) / config.model_path
        verify_file_sha256(path, config.model_sha256, "evaluator")
        self.params = config.extra_params
        if config.backend == "builtin":
            self.model = json.loads(path.read_text(encoding="utf-8"))
            expected = (
                "local_luminance_contrast_components"
                if config.task_type == "object_detection"
                else "mean_luminance_threshold"
            )
            if self.model["algorithm"] != expected:
                raise ValueError(f"Expected builtin algorithm {expected}")
            self.weights = np.asarray(self.model["luminance_weights"], dtype=float)
        elif config.backend == "onnx":
            try:
                import onnxruntime
            except ImportError as exc:
                raise RuntimeError("ONNX backend requires uv sync --frozen --extra onnx") from exc
            self.session = onnxruntime.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
        else:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("Torch backend requires uv sync --frozen --extra torch") from exc
            self.torch = torch
            self.model = torch.jit.load(str(path), map_location="cpu").eval()

    def _builtin_boxes(self, image: Image.Image) -> list[BoundingBox]:
        m = self.model
        luminance = np.asarray(image) @ self.weights
        contrast = luminance - uniform_filter(luminance, size=m["background_window_px"])
        regions = label(contrast >= m["min_contrast_dn"], connectivity=2)
        boxes = []
        for region in regionprops(regions, intensity_image=contrast):
            if m["min_component_area_px"] <= region.area <= m["max_component_area_px"]:
                y1, x1, y2, x2 = region.bbox
                # A bright shoreline can exceed the local mean simply because
                # water occupies half the window. Measure prominence above the
                # brighter background as well, excluding the component itself.
                radius = m["background_window_px"] // 2
                surround = np.s_[
                    max(0, y1 - radius) : y2 + radius, max(0, x1 - radius) : x2 + radius
                ]
                background = luminance[surround][regions[surround] != region.label]
                if not background.size:
                    continue
                mean_dn = luminance[region.slice][region.image].mean()
                prominence = min(region.intensity_mean, mean_dn - np.percentile(background, 90))
                strength = max(0.0, prominence - m["min_contrast_dn"])
                score = strength / (strength + m["min_contrast_dn"])
                boxes.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, label=m["label"], score=score))
        return boxes

    def _infer(self, image: Image.Image):
        if self.params.get("input_size"):
            image = image.resize(tuple(self.params["input_size"]), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255
        pixels -= self.params.get("mean", 0)
        std = self.params.get("std", 1)
        if np.any(np.asarray(std) <= 0):
            raise ValueError("Normalization std must be positive")
        pixels /= std
        tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        if self.config.backend == "onnx":
            outputs = self.session.run(None, {self.session.get_inputs()[0].name: tensor})
            return outputs[0] if len(outputs) == 1 else outputs
        with self.torch.no_grad():
            output = self.model(self.torch.from_numpy(tensor))
        return output[0] if isinstance(output, (list, tuple)) and len(output) == 1 else output

    def _label(self, index: int) -> str:
        labels = self.params.get("labels")
        if labels is None:
            return str(index)
        if not 0 <= index < len(labels):
            raise ValueError(f"Unknown model class index {index}")
        return labels[index]

    def _neural_boxes(self, image: Image.Image) -> list[BoundingBox]:
        output = self._infer(image)
        if isinstance(output, dict):
            output = [output[k] for k in ("boxes", "scores", "labels")]
        if isinstance(output, (list, tuple)) and len(output) == 3:
            coords, scores, ids = map(np.asarray, output)
            rows = np.column_stack((coords.reshape(-1, 4), scores.ravel(), ids.ravel()))
        else:
            rows = np.asarray(output)
            if rows.ndim == 3 and rows.shape[0] == 1:
                rows = rows[0]
            if rows.ndim != 2 or rows.shape[1] != 6:
                raise ValueError("Expected [N,6] detector output")
        w, h = self.params.get("input_size", image.size)
        sx, sy = image.width / w, image.height / h
        return [
            BoundingBox(
                x1=x1 * sx,
                y1=y1 * sy,
                x2=x2 * sx,
                y2=y2 * sy,
                score=score,
                label=self._label(int(cls)),
            )
            for x1, y1, x2, y2, score, cls in rows
        ]

    def _detect(self, image: Image.Image) -> list[BoundingBox]:
        boxes = (
            self._builtin_boxes(image)
            if self.config.backend == "builtin"
            else self._neural_boxes(image)
        )
        kept = []
        for box in sorted(boxes, key=_score, reverse=True):
            if _score(box) >= self.config.conf_threshold and all(
                other.label != box.label or compute_iou(box, other) <= self.config.iou_threshold
                for other in kept
            ):
                kept.append(box)
        return kept

    def _classify(self, image: Image.Image) -> tuple[str, float]:
        if self.config.backend == "builtin":
            mean = float((np.asarray(image) @ self.weights).mean())
            threshold = self.model["threshold_dn"]
            if mean >= threshold:
                return self.model["positive_label"], 0.5 + 0.5 * (mean - threshold) / max(
                    255 - threshold, 1
                )
            return self.model.get("negative_label", "NEGATIVE"), 0.5 + 0.5 * (
                threshold - mean
            ) / threshold
        values = np.asarray(self._infer(image), dtype=float).ravel()
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Expected finite classification scores")
        logits = self.params.get("output_type", "logit") == "logit"
        if values.size == 1:
            p = np.exp(-np.logaddexp(0, -values[0])) if logits else values[0]
            values = np.array([1 - p, p])
        elif logits:
            values = np.exp(values - values.max())
            values /= values.sum()
        if np.any((values < 0) | (values > 1)):
            raise ValueError("Invalid classification probabilities")
        index = int(values.argmax())
        name = self._label(index)
        if index == 0 and "labels" not in self.params:
            name = "NEGATIVE"
        return name, float(values[index])

    def evaluate_sample(
        self,
        image: Image.Image | None,
        annotation: SampleAnnotation,
        reference_image: Image.Image | None = None,
    ) -> SampleEvaluation:
        if annotation.task_type != self.config.task_type:
            raise ValueError("Annotation task differs from frozen evaluator")
        if image is not None and image.mode != "RGB":
            raise ValueError("Task evaluation requires an RGB image")
        detection = annotation.task_type == "object_detection"
        count = len(annotation.boxes) if detection else int(annotation.has_target)
        result = SampleEvaluation(annotation.sample_id, count)
        result.missed_positive_sample = image is None and count > 0
        if detection:
            result.predicted_boxes = [] if image is None else self._detect(image)
            remaining = list(annotation.boxes)
            result.tp = sum(
                _match(box, remaining, self.config.iou_threshold) for box in result.predicted_boxes
            )
            result.fp = len(result.predicted_boxes) - result.tp
            result.fn = len(remaining)
        else:
            name = "NEGATIVE"
            if image is not None:
                predicted, score = self._classify(image)
                if score >= self.config.conf_threshold:
                    name = predicted
            result.predicted_label = name
            negative = name.casefold() in {"negative", "background"}
            if self.config.backend == "builtin":
                negative |= name == self.model.get("negative_label", "NEGATIVE")
            if annotation.has_target:
                correct = not negative and name == annotation.label
            else:
                correct = negative or name == annotation.label
            result.correct_classification = correct
            result.tp = int(annotation.has_target and correct)
            result.fp = int(not annotation.has_target and not correct)
            result.fn = int(annotation.has_target and not correct)
        if image is not None and reference_image is not None and self.config.compute_image_metrics:
            result.psnr_db, result.ssim = _image_metrics(reference_image, image)
        return result
