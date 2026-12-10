import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from rs_bench.dataset import verify_file_sha256
from rs_bench.models import PipelineConfig

from .base import (
    PipelineOutput,
    ProcessingPipeline,
    elapsed_ms,
    encode_image,
    onnx_session,
    read_rgb,
)


def _window_mean(luminance: np.ndarray, width: int) -> np.ndarray:
    """Centered square means with symmetric edge extension, via a summed-area table."""
    if width < 1 or width % 2 == 0:
        raise ValueError("Window width must be a positive odd integer")
    padded = np.pad(luminance, width // 2, mode="symmetric")
    integral = np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    sums = integral[width:, width:] - integral[:-width, width:]
    sums -= integral[width:, :-width] - integral[:-width, :-width]
    return sums / (width * width)


class OnboardFilterPipeline(ProcessingPipeline):
    """Neural screeners take float32 NCHW RGB and return one scalar.

    input_size is [width, height]. After scaling RGB to [0, 1], mean and std
    apply per channel. Set output_type to logit for logits inside [0, 1],
    which are indistinguishable from probabilities in auto mode.
    """

    def __init__(self, config: PipelineConfig, base_dir: Path | None = None):
        super().__init__(config, base_dir)
        params = config.params
        self.backend = params.get("backend", "builtin")
        self.threshold = params.get("score_threshold", 0.5)
        if not 0 <= self.threshold <= 1:
            raise ValueError("score_threshold must be in [0, 1]")
        self.format = params.get("transmit_format", "png")
        if self.format not in {"png", "jpeg", "webp"}:
            raise ValueError(f"Unknown transmit_format: {self.format}")
        self.options = (
            {} if self.format == "png" else {"quality": params.get("transmit_quality", 95)}
        )
        if "model_path" not in params:
            raise ValueError(f"{self.path_id}: onboard_filter requires model_path")
        path = self.base_dir / params["model_path"]
        if "model_sha256" in params:
            verify_file_sha256(path, params["model_sha256"], self.path_id)
        if self.backend == "builtin":
            self.model = json.loads(path.read_text(encoding="utf-8"))
            self.weights = np.asarray(self.model["luminance_weights"], dtype=np.float64)
            return
        if self.backend == "onnx":
            self.session = onnx_session(path)
        elif self.backend == "torch":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("Torch backend requires uv sync --frozen --extra torch") from exc
            self.torch = torch
            self.model = torch.jit.load(str(path), map_location="cpu").eval()
        else:
            raise ValueError(f"Unknown screener backend: {self.backend}")

        self.input_size = params.get("input_size")
        self.mean = np.asarray(params.get("mean", 0), dtype=np.float32)
        self.std = np.asarray(params.get("std", 1), dtype=np.float32)
        if np.any(self.std <= 0):
            raise ValueError("Normalization std must be positive")
        self.output_type = params.get("output_type", "auto")
        if self.output_type not in {"auto", "probability", "logit"}:
            raise ValueError(f"Unknown screener output_type: {self.output_type}")

    def _score(self, image: Image.Image) -> float:
        if self.backend == "builtin":
            luminance = np.asarray(image) @ self.weights
            foreground = _window_mean(luminance, self.model["foreground_window_px"])
            background = _window_mean(luminance, self.model["background_window_px"])
            peak = (foreground - background).max() / self.model["score_normalization_dn"]
            return float(np.clip(peak, *self.model["score_range"]))

        if self.input_size is not None:
            image = image.resize(tuple(self.input_size), Image.Resampling.BILINEAR)
        pixels = (np.asarray(image, dtype=np.float32) / 255 - self.mean) / self.std
        tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        if self.backend == "onnx":
            value = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0].item()
        else:
            with self.torch.no_grad():
                value = self.model(self.torch.from_numpy(tensor)).item()
        if not math.isfinite(value):
            raise ValueError(f"Non-finite screener output: {value}")
        if self.output_type == "logit" or (self.output_type == "auto" and not 0 <= value <= 1):
            return float(np.exp(-np.logaddexp(0, -value)))
        if not 0 <= value <= 1:
            raise ValueError(f"Screener probability outside [0, 1]: {value}")
        return float(value)

    def run_onboard(self, image_path: Path) -> PipelineOutput:
        start = time.perf_counter_ns()
        image, input_bytes = read_rgb(image_path)
        decode_ms = elapsed_ms(start)
        start = time.perf_counter_ns()
        score = self._score(image)
        transmit = score >= self.threshold
        compute_ms = elapsed_ms(start)
        if not transmit:
            return PipelineOutput(False, input_bytes, 0, decode_ms, compute_ms, 0.0, None, score)
        start = time.perf_counter_ns()
        payload = encode_image(image, self.format, **self.options)
        return PipelineOutput(
            True,
            input_bytes,
            len(payload),
            decode_ms,
            compute_ms,
            elapsed_ms(start),
            payload,
            score,
        )
