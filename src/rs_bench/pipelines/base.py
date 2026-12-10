"""Onboard measurements end before the payload reaches ground reconstruction."""

import io
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from rs_bench.models import PathType, PipelineConfig


@dataclass
class PipelineOutput:
    transmitted: bool
    input_bytes: int
    output_bytes: int
    decode_ms: float
    compute_ms: float
    encode_ms: float
    ground_payload: bytes | None
    filter_score: float | None = None


def compute_output_ratio(input_bytes: int, output_bytes: int) -> float:
    if input_bytes <= 0:
        raise ValueError("output ratio requires a positive input byte count")
    return output_bytes / input_bytes


def compute_volume_reduction_pct(input_bytes: int, output_bytes: int) -> float:
    return (1 - compute_output_ratio(input_bytes, output_bytes)) * 100


def compute_compression_ratio(input_bytes: int, output_bytes: int) -> float | None:
    return input_bytes / output_bytes if output_bytes > 0 else None


def decode_rgb(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as image:
        return image.convert("RGB")


def read_rgb(path: Path) -> tuple[Image.Image, int]:
    raw = path.read_bytes()
    return decode_rgb(raw), len(raw)


def encode_image(image: Image.Image, fmt: str, **options) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format=fmt, **options)
    return stream.getvalue()


def elapsed_ms(start_ns: int) -> float:
    return (time.perf_counter_ns() - start_ns) / 1_000_000


def onnx_session(path: Path):
    try:
        import onnxruntime
    except ImportError as exc:
        raise RuntimeError("ONNX backend requires uv sync --frozen --extra onnx") from exc
    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


class ProcessingPipeline(ABC):
    def __init__(self, config: PipelineConfig, base_dir: Path | None = None):
        self.config = config
        self.base_dir = base_dir if base_dir is not None else Path.cwd()

    @property
    def path_id(self) -> str:
        return self.config.path_id

    @property
    def path_type(self) -> PathType:
        return self.config.type

    @abstractmethod
    def run_onboard(self, image_path: Path) -> PipelineOutput:
        """Read the stored image and prepare its downlink payload."""

    def reconstruct_on_ground(self, output: PipelineOutput) -> Image.Image | None:
        if not output.transmitted or output.ground_payload is None:
            return None
        return decode_rgb(output.ground_payload)
