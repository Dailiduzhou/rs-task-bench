import time
from pathlib import Path

from rs_bench.models import PipelineConfig

from .base import PipelineOutput, ProcessingPipeline, decode_rgb, elapsed_ms, encode_image


class DirectDownlinkPipeline(ProcessingPipeline):
    def __init__(self, config: PipelineConfig, base_dir: Path | None = None):
        super().__init__(config, base_dir)
        self.format = config.params.get("format", "png")
        if self.format not in {"png", "jpeg", "passthrough"}:
            raise ValueError(f"Unknown downlink format: {self.format}")
        self.reencode = config.params.get("reencode", False)
        self.options = (
            {"quality": config.params.get("quality", 95)} if self.format == "jpeg" else {}
        )

    def run_onboard(self, image_path: Path) -> PipelineOutput:
        start = time.perf_counter_ns()
        raw = image_path.read_bytes()
        if self.format == "passthrough" or (
            self.format == "png" and not self.reencode and raw.startswith(b"\x89PNG\r\n\x1a\n")
        ):
            return PipelineOutput(True, len(raw), len(raw), elapsed_ms(start), 0.0, 0.0, raw)
        image = decode_rgb(raw)
        decode_ms = elapsed_ms(start)
        start = time.perf_counter_ns()
        payload = encode_image(image, self.format, **self.options)
        return PipelineOutput(
            True, len(raw), len(payload), decode_ms, 0.0, elapsed_ms(start), payload
        )
