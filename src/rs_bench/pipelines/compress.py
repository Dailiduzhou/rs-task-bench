import io
import time
from pathlib import Path

import numpy as np
from PIL import Image

from rs_bench.models import PipelineConfig

from .base import (
    PipelineOutput,
    ProcessingPipeline,
    elapsed_ms,
    encode_image,
    onnx_session,
    read_rgb,
)


class OnboardCompressPipeline(ProcessingPipeline):
    """ONNX encoder_path/decoder_path use one latent tensor, serialized as NPY.

    The encoder takes one float32 RGB NCHW image in [0, 1]. The decoder
    takes the latent and returns the reconstructed image in the same RGB convention.
    """

    def __init__(self, config: PipelineConfig, base_dir: Path | None = None):
        super().__init__(config, base_dir)
        params = config.params
        self.codec = params.get("codec", "jpeg")
        quality = params.get("quality", 75)
        self.options = {}
        if self.codec == "onnx":
            missing = [key for key in ("encoder_path", "decoder_path") if key not in params]
            if missing:
                raise ValueError(f"{self.path_id}: onnx compression requires {', '.join(missing)}")
            self.encoder = onnx_session(self.base_dir / params["encoder_path"])
            self.decoder = onnx_session(self.base_dir / params["decoder_path"])
        elif self.codec == "jpeg":
            self.options["quality"] = quality
            if "subsampling" in params:
                self.options["subsampling"] = params["subsampling"]
        elif self.codec == "webp":
            self.options.update(quality=quality, lossless=params.get("lossless", False))
        elif self.codec == "jpeg2000":
            if not params.get("lossless", "quality" not in params):
                if quality <= 0:
                    raise ValueError("Lossy JPEG2000 quality must be a positive PSNR in dB")
                self.options.update(irreversible=True, quality_mode="dB", quality_layers=[quality])
        elif self.codec != "png":
            raise ValueError(f"Unknown compression codec: {self.codec}")

    def run_onboard(self, image_path: Path) -> PipelineOutput:
        start = time.perf_counter_ns()
        image, input_bytes = read_rgb(image_path)
        decode_ms = elapsed_ms(start)
        compute_ms = 0.0
        if self.codec == "onnx":
            start = time.perf_counter_ns()
            tensor = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255
            latent = self.encoder.run(None, {self.encoder.get_inputs()[0].name: tensor})[0]
            compute_ms = elapsed_ms(start)
            start = time.perf_counter_ns()
            stream = io.BytesIO()
            np.save(stream, latent, allow_pickle=False)
            payload = stream.getvalue()
        else:
            # Pillow performs all codec work inside save().
            start = time.perf_counter_ns()
            payload = encode_image(image, self.codec, **self.options)
        return PipelineOutput(
            True, input_bytes, len(payload), decode_ms, compute_ms, elapsed_ms(start), payload
        )

    def reconstruct_on_ground(self, output: PipelineOutput) -> Image.Image | None:
        if self.codec != "onnx":
            return super().reconstruct_on_ground(output)
        if not output.transmitted or output.ground_payload is None:
            return None
        latent = np.load(io.BytesIO(output.ground_payload), allow_pickle=False)
        rgb = self.decoder.run(None, {self.decoder.get_inputs()[0].name: latent})[0]
        if rgb.ndim != 4 or rgb.shape[:2] != (1, 3) or not np.isfinite(rgb).all():
            raise ValueError("ONNX decoder must produce a finite [1, 3, H, W] RGB tensor")
        pixels = np.clip(rgb[0].transpose(1, 2, 0), 0, 1) * 255
        return Image.fromarray(np.rint(pixels).astype(np.uint8))
