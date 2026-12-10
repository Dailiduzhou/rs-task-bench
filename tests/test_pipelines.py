import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from rs_bench.dataset import load_manifest
from rs_bench.models import PipelineConfig, load_benchmark_config
from rs_bench.pipelines import (
    build_pipeline,
    compute_compression_ratio,
    compute_output_ratio,
    compute_volume_reduction_pct,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/samples/images/RS_0001.png"


def pipeline(kind, **params):
    return build_pipeline(PipelineConfig(path_id="test", type=kind, description="", params=params))


@pytest.mark.parametrize("codec", ["jpeg", "webp", "png", "jpeg2000"])
def test_codec_roundtrip(codec):
    p = pipeline("onboard_compress", codec=codec, lossless=True)
    output = p.run_onboard(SAMPLE)
    with Image.open(SAMPLE) as original:
        assert output.input_bytes == SAMPLE.stat().st_size != original.width * original.height * 3
        assert output.transmitted and output.filter_score is None
        assert output.output_bytes == len(output.ground_payload) > 0
        with Image.open(io.BytesIO(output.ground_payload)) as encoded:
            assert encoded.format == codec.upper()
        rgb = p.reconstruct_on_ground(output)
        assert rgb.mode == "RGB" and rgb.size == original.size
        if codec != "jpeg":
            np.testing.assert_array_equal(rgb, original)


def test_jpeg_quality():
    with Image.open(SAMPLE) as image:
        original = np.asarray(image, dtype=float)
    sizes, errors = [], []
    for quality in (20, 60):
        p = pipeline("onboard_compress", codec="jpeg", quality=quality, subsampling=2)
        output = p.run_onboard(SAMPLE)
        sizes.append(output.output_bytes)
        errors.append(np.mean((original - np.asarray(p.reconstruct_on_ground(output))) ** 2))
    assert sizes[0] < sizes[1]
    assert errors[0] > errors[1]


def test_direct_modes(tmp_path):
    path = tmp_path / "image.wrong-extension"
    meta = PngImagePlugin.PngInfo()
    meta.add_text("source", "original")
    Image.new("L", (23, 11), 50).save(path, "PNG", pnginfo=meta)
    for params in ({}, {"format": "passthrough", "reencode": True}):
        p = pipeline("direct_downlink", **params)
        output = p.run_onboard(path)
        assert output.ground_payload == path.read_bytes()
        assert output.input_bytes == output.output_bytes == path.stat().st_size
        assert compute_volume_reduction_pct(output.input_bytes, output.output_bytes) == 0
        assert p.reconstruct_on_ground(output).mode == "RGB"

    for params, fmt in (({"reencode": True}, "PNG"), ({"format": "jpeg"}, "JPEG")):
        output = pipeline("direct_downlink", **params).run_onboard(path)
        assert output.ground_payload != path.read_bytes()
        with Image.open(io.BytesIO(output.ground_payload)) as image:
            assert image.format == fmt
    Image.new("L", (23, 11)).save(path, "BMP")
    output = pipeline("direct_downlink").run_onboard(path)
    with Image.open(io.BytesIO(output.ground_payload)) as image:
        assert image.format == "PNG"


def test_ratios():
    assert compute_output_ratio(4, 6) == 1.5
    assert compute_volume_reduction_pct(4, 6) == -50
    assert compute_compression_ratio(4, 6) == 4 / 6
    assert compute_compression_ratio(4, -1) is None
    with pytest.raises(ValueError):
        compute_output_ratio(0, 1)


def test_fixed_sample_pipelines():
    config = load_benchmark_config(ROOT / "configs/benchmark_sample.yaml")
    manifest = ROOT / config.dataset.manifest_file
    samples = load_manifest(manifest)
    assert len(samples) == 24 and len(config.pipelines) == 6
    retained = {
        "filter_light_t035": set(range(1, 13)) | {15, 16, 19, 20, 23, 24},
        "filter_light_t065": {3, 4, 6, 8, 11, 12, 20},
    }
    for settings in config.pipelines:
        p = build_pipeline(settings, ROOT)
        assert (p.path_id, p.path_type) == (settings.path_id, settings.type)
        for sample in samples:
            path = manifest.parent / sample.image_relpath
            output = p.run_onboard(path)
            repeat = p.run_onboard(path)
            assert repeat.filter_score == output.filter_score
            assert repeat.ground_payload == output.ground_payload
            assert output.input_bytes == path.stat().st_size != sample.width * sample.height * 3
            assert min(output.decode_ms, output.compute_ms, output.encode_ms) >= 0
            if p.path_id in retained:
                number = int(sample.sample_id.removeprefix("RS_"))
                assert output.transmitted is (number in retained[p.path_id])
                assert 0 <= output.filter_score <= 1
            else:
                assert output.transmitted and output.filter_score is None
            rgb = p.reconstruct_on_ground(output)
            if output.transmitted:
                assert output.output_bytes == len(output.ground_payload) > 0
                assert rgb.mode == "RGB" and rgb.size == (sample.width, sample.height)
            else:
                assert output.ground_payload is None and rgb is None
                assert output.output_bytes == output.encode_ms == 0
                assert compute_output_ratio(output.input_bytes, 0) == 0
                assert compute_volume_reduction_pct(output.input_bytes, 0) == 100
                assert compute_compression_ratio(output.input_bytes, 0) is None


def test_onnx_contract(monkeypatch):
    calls = []

    class Session:
        def __init__(self, path, providers):
            self.path = Path(path).name

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, outputs, feed):
            x = feed["input"]
            calls.append(self.path)
            if self.path == "screener":
                assert x.shape == (1, 3, 16, 32) and x.dtype == np.float32
                assert x.max() <= 0  # (RGB / 255 - 1) / 2
                return [np.array([0.0])]
            return [x]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Session))
    p = pipeline("onboard_compress", codec="onnx", encoder_path="enc", decoder_path="dec")
    output = p.run_onboard(SAMPLE)
    assert calls == ["enc"] and output.output_bytes == len(output.ground_payload)
    with Image.open(SAMPLE) as image:
        np.testing.assert_array_equal(p.reconstruct_on_ground(output), image)
    assert calls == ["enc", "dec"]
    p = pipeline(
        "onboard_filter",
        backend="onnx",
        model_path="screener",
        input_size=[32, 16],
        mean=[1, 1, 1],
        std=[2, 2, 2],
        output_type="logit",
        score_threshold=0.5,
        transmit_format="webp",
        transmit_quality=30,
    )
    output = p.run_onboard(SAMPLE)
    assert output.filter_score == 0.5 and output.transmitted
    with Image.open(io.BytesIO(output.ground_payload)) as image:
        assert image.format == "WEBP"


@pytest.mark.parametrize(
    ("kind", "params", "required"),
    [
        ("onboard_filter", {"backend": "builtin"}, "model_path"),
        ("onboard_compress", {"codec": "onnx"}, "encoder_path"),
    ],
)
def test_missing_required_params(kind, params, required):
    with pytest.raises(ValueError, match=required):
        pipeline(kind, **params)


@pytest.mark.parametrize("backend,module", [("onnx", "onnxruntime"), ("torch", "torch")])
def test_missing_optional_runtime(monkeypatch, backend, module):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(RuntimeError, match=f"uv sync --frozen --extra {backend}"):
        pipeline("onboard_filter", backend=backend, model_path="model")
    if backend == "onnx":
        with pytest.raises(RuntimeError, match="uv sync --frozen --extra onnx"):
            pipeline("onboard_compress", codec="onnx", encoder_path="enc", decoder_path="dec")
