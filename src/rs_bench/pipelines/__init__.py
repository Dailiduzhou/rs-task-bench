from pathlib import Path

from rs_bench.models import PipelineConfig

from .base import (
    PipelineOutput,
    ProcessingPipeline,
    compute_compression_ratio,
    compute_output_ratio,
    compute_volume_reduction_pct,
)
from .compress import OnboardCompressPipeline
from .direct import DirectDownlinkPipeline
from .filter import OnboardFilterPipeline

__all__ = [
    "DirectDownlinkPipeline",
    "OnboardCompressPipeline",
    "OnboardFilterPipeline",
    "PipelineOutput",
    "ProcessingPipeline",
    "build_pipeline",
    "compute_compression_ratio",
    "compute_output_ratio",
    "compute_volume_reduction_pct",
]


def build_pipeline(config: PipelineConfig, base_dir: Path | None = None) -> ProcessingPipeline:
    pipeline = {
        "direct_downlink": DirectDownlinkPipeline,
        "onboard_compress": OnboardCompressPipeline,
        "onboard_filter": OnboardFilterPipeline,
    }[config.type]
    return pipeline(config, base_dir)
