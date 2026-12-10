"""Regenerate the synthetic civilian coastal scenes. No downloads or model inference."""

import argparse
import csv
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np

SIZE = 256
Y, X = np.mgrid[:SIZE, :SIZE]


def smooth_noise(rng, spacing):
    """Bilinearly interpolate a coarse stationary random field."""
    grid = rng.normal(size=(SIZE // spacing + 2,) * 2)
    i, j = Y // spacing, X // spacing
    u, v = X % spacing / spacing, Y % spacing / spacing
    return (1 - v) * ((1 - u) * grid[i, j] + u * grid[i, j + 1]) + v * (
        (1 - u) * grid[i + 1, j] + u * grid[i + 1, j + 1]
    )


def scene(index):
    rng = np.random.default_rng(42000 + index)
    coarse = smooth_noise(rng, 32)
    medium = smooth_noise(rng, 8)
    grain = rng.normal(size=X.shape)
    angle = rng.uniform(-np.pi, np.pi)
    across = X * np.cos(angle) + Y * np.sin(angle)
    crest = np.maximum(0, np.cos(across * rng.uniform(0.5, 1.2) + medium + coarse)) ** 5
    kind = (index - 1) % 4
    surface = 5 * coarse + 3 * medium + 2 * grain + (3 if kind == 0 else 14) * crest
    rgb = np.array([22, 62, 76]) + rng.uniform(-8, 8) + surface[..., None]
    if kind == 2:
        cloud = np.clip((coarse + 0.3 * medium - 0.12) * 0.83, 0, 0.93)[..., None]
        rgb = rgb * (1 - cloud) + (215 + 4 * grain[..., None]) * cloud
    if kind == 3:
        shore = 32 + 14 * np.sin(Y / 45) + 5 * medium + 3 * coarse
        land = np.array([119, 119, 83]) + (13 * medium + 9 * grain + 7 * coarse)[..., None]
        rgb = np.where((X < shore)[..., None], land, rgb)
        rgb += (52 * np.exp(-abs(X - shore) / 2))[..., None]

    boxes = []
    if index <= 12:
        count = 1 + (index - 1) % 3
        for k in range(count):
            cx = rng.integers(78, 221)
            cy = int((k + 0.5) * SIZE / count) + rng.integers(-12, 13)
            heading = rng.uniform(-np.pi, np.pi)
            along = (X - cx) * np.cos(heading) + (Y - cy) * np.sin(heading)
            cross = abs(-(X - cx) * np.sin(heading) + (Y - cy) * np.cos(heading))
            length = rng.uniform(9, 29)
            width = rng.uniform(2.7, 6.5)
            hull = (abs(along) < length / 2) & (
                cross < width / 2 * np.clip(1.5 - 2 * along / length, 0, 1)
            )
            wake_distance = -along - length / 2
            wake = np.exp(
                -abs(cross - 0.19 * wake_distance) / 1.1 - np.maximum(wake_distance, 0) / 12
            )
            rgb += ((wake_distance > 0) * wake * (20 + 7 * crest))[..., None]
            contrast = 43 + 13 * ((index - 1) % 4) + 8 * ((index - 1) // 4)
            rgb[hull] += contrast + (grain[hull] * 4)[:, None]
            rgb[hull & (abs(along) < length * 0.16)] += 30
            yy, xx = np.nonzero(hull)
            boxes.append(
                {
                    "x1": int(xx.min()),
                    "y1": int(yy.min()),
                    "x2": int(xx.max() + 1),
                    "y2": int(yy.max() + 1),
                    "label": "ship",
                }
            )
    return np.clip(rgb, 0, 255).astype(np.uint8), boxes


def png_bytes(rgb):
    def chunk(name, data):
        return (
            struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        )

    rows = b"".join(b"\0" + row.tobytes() for row in rgb)
    header = struct.pack(">2I5B", SIZE, SIZE, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def generate(directory):
    for subdirectory in ("images", "annotations"):
        (directory / subdirectory).mkdir(parents=True, exist_ok=True)
    with (directory / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "sample_id",
                "image_relpath",
                "annotation_relpath",
                "sha256",
                "width",
                "height",
                "channels",
                "has_target",
                "gt_target_count",
                "split_tag",
            ]
        )
        for index in range(1, 25):
            sample_id = f"RS_{index:04d}"
            rgb, boxes = scene(index)
            data = png_bytes(rgb)
            image = f"images/{sample_id}.png"
            annotation = f"annotations/{sample_id}.json"
            (directory / image).write_bytes(data)
            truth = {
                "sample_id": sample_id,
                "task_type": "object_detection",
                "has_target": bool(boxes),
                "label": None,
                "boxes": boxes,
            }
            (directory / annotation).write_text(
                json.dumps(truth, indent=2) + "\n", encoding="utf-8"
            )
            writer.writerow(
                [
                    sample_id,
                    image,
                    annotation,
                    hashlib.sha256(data).hexdigest(),
                    SIZE,
                    SIZE,
                    3,
                    str(bool(boxes)).lower(),
                    len(boxes),
                    "eval",
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/samples"
    )
    generate(parser.parse_args().out)
