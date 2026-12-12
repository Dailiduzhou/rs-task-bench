"""Build the fixed open-water vessel subset from the public Sentinel-2 dataset.

Input is a locally downloaded archive of "Sentinel-2 Multispectral Vessel
Dataset with Bounding Box Labels" (https://zenodo.org/records/15571607,
CC BY 4.0). This preparation step is the only place the archive is read;
benchmark runs use the exported files only.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import struct
import zipfile
from pathlib import Path

ARCHIVE_SHA256 = "1bc0611a37d69906a73f19a33b11ef1fb3bd8000a683e8b7fec84e10eeb877cd"
ARCHIVE_MD5 = "830a5e741425c736b3971055ff2e9a9f"  # checksum published by Zenodo
ROOT = "SEN2MS_Vessel_BBoxes"
SIZE = 128
LABEL = "ship"
SIDECAR = {"vessel": "vessel_AIS_and_misc.csv", "non-vessel": "non-vessel_and_misc.csv"}

MANIFEST_HEADER = [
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


def read_csv(archive, name):
    return list(csv.DictReader(io.TextIOWrapper(archive.open(name), encoding="utf-8-sig")))


def png_size(archive, name):
    """Read the IHDR fields; 1048 EXT previews are 129x129 despite the documentation."""
    with archive.open(name) as stream:
        return struct.unpack(">II", stream.read(24)[16:24])


def open_water_pool(archive):
    """Water-only chips (Land == 0) of every cloud level, in a stable order."""
    pool = {"vessel": [], "non-vessel": []}
    skipped = 0
    for region in sorted({n.split("/")[1] for n in archive.namelist() if n.startswith(ROOT)}):
        for kind, filename in SIDECAR.items():
            directory = f"{ROOT}/{region}/{kind}"
            if f"{directory}/{filename}" not in archive.namelist():
                continue
            for row in read_csv(archive, f"{directory}/{filename}"):
                if row["Land"] != "0":
                    continue
                stem = Path(row["Image_name"]).stem
                preview = f"{directory}/Preview/{stem}.png"
                if preview not in archive.namelist():
                    raise ValueError(f"{directory}: missing preview {stem}.png")
                if kind == "vessel" and f"{directory}/BBoxes/{stem}.txt" not in archive.namelist():
                    raise ValueError(f"{directory}: missing labels {stem}.txt")
                if png_size(archive, preview) != (SIZE, SIZE):
                    skipped += 1
                    continue
                pool[kind].append((directory, stem))
    return pool, skipped


def split_pool(pool, seed, first, second):
    """Draw a calibration partition and a benchmark partition that never overlap."""
    rng = random.Random(seed)
    drawn = {}
    for kind, entries in pool.items():
        if len(entries) < first[kind] + second[kind]:
            raise ValueError(
                f"only {len(entries)} water-only {kind} chips, need {first[kind] + second[kind]}"
            )
        shuffled = list(entries)
        rng.shuffle(shuffled)
        drawn[kind] = (shuffled[: first[kind]], shuffled[first[kind] :][: second[kind]])
    return ({k: v[0] for k, v in drawn.items()}, {k: v[1] for k, v in drawn.items()})


def boxes_from_yolo(text):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        _, xc, yc, width, height = (float(value) for value in line.split())
        x1, y1 = (xc - width / 2) * SIZE, (yc - height / 2) * SIZE
        x2, y2 = (xc + width / 2) * SIZE, (yc + height / 2) * SIZE
        x1, y1 = max(0.0, x1), max(0.0, y1)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"degenerate box: {line}")
        boxes.append(
            {"x1": round(x1, 4), "y1": round(y1, 4), "x2": round(x2, 4), "y2": round(y2, 4)}
        )
    if not boxes:
        raise ValueError("vessel chip without bounding boxes")
    return boxes


def export(archive, partition, out_dir, prefix):
    for subdirectory in ("images", "annotations"):
        (out_dir / subdirectory).mkdir(parents=True, exist_ok=True)
    ordered = [*partition["vessel"], *partition["non-vessel"]]
    rows = []
    for index, (directory, stem) in enumerate(ordered, 1):
        sample_id = f"{prefix}_{index:04d}"
        data = archive.read(f"{directory}/Preview/{stem}.png")
        vessel = directory.endswith("/vessel")
        boxes = (
            [
                box | {"label": LABEL}
                for box in boxes_from_yolo(
                    archive.read(f"{directory}/BBoxes/{stem}.txt").decode("utf-8")
                )
            ]
            if vessel
            else []
        )
        image = f"images/{sample_id}.png"
        annotation = f"annotations/{sample_id}.json"
        (out_dir / image).write_bytes(data)
        (out_dir / annotation).write_text(
            json.dumps(
                {
                    "sample_id": sample_id,
                    "task_type": "object_detection",
                    "has_target": vessel,
                    "label": None,
                    "boxes": boxes,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        rows.append(
            [
                sample_id,
                image,
                annotation,
                hashlib.sha256(data).hexdigest(),
                SIZE,
                SIZE,
                3,
                str(vessel).lower(),
                len(boxes),
                "eval",
            ]
        )
    with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(MANIFEST_HEADER)
        writer.writerows(rows)
    positives = sum(row[7] == "true" for row in rows)
    print(
        f"{out_dir}: {len(rows)} chips, {positives} positive, {sum(int(r[8]) for r in rows)} boxes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/public_vessel"
    )
    parser.add_argument("--calibration-out", type=Path)
    parser.add_argument("--positives", type=int, default=36)
    parser.add_argument("--negatives", type=int, default=24)
    parser.add_argument("--calibration-positives", type=int, default=60)
    parser.add_argument("--calibration-negatives", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sha256, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with args.zip.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha256.update(block)
            md5.update(block)
    if sha256.hexdigest() != ARCHIVE_SHA256 or md5.hexdigest() != ARCHIVE_MD5:
        raise SystemExit(f"{args.zip}: not the pinned public archive")

    with zipfile.ZipFile(args.zip) as archive:
        pool, skipped = open_water_pool(archive)
        pool = {kind: sorted(entries) for kind, entries in pool.items()}
        calibration, benchmark = split_pool(
            pool,
            args.seed,
            {"vessel": args.calibration_positives, "non-vessel": args.calibration_negatives},
            {"vessel": args.positives, "non-vessel": args.negatives},
        )
        if args.calibration_out:
            export(archive, calibration, args.calibration_out, "S2VC")
        export(archive, benchmark, args.out, "S2V")
    print("water-only pool", {kind: len(entries) for kind, entries in pool.items()})
    print("excluded water-only chips that are not 128x128:", skipped)


if __name__ == "__main__":
    main()
