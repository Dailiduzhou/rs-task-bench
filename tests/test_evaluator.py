import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rs_bench import evaluator
from rs_bench.dataset import (
    DatasetVerificationError,
    compute_sha256,
    load_annotation,
    load_manifest,
    verify_dataset_and_models,
)
from rs_bench.evaluator import (
    TaskEvaluator,
    compute_iou,
    compute_map_at_iou,
    compute_prf1,
    compute_sample_f1,
)
from rs_bench.models import BoundingBox, PipelineConfig, SampleAnnotation, load_benchmark_config
from rs_bench.pipelines import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_benchmark_config(ROOT / "configs/benchmark_sample.yaml")


def scene(path, count, brightness=220):
    img = Image.new("RGB", (90, 35))
    boxes = []
    for i in range(count):
        x = 5 + 25 * i
        ImageDraw.Draw(img).rectangle((x, 10, x + 8, 13), fill=(brightness,) * 3)
        boxes.append(BoundingBox(x1=x, y1=10, x2=x + 9, y2=14, label="ship"))
    img.save(path)
    return SampleAnnotation(
        sample_id=path.stem, task_type="object_detection", boxes=boxes, has_target=bool(boxes)
    )


def test_lossless_paths_share_metrics(tmp_path):
    path = tmp_path / "image.png"
    ann = scene(path, 2)
    judge = TaskEvaluator(CONFIG.evaluator, ROOT)
    lossless = PipelineConfig(
        type="onboard_compress", path_id="png", description="", params={"codec": "png"}
    )
    results = []
    for config in (CONFIG.pipelines[0], lossless):
        pipe = build_pipeline(config, ROOT)
        rgb = pipe.reconstruct_on_ground(pipe.run_onboard(path))
        with Image.open(path) as ref:
            res = judge.evaluate_sample(rgb, ann, ref)
        results.append(res)
        assert (res.tp, res.fp, res.fn) == (2, 0, 0)
        assert compute_sample_f1(res.tp, res.fp, res.fn) == 1
        assert compute_map_at_iou({"image": res.predicted_boxes}, {"image": ann}) == 1
        assert (res.psnr_db, res.ssim) == (100, 1)
    assert results[0] == results[1]


def test_filter_drop_counts_all_gt(tmp_path):
    pipe = build_pipeline(CONFIG.pipelines[-1], ROOT)
    judge = TaskEvaluator(CONFIG.evaluator, ROOT)
    annotations, predictions, results = {}, {}, []
    for idx, (count, brightness) in enumerate([(2, 220), (3, 52), (0, 0), (0, 0)]):
        path = tmp_path / f"s{idx}.png"
        ann = scene(path, count, brightness)
        output = pipe.run_onboard(path)
        res = judge.evaluate_sample(pipe.reconstruct_on_ground(output), ann)
        if idx == 1:
            assert output.transmitted is False and output.output_bytes == 0
            assert (res.tp, res.fp, res.fn) == (0, 0, 3)
            assert res.missed_positive_sample and res.predicted_boxes == []
            assert res.psnr_db is res.ssim is None
        annotations[ann.sample_id] = ann
        predictions[ann.sample_id] = res.predicted_boxes
        results.append(res)
    counts = [sum(getattr(r, k) for r in results) for k in ("tp", "fp", "fn")]
    assert counts == [2, 0, 3]
    assert compute_prf1(*counts)[1] == compute_map_at_iou(predictions, annotations) == 2 / 5


def test_classification_decisions(tmp_path):
    path = tmp_path / "rule.json"
    path.write_text(
        json.dumps(
            {
                "algorithm": "mean_luminance_threshold",
                "luminance_weights": [0.3, 0.6, 0.1],
                "threshold_dn": 100,
                "positive_label": "vessel",
            }
        )
    )
    cfg = CONFIG.evaluator.model_copy(
        update={
            "task_type": "classification",
            "model_path": path.name,
            "model_sha256": compute_sha256(path),
        }
    )
    judge = TaskEvaluator(cfg, tmp_path)
    white = Image.new("RGB", (3, 3), "white")
    for img, target, truth, expected in [
        (None, True, "vessel", (0, 0, 1, True, False, "NEGATIVE")),
        (None, False, "background", (0, 0, 0, False, True, "NEGATIVE")),
        (white, True, "vessel", (1, 0, 0, False, True, "vessel")),
        (white, True, "other", (0, 0, 1, False, False, "vessel")),
        (white, False, "background", (0, 1, 0, False, False, "vessel")),
    ]:
        ann = SampleAnnotation(
            sample_id="s", task_type="classification", label=truth, has_target=target
        )
        r = judge.evaluate_sample(img, ann)
        assert (
            r.tp,
            r.fp,
            r.fn,
            r.missed_positive_sample,
            r.correct_classification,
            r.predicted_label,
        ) == expected
    path.write_text("{}")
    with pytest.raises(DatasetVerificationError, match="SHA256"):
        TaskEvaluator(cfg, tmp_path)


def test_ranked_matching_and_ap():
    a = BoundingBox(x1=0, y1=0, x2=4, y2=4)
    b = BoundingBox(x1=2, y1=0, x2=6, y2=4)
    assert compute_iou(a, b) == pytest.approx(1 / 3)
    truth = SampleAnnotation(
        sample_id="s", boxes=[a, b], has_target=True, task_type="object_detection"
    )
    false = a.model_copy(update={"label": "wrong", "score": 0.99})
    pred = [
        b.model_copy(update={"score": 0.4}),
        false,
        a.model_copy(update={"score": 0.8}),
        a.model_copy(update={"score": 0.7}),
    ]
    # Global order FP, TP, duplicate FP, TP. Precision envelope at both hits is 1/2.
    assert compute_map_at_iou({"s": pred}, {"s": truth}) == 0.5
    assert compute_map_at_iou({}, {"s": truth}) == 0
    empty = truth.model_copy(update={"boxes": [], "has_target": False})
    assert compute_map_at_iou({}, {"s": empty}) == compute_sample_f1(0, 0, 0) == 1
    assert compute_map_at_iou({"s": [false]}, {"s": empty}) == 0


def test_fixed_dataset_quality():
    assert verify_dataset_and_models(CONFIG, ROOT).sample_count == 24
    manifest = ROOT / CONFIG.dataset.manifest_file
    records = load_manifest(manifest)
    judge = TaskEvaluator(CONFIG.evaluator, ROOT)
    scores, ssim = [], []
    for cfg in CONFIG.pipelines[:3]:
        pipe = build_pipeline(cfg, ROOT)
        predictions, annotations, results = {}, {}, []
        for sample in records:
            path = manifest.parent / sample.image_relpath
            ann = load_annotation(manifest.parent / sample.annotation_relpath, sample.sample_id)
            with Image.open(path) as ref:
                result = judge.evaluate_sample(
                    pipe.reconstruct_on_ground(pipe.run_onboard(path)),
                    ann,
                    ref if cfg.type == "onboard_compress" else None,
                )
            predictions[sample.sample_id] = result.predicted_boxes
            annotations[sample.sample_id] = ann
            results.append(result)
        counts = [sum(getattr(r, k) for r in results) for k in ("tp", "fp", "fn")]
        recall, f1 = compute_prf1(*counts)[1:]
        scores.append((recall, f1, compute_map_at_iou(predictions, annotations)))
        if cfg.type == "onboard_compress":
            ssim.append(np.mean([r.ssim for r in results]))
    recall, f1, ap = scores[0]
    assert recall >= 0.9 and f1 >= 0.79 and ap >= 0.9
    assert scores[-1] != scores[0]
    assert 0 < ssim[1] < ssim[0] < 1


def test_evaluator_independent():
    tree = ast.parse(Path(evaluator.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            names = [alias.name for alias in node.names] + [getattr(node, "module", "") or ""]
            assert all("pipelines" not in name.split(".") for name in names)


@pytest.mark.parametrize("backend,module", [("onnx", "onnxruntime"), ("torch", "torch")])
def test_missing_optional_inference(monkeypatch, backend, module):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(RuntimeError, match=f"--extra {backend}"):
        TaskEvaluator(CONFIG.evaluator.model_copy(update={"backend": backend}), ROOT)


@pytest.mark.parametrize("backend", ["onnx", "torch"])
def test_neural_output_parsing_and_nms(monkeypatch, backend):
    rows = np.array([[1, 2, 8, 6, 0.8, 0], [1, 2, 8, 6, 0.6, 0], [0, 0, 1, 1, 0.1, 0]])
    current = [rows]

    def infer(x):
        assert x.dtype == np.float32 and x.shape == (1, 3, 10, 10)
        return current[0]

    if backend == "onnx":

        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name="rgb")]

            def run(self, _, feed):
                return [infer(feed["rgb"])]

        monkeypatch.setitem(
            sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **kw: Session())
        )
    else:
        from contextlib import nullcontext

        model = SimpleNamespace(eval=lambda: infer)
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(
                jit=SimpleNamespace(load=lambda *a, **kw: model),
                no_grad=nullcontext,
                from_numpy=lambda x: x,
            ),
        )
    params = {"labels": ["ship", "other"], "input_size": [10, 10]}
    cfg = CONFIG.evaluator.model_copy(update={"backend": backend, "extra_params": params})
    judge = TaskEvaluator(cfg, ROOT)
    rgb = Image.new("RGB", (20, 20))
    box = BoundingBox(x1=2, y1=4, x2=16, y2=12, label="ship")
    ann = SampleAnnotation(
        sample_id="s", boxes=[box], task_type="object_detection", has_target=True
    )
    res = judge.evaluate_sample(rgb, ann)
    assert (res.tp, res.fp, res.fn) == (1, 0, 0)
    current[0] = np.array([[4.0, 2.0]])
    judge = TaskEvaluator(cfg.model_copy(update={"task_type": "classification"}), ROOT)
    ann = ann.model_copy(update={"task_type": "classification", "label": "ship"})
    assert judge.evaluate_sample(rgb, ann).correct_classification


def test_formal_classification_accuracy_snapshot(tmp_path, monkeypatch):
    import csv

    from rs_bench import runner
    from rs_bench.models import RunMetadata

    cfg = CONFIG.model_copy(deep=True)
    cfg.pipelines = cfg.pipelines[:1]
    cfg.power.backend = "estimated"
    cfg.power.idle_baseline_s = cfg.experiment.cooldown_s = 0
    cfg.experiment.warmup_runs = 2
    cfg.experiment.repeat_runs = 2
    cfg.experiment.measurement_mode = "per_sample"
    manifest = ROOT / cfg.dataset.manifest_file
    records = load_manifest(manifest)
    small_manifest = tmp_path / "manifest.csv"
    with small_manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(type(records[0]).model_fields))
        writer.writeheader()
        for record in (records[0], records[-1]):
            ann = SampleAnnotation(
                sample_id=record.sample_id,
                task_type="classification",
                has_target=record.has_target,
                label="ship" if record.has_target else "BACKGROUND",
            )
            ann_path = tmp_path / f"{record.sample_id}.json"
            ann_path.write_text(ann.model_dump_json())
            writer.writerow(
                record.model_dump()
                | {
                    "annotation_relpath": str(ann_path),
                    "image_relpath": str(manifest.parent / record.image_relpath),
                }
            )
    cfg.dataset.manifest_file = str(small_manifest)
    model_path = tmp_path / "model.json"
    model_path.write_text(
        json.dumps(
            {
                "algorithm": "mean_luminance_threshold",
                "luminance_weights": [0.299, 0.587, 0.114],
                "threshold_dn": 0,
                "positive_label": "ship",
            }
        )
    )
    cfg.evaluator = cfg.evaluator.model_copy(
        update={
            "task_type": "classification",
            "model_path": str(model_path),
            "model_sha256": compute_sha256(model_path),
        }
    )
    calls = 0
    real_evaluate = TaskEvaluator.evaluate_sample

    def evaluate(self, image, annotation, reference_image=None):
        nonlocal calls
        calls += 1
        if calls <= 4:
            raise RuntimeError("warmup only")
        return real_evaluate(self, image, annotation, reference_image)

    monkeypatch.setattr(TaskEvaluator, "evaluate_sample", evaluate)
    result = runner.run_benchmark(cfg, tmp_path, ROOT)
    meta = RunMetadata.model_validate_json(result.metadata_path.read_bytes())
    assert meta.evaluator_snapshot["accuracy_by_path"] == {"direct_png": 0.5}
    assert len(meta.known_failures) == 4 and all(f["is_warmup"] for f in meta.known_failures)
    with result.raw_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["repeat_idx"]) for row in rows] == [-1, -1, 0, 0, 1, 1, 2, 2]
    assert all(row["loop_count"] == "1" and row["measurement_mode"] == "per_sample" for row in rows)
