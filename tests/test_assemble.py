import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from spvqa.data.assemble import assemble, derive_seed, mean_depth_in_mask  # noqa: E402
from spvqa.data.qa import emit_qa  # noqa: E402
from spvqa.data.detect import Detection, Detector  # noqa: E402
from spvqa.data.relations import RelationParams  # noqa: E402


class FakeDetector(Detector):
    name = "fake"

    def detect(self, image):
        w, h = image.size
        m1 = np.zeros((h, w), bool)
        m1[10:60, 200:260] = True
        m2 = np.zeros((h, w), bool)
        m2[10:60, 10:70] = True
        return [Detection("cup", 0.9, (200, 10, 260, 60), m1), Detection("bowl", 0.8, (10, 10, 70, 60), m2),
                Detection("N/A", 0.9, (0, 0, 5, 5), None)]


class FakeDepth:
    def predict(self, image):
        return np.full((image.height, image.width), 2.5, np.float32)


def test_mean_depth_uses_mask_and_resizes_mask():
    d = np.arange(16, dtype=np.float32).reshape(4, 4)
    m = np.zeros((4, 4), bool)
    m[0, :] = True
    assert mean_depth_in_mask(d, m) == pytest.approx(1.5)
    small = np.zeros((2, 2), bool)
    small[0, :] = True   # nearest resize -> rows 0,1 of the 4x4 map
    assert mean_depth_in_mask(d, small) == pytest.approx(np.mean(d[:2]))
    assert mean_depth_in_mask(d, None, (0, 0, 2, 2)) == pytest.approx(np.mean(d[:2, :2]))
    assert np.isnan(mean_depth_in_mask(d, None, None))
    d[0, 0] = np.nan
    assert np.isfinite(mean_depth_in_mask(d, m))


def run(tmp_path, name):
    img = tmp_path / "imgs"
    img.mkdir(exist_ok=True)
    Image.new("RGB", (320, 240)).save(img / "a.jpg")
    out = tmp_path / name
    stats = assemble([img / "a.jpg"], out, params=RelationParams(), detector=FakeDetector(), depth=FakeDepth(),
                     emit=emit_qa(), emit_name="qa", seed=1, config={"x": 1})
    return out, stats


def test_assemble_writes_meta_and_is_deterministic(tmp_path):
    out1, s1 = run(tmp_path, "o1")
    out2, s2 = run(tmp_path, "o2")
    assert s1["outputs_sha256"] == s2["outputs_sha256"]
    meta = json.loads((out1 / "meta" / "a.json").read_text())
    assert meta["n_detected"] == 2 and meta["n_used"] == 2 and meta["complete"]
    assert {r[1] for r in meta["relations"]} == {"left", "right"}
    assert meta["objects"][0]["depth"] == 2.5
    rows = (out1 / "meta" / "a_meta.csv").read_text().splitlines()
    assert rows[0] == "class_names,object_uids,spatial_relationships" and any("right" in r for r in rows)
    lines = [json.loads(x) for x in (out1 / "qa.jsonl").read_text().splitlines()]
    assert {"question": "Where is the cup?", "answer": "To the right of the bowl."} == {
        k: next(x for x in lines if x["question"] == "Where is the cup?")[k] for k in ("question", "answer")}
    manifest = json.loads((out1 / "prepare_data.manifest.json").read_text())
    assert len(manifest["config_sha256"]) == 64


class CountingDetector(FakeDetector):
    def __init__(self, fail_on=None):
        self.seen, self.fail_on = [], fail_on

    def detect(self, image):
        self.seen.append(image.size)
        if self.fail_on is not None and len(self.seen) == self.fail_on:
            raise KeyboardInterrupt  # simulates an interrupted run
        return super().detect(image)


def _images(tmp_path, n=3):
    img = tmp_path / "imgs"
    img.mkdir(exist_ok=True)
    paths = []
    for i in range(n):
        Image.new("RGB", (320 + i, 240)).save(img / f"im{i}.jpg")
        paths.append(img / f"im{i}.jpg")
    return paths


def _run(paths, out, det, config=None):
    return assemble(
        paths,
        out,
        params=RelationParams(),
        detector=det,
        depth=FakeDepth(),
        emit=emit_qa(),
        emit_name="qa",
        seed=1,
        config=config or {"x": 1},
        split="train",
    )


def test_resume_after_interruption_matches_uninterrupted(tmp_path):
    paths = _images(tmp_path)
    full = _run(paths, tmp_path / "full", CountingDetector())
    out = tmp_path / "res"
    with pytest.raises(KeyboardInterrupt):
        _run(paths, out, CountingDetector(fail_on=3))  # images 0 and 1 are done, 2 is not
    assert (out / "meta" / "im1.json").exists() and not (out / "meta" / "im2.json").exists()
    det = CountingDetector()
    resumed = _run(paths, out, det)
    assert len(det.seen) == 1 and resumed["resumed"] == 2  # only the unfinished image is analysed
    assert resumed["outputs_sha256"] == full["outputs_sha256"]
    assert (out / "qa.jsonl").read_bytes() == (tmp_path / "full" / "qa.jsonl").read_bytes()
    assert (out / "meta_index.csv").read_bytes() == (tmp_path / "full" / "meta_index.csv").read_bytes()


def test_resume_refuses_a_different_config(tmp_path):
    paths = _images(tmp_path, 1)
    out = tmp_path / "o"
    _run(paths, out, CountingDetector())
    with pytest.raises(ValueError, match="different config"):
        _run(paths, out, CountingDetector(), config={"x": 2})


def test_manifest_lists_input_hashes(tmp_path):
    paths = _images(tmp_path, 1)
    sub = tmp_path / "subset.json"
    sub.write_text('{"images": []}', encoding="utf-8")
    out = tmp_path / "o"
    assemble(
        paths,
        out,
        params=RelationParams(),
        detector=FakeDetector(),
        depth=None,
        emit=emit_qa(),
        emit_name="qa",
        seed=1,
        config={"x": 1},
        inputs=[sub],
    )
    manifest = json.loads((out / "prepare_data.manifest.json").read_text())
    assert len(manifest["inputs"][str(sub)]) == 64


def test_derive_seed_stable_and_distinct():
    assert derive_seed(1, "a") == derive_seed(1, "a") != derive_seed(1, "b")
