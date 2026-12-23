import pytest

from spvqa.cli import STAGES, build_parser, main


@pytest.mark.parametrize("stage", list(STAGES))
def test_stage_is_stub_with_clear_message(stage):
    assert stage == "export-onnx"  # evaluate and infer are implemented (Phase 4); only export-onnx is a stub
    with pytest.raises(NotImplementedError, match=stage):
        main([stage])


@pytest.mark.parametrize("command", ["evaluate", "infer"])
def test_evaluate_and_infer_are_real_commands_not_stubs(command):
    assert command not in STAGES
    with pytest.raises(SystemExit):  # argparse: required arguments missing, rather than NotImplementedError
        main([command])


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_info_runs(capsys):
    assert main(["info"]) == 0
    assert "seed" in capsys.readouterr().out


def test_prepare_data_wires_depth_section_end_to_end(tmp_path, monkeypatch):
    """Regression (integration run): the CLI must build the configured depth backend through the registry,
    pass cache_dir as a string, and assemble must call its predict(); a fake backend stands in for the model."""
    np = pytest.importorskip("numpy")
    PIL_Image = pytest.importorskip("PIL.Image")
    from spvqa import config as cfgmod
    from spvqa.data import depth as depth_mod
    from spvqa.data import detect as detect_mod

    seen = {}

    class FakeDet(detect_mod.Detector):
        def __init__(self, **kw):
            seen["det"] = kw

        def detect(self, image):
            w, h = image.size
            m = np.zeros((h, w), bool)
            m[10:50, 10:50] = True
            m2 = np.zeros((h, w), bool)
            m2[10:50, 150:190] = True
            return [detect_mod.Detection("cup", 0.9, (10, 10, 50, 50), m),
                    detect_mod.Detection("bowl", 0.9, (150, 10, 190, 50), m2)]

    class FakeDepth(depth_mod.DepthEstimator):
        def __init__(self, **kw):
            seen["depth"] = kw

        def predict(self, image):
            return np.full((image.height, image.width), 2.0, np.float32)

    detect_mod.register_detector("fake_det", FakeDet)
    depth_mod.register_depth_estimator("fake_depth", FakeDepth)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    PIL_Image.new("RGB", (200, 100)).save(imgs / "a.jpg")
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 1\ndetector: {name: fake_det, score_threshold: 0.35, mask_threshold: 0.5}\n"
                   "depth: {name: fake_depth, model_id: m, dtype: fp32, device: null}\n", encoding="utf-8")
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path / "root"))
    cfgmod.get_settings.cache_clear()
    out = tmp_path / "out"
    assert main(["--config", str(cfg), "prepare-data", "--images", str(imgs), "--out", str(out)]) == 0
    cfgmod.get_settings.cache_clear()
    assert isinstance(seen["depth"]["cache_dir"], str) and seen["depth"]["cache_dir"].endswith("hf")
    assert seen["depth"]["model_id"] == "m" and seen["det"]["score_threshold"] == 0.35
    import json

    scene = json.loads((out / "meta" / "a.json").read_text(encoding="utf-8"))
    assert [o["depth"] for o in scene["objects"]] == [2.0, 2.0]
    assert (out / "qa.jsonl").exists()
    assert set(json.loads((out / "prepare_data.manifest.json").read_text(encoding="utf-8"))["metrics"]["timings_s"]) == {
        "detect", "depth", "total"}


def test_prepare_data_subset_labels_only_listed_images_and_records_split(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    PIL_Image = pytest.importorskip("PIL.Image")
    import json

    from spvqa import config as cfgmod
    from spvqa.data import detect as detect_mod

    class FakeDet(detect_mod.Detector):
        def __init__(self, **kw):
            pass

        def detect(self, image):
            w, h = image.size
            m = np.zeros((h, w), bool)
            m[10:50, 10:50] = True
            m2 = np.zeros((h, w), bool)
            m2[10:50, 150:190] = True
            return [
                detect_mod.Detection("cup", 0.9, (10, 10, 50, 50), m),
                detect_mod.Detection("bowl", 0.9, (150, 10, 190, 50), m2),
            ]

    detect_mod.register_detector("fake_det2", FakeDet)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for n in ("keep.jpg", "extra.jpg"):
        PIL_Image.new("RGB", (200, 100)).save(imgs / n)
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"images": [{"image_id": 1, "file_name": "keep.jpg"}]}), encoding="utf-8")
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 1\ndetector: {name: fake_det2}\n", encoding="utf-8")
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path / "root"))
    cfgmod.get_settings.cache_clear()
    out = tmp_path / "out"
    assert (
        main(
            [
                "--config",
                str(cfg),
                "prepare-data",
                "--images",
                str(imgs),
                "--out",
                str(out),
                "--subset",
                str(subset),
                "--split",
                "val",
            ]
        )
        == 0
    )
    cfgmod.get_settings.cache_clear()
    assert [p.name for p in (out / "meta").glob("*.json")] == ["keep.json"]
    rows = [json.loads(line) for line in (out / "qa.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and {r["split"] for r in rows} == {"val"}
    assert str(subset) in json.loads((out / "prepare_data.manifest.json").read_text(encoding="utf-8"))["inputs"]


def test_select_test_cli_writes_manifest(tmp_path, monkeypatch):
    import json

    from spvqa import config as cfgmod
    from spvqa.data.subset import SubsetConfig, select_split
    from test_subset import make_coco

    coco = make_coco("val", 100, 3, 500000)
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "instances_val2014.json").write_text(json.dumps(coco), encoding="utf-8")
    val = select_split(coco, "val", 10, SubsetConfig(seed=42))["images"]
    (tmp_path / "val.json").write_text(json.dumps({"images": val}), encoding="utf-8")
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path / "root"))
    cfgmod.get_settings.cache_clear()
    out = tmp_path / "splits" / "t.json"
    assert (
        main(
            [
                "select-test",
                "--annotations-dir",
                str(ann),
                "--val-subset",
                str(tmp_path / "val.json"),
                "--n-test",
                "20",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    cfgmod.get_settings.cache_clear()
    m = json.loads(out.read_text(encoding="utf-8"))
    assert m["seed"] == 42 and len(m["images"]) == 20 and len(m["annotations_sha256"]) == 64
    assert not {i["image_id"] for i in m["images"]} & {i["image_id"] for i in val}

    second = tmp_path / "splits" / "t2.json"
    args = ["select-test", "--annotations-dir", str(ann), "--val-subset", str(tmp_path / "val.json")]
    args += ["--n-test", "20", "--exclude-manifest", str(out), "--out", str(second)]
    assert main(args) == 0
    m2 = json.loads(second.read_text(encoding="utf-8"))
    assert not {i["image_id"] for i in m2["images"]} & {i["image_id"] for i in m["images"]}
    assert [(e["name"], e["n"], len(e["sha256"])) for e in m2["excluded_manifests"]] == [("splits/t.json", 20, 64)]
    before = second.read_bytes()
    with pytest.raises(SystemExit, match="never overwritten"):
        main(args)
    assert second.read_bytes() == before
    cfgmod.get_settings.cache_clear()
