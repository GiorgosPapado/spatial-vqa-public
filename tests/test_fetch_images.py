import hashlib
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fetch_images", Path(__file__).parents[1] / "scripts" / "fetch_images.py"
)
fi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fi)

NAME = "COCO_val2014_000000000042.jpg"
URL = f"https://images.cocodataset.org/val2014/{NAME}"


def jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (10, 120, 200)).save(buf, "JPEG")
    return buf.getvalue()


class FakeResp:
    def __init__(self, body: bytes, length: int | None = -1, final_url: str = URL):
        self._buf = io.BytesIO(body)
        self.headers = {} if length is None else {"Content-Length": str(len(body) if length == -1 else length)}
        self._final = final_url

    def __enter__(self):
        self._buf.seek(0)  # the same response object may be handed out on every retry
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return self._buf.read(n)

    def geturl(self):
        return self._final


class Opener:
    """Returns the queued responses (or raises queued exceptions) in order; records calls."""

    def __init__(self, *items):
        self.items, self.calls = list(items), []

    def __call__(self, url, timeout=None):
        self.calls.append((url, timeout))
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return item


def no_sleep(_):
    pass


def test_success_promotes_part_and_returns_sha(tmp_path):
    body = jpeg_bytes()
    target = tmp_path / NAME
    op = Opener(FakeResp(body))
    assert fi.fetch_one(URL, target, opener=op, sleep=no_sleep) == hashlib.sha256(body).hexdigest()
    assert target.read_bytes() == body and not list(tmp_path.glob("*.part"))
    assert op.calls[0][1] == 60.0  # a timeout on every request


def test_truncated_body_rejected_after_max_attempts(tmp_path):
    body = jpeg_bytes()
    op = Opener(FakeResp(body[:-10], length=len(body)))
    sleeps = []
    with pytest.raises(fi.FetchError, match="Content-Length"):
        fi.fetch_one(URL, tmp_path / NAME, opener=op, retries=3, backoff=2.0, sleep=sleeps.append)
    assert len(op.calls) == 3 and sleeps == [2.0, 4.0]  # stops at the maximum, backs off exponentially
    assert not (tmp_path / NAME).exists() and not list(tmp_path.glob("*.part"))


def test_missing_content_length_rejected(tmp_path):
    with pytest.raises(fi.FetchError, match="Content-Length"):
        fi.fetch_one(URL, tmp_path / NAME, opener=Opener(FakeResp(jpeg_bytes(), length=None)), retries=1)


def test_corrupt_jpeg_rejected(tmp_path):
    bad = jpeg_bytes()[:20] + b"\x00" * 50  # right length, not a decodable image
    with pytest.raises(fi.FetchError, match="not a valid image"):
        fi.fetch_one(URL, tmp_path / NAME, opener=Opener(FakeResp(bad)), retries=2, sleep=no_sleep)
    assert not (tmp_path / NAME).exists()


def test_retry_then_success(tmp_path):
    op = Opener(urllib.error.URLError("boom"), TimeoutError("slow"), FakeResp(jpeg_bytes()))
    fi.fetch_one(URL, tmp_path / NAME, opener=op, retries=4, sleep=no_sleep)
    assert len(op.calls) == 3 and (tmp_path / NAME).exists()


def test_non_https_refused_without_request(tmp_path):
    op = Opener(FakeResp(jpeg_bytes()))
    with pytest.raises(fi.FetchError, match="non-https"):
        fi.fetch_one(URL.replace("https", "http"), tmp_path / NAME, opener=op, retries=2, sleep=no_sleep)
    assert op.calls == []
    with pytest.raises(fi.FetchError, match="non-https"):  # downgrade through a redirect
        fi.fetch_one(URL, tmp_path / NAME, opener=Opener(FakeResp(jpeg_bytes(), final_url="http://x/y.jpg")), retries=1)


def test_fetch_split_writes_hash_manifest_and_reports_failures(tmp_path):
    good, bad = NAME, "COCO_val2014_000000000043.jpg"
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps({"images": [{"image_id": 42, "file_name": good}, {"image_id": 43, "file_name": bad}]}),
        encoding="utf-8",
    )
    body = jpeg_bytes()

    def opener(url, timeout=None):
        return FakeResp(body) if url.endswith(good) else FakeResp(body[:5], length=len(body))

    folder = tmp_path / "images" / "test2014"
    res = fi.fetch_split(manifest, folder, opener=opener, retries=1)
    assert res["ok"] == 1 and list(res["failed"]) == [bad]
    assert json.loads((folder / "images_sha256.json").read_text()) == {good: hashlib.sha256(body).hexdigest()}
    # an existing file is verified and hashed, not downloaded again
    urls = []

    def counting(url, timeout=None):
        urls.append(url)
        return opener(url, timeout)

    res = fi.fetch_split(manifest, folder, opener=counting, retries=1)
    assert res["ok"] == 1 and len(urls) == 1 and urls[0].endswith(bad)


def test_main_test_folder_override(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(fi, "fetch_split", lambda m, f: seen.append((m, f)) or {"requested": 0, "ok": 0, "failed": {}})
    args = ["--root", str(tmp_path), "--splits", "test"]
    assert fi.main(args) == 0
    assert fi.main([*args, "--test-manifest", "m.json", "--test-folder", str(tmp_path / "v2")]) == 0
    assert [f for _, f in seen] == [tmp_path / "images" / "test2014", tmp_path / "v2"]
    assert seen[1][0] == Path("m.json")


def test_coco_source_folder():
    assert fi.coco_source_folder("COCO_train2014_000000000009.jpg") == "train2014"
    assert fi.coco_source_folder(NAME) == "val2014"
    with pytest.raises(ValueError):
        fi.coco_source_folder("x.jpg")
