"""Tests for the demo with the fake backend (no model)."""
import io
import threading
from functools import partial

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from image2fen import serve  # noqa: E402


def png(size=(40, 30), **save_args):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, "PNG", **save_args)
    return buf.getvalue()


def test_a_possible_board_gets_a_lichess_link():
    a = serve.build_answer({"pred": "44/8/4k3/8/2K5/8/3P4/8", "truncated": False})
    assert (a["status"], a["fen"]) == ("ok", "8/8/4k3/8/2K5/8/3P4/8")  # normalised
    assert a["lichess_url"] == "https://lichess.org/analysis/8/8/4k3/8/2K5/8/3P4/8_w_-_-_0_1"


@pytest.mark.parametrize("pred, truncated, reason", [
    ("8/8/4k3/8/8/8/8/8", False, "white_kings"),
    ("no idea", False, "malformed"),
    ("", False, "malformed"),
    (serve.FAKE_FEN, True, "truncated"),
])
def test_the_demo_abstains(pred, truncated, reason):
    a = serve.build_answer({"pred": pred, "truncated": truncated})
    assert (a["status"], a["message"], a["reason"]) == ("abstain", "Je ne sais pas", reason)
    assert a["fen"] is None and a["lichess_url"] is None


def test_load_image_applies_the_exif_rotation():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated by 90 degrees
    assert serve.load_image(png((40, 30), exif=exif)).size == (30, 40)


def test_load_image_rejects_bad_files(monkeypatch):
    for data in (b"", b"not an image", png()[:30]):
        with pytest.raises(ValueError):
            serve.load_image(data)
    monkeypatch.setattr(serve, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="too large"):
        serve.load_image(png())


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    return lambda backend=serve.fake_backend, size=512: TestClient(serve.create_app(backend, size))


def test_api_returns_a_board(client):
    r = client().post("/fen", content=png())
    assert r.status_code == 200
    assert r.json()["fen"] == serve.FAKE_FEN and r.json()["backend"] == "fake"


def test_api_abstains(client):
    r = client(partial(serve.fake_backend, pred="8/8/8/8/8/8/8/8")).post("/fen", content=png())
    assert (r.status_code, r.json()["status"], r.json()["reason"]) == (200, "abstain", "white_kings")


def test_api_resizes_like_the_evaluation(client):
    seen = []

    def backend(img):
        seen.append((img.size, img.mode, threading.current_thread() is threading.main_thread()))
        return serve.fake_backend(img)

    client(backend, 448).post("/fen", content=png())
    assert seen == [((448, 448), "RGB", False)]


def test_api_errors_do_not_leak_details(client, monkeypatch):
    def broken(img):
        raise RuntimeError("/secret/path")

    r = client(broken).post("/fen", content=png())
    assert r.status_code == 502 and "secret" not in r.text
    assert client().post("/fen", content=b"not an image").status_code == 400
    monkeypatch.setattr(serve, "MAX_BYTES", 10)
    assert client().post("/fen", content=png()).status_code == 413


def test_page_is_self_contained(client):
    c = client()
    page = c.get("/")
    assert page.status_code == 200 and 'id="file"' in page.text
    assert "http://" not in page.text and "https://" not in page.text  # no CDN
    assert "innerHTML" not in page.text
    assert c.get("/health").json() == {"status": "ok", "backend": "fake"}
