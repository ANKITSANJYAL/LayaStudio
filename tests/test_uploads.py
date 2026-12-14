"""POST /api/uploads: dataset files streamed to the studio's disk, then made datasets by id.

The page used to read a file into a string and send it inside a JSON body (512 MB at most,
all of it in memory twice over). Now the file is the request's body, copied to disk a piece
at a time; POST /api/datasets names the upload. Texts in the body still work as before.
"""

import hashlib
import http.client
import json
from urllib.parse import quote, urlparse

import pytest
from common import QUESTIONS, make_rows
from test_server import KEY, call, studio  # noqa: F401 - studio is a fixture

from systemone_studio import engine, server


def jsonl(rows):
    return "\n".join(json.dumps(r) for r in rows)


def send(base, data, name="train.jsonl", headers=None, key=KEY):
    """POST a file as /api/uploads takes it: (status, JSON)."""
    port = urlparse(base).port
    sent = {"Content-Type": "application/octet-stream", "Authorization": f"Bearer {key}"}
    sent.update(headers or {})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("POST", "/api/uploads?name=" + quote(name), body=data, headers=sent)
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b"null")
    finally:
        conn.close()


def test_an_uploaded_file_makes_the_dataset_its_text_made(studio):  # noqa: F811
    base, app = studio
    text = jsonl(make_rows(80))
    test_text = jsonl(make_rows(20, seed=1))
    status, up = send(base, text.encode())
    assert status == 201 and up["size"] == len(text.encode())
    assert up["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    _, test_up = send(base, test_text.encode(), "test.jsonl")
    status, meta = call(
        base,
        "/api/datasets",
        {
            "name": "up",
            "questions": QUESTIONS,
            "train": {"upload": up["upload"], "name": "train.jsonl"},
            "test": {"upload": test_up["upload"], "name": "test.jsonl"},
        },
    )
    assert status == 201, meta
    by_text = engine.create_dataset(
        "up", QUESTIONS, text, "train.jsonl", test_text, "test.jsonl", workspace=app.workspace / "x"
    )
    assert meta["sha256"] == by_text["sha256"] and meta["rows"] == by_text["rows"]
    assert meta["files"] == {"train": "train.jsonl", "test": "test.jsonl"}
    # Used uploads are removed with their dataset made.
    assert not list((app.workspace / "uploads").iterdir())
    status, shown = call(base, f"/api/datasets/{meta['id']}")
    assert status == 200 and len(shown["sample"]) == min(30, meta["rows"]["train"])


def test_texts_in_the_body_still_make_datasets(studio):  # noqa: F811
    base, _ = studio
    text = jsonl(make_rows(40))
    status, meta = call(
        base,
        "/api/datasets",
        {"name": "t", "questions": QUESTIONS, "train": {"text": text, "name": "t.jsonl"}},
    )
    assert status == 201 and sum(meta["rows"].values()) == 40


def test_an_upload_a_dataset_refuses_stays_for_another_try(studio):  # noqa: F811
    base, app = studio
    _, up = send(base, jsonl(make_rows(40)).encode())
    body = {"questions": {"bad": {"type": "nope"}}, "train": {"upload": up["upload"]}}
    status, error = call(base, "/api/datasets", body)
    assert status == 400 and "Unknown question type" in error["error"]
    body["questions"] = QUESTIONS
    status, meta = call(base, "/api/datasets", body)
    assert status == 201 and sum(meta["rows"].values()) == 40
    status, error = call(base, "/api/datasets", body)  # used: gone
    assert status == 400 and "upload is gone" in error["error"]


@pytest.mark.parametrize(
    "headers, status",
    [
        ({"Content-Type": "application/json"}, 415),
        ({"Content-Type": "text/plain"}, 415),
        ({"Transfer-Encoding": "chunked"}, 411),
    ],
)
def test_an_upload_is_a_file_with_its_length(studio, headers, status):  # noqa: F811
    base, app = studio
    got, _ = send(base, b"{}", headers=headers)
    assert got == status
    assert not (app.workspace / "uploads").exists() or not list(
        (app.workspace / "uploads").iterdir()
    )


def test_an_upload_needs_the_key_and_this_machine(studio):  # noqa: F811
    base, _ = studio
    assert send(base, b"x", key="wrong-key-0123456789")[0] == 401
    assert send(base, b"x", headers={"Origin": "https://evil.example"})[0] == 403


def test_uploads_are_named_by_their_ids_only(studio):  # noqa: F811
    base, app = studio
    for bad in ("../../questions", "x" * 32, "", None, 5):
        status, error = call(
            base, "/api/datasets", {"questions": QUESTIONS, "train": {"upload": bad}}
        )
        assert status == 400
    _, up = send(base, b"{}", name="../../evil/..\\name.jsonl")
    info = json.loads((app.workspace / "uploads" / f"{up['upload']}.json").read_text())
    assert info["name"] == "name.jsonl"


def test_a_file_over_the_limit_is_refused_before_it_is_read(studio, monkeypatch):  # noqa: F811
    base, app = studio
    monkeypatch.setenv("SYSTEMONE_STUDIO_MAX_UPLOAD_MB", "1")
    status, error = send(base, b"x" * (2 * 2**20))
    assert status == 413 and "SYSTEMONE_STUDIO_MAX_UPLOAD_MB" in error["error"]
    assert not list((app.workspace / "uploads").glob("*"))


def test_a_full_disk_is_said_before_the_file_is_read(studio, monkeypatch):  # noqa: F811
    base, _ = studio

    class Usage:
        free = 1024

    monkeypatch.setattr(engine.shutil, "disk_usage", lambda _: Usage)
    status, error = send(base, b"x" * 4096)
    assert status == 507 and "disk space" in error["error"]


def test_a_file_that_stops_arriving_leaves_nothing(studio):  # noqa: F811
    base, app = studio
    port = urlparse(base).port
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.putrequest("POST", "/api/uploads?name=t.jsonl")
    conn.putheader("Authorization", f"Bearer {KEY}")
    conn.putheader("Content-Type", "application/octet-stream")
    conn.putheader("Content-Length", str(10 * 2**20))
    conn.endheaders()
    conn.send(b"x" * 100_000)
    conn.sock.shutdown(1)  # the client goes away halfway
    response = conn.getresponse()
    assert response.status == 400
    conn.close()
    assert not list((app.workspace / "uploads").glob("*"))


def test_the_upload_limit_setting_is_checked_at_start(monkeypatch):
    assert server.max_upload({}) == server.MAX_UPLOAD
    assert server.max_upload({"SYSTEMONE_STUDIO_MAX_UPLOAD_MB": "100"}) == 100 * 2**20
    with pytest.raises(SystemExit, match="whole number"):
        server.max_upload({"SYSTEMONE_STUDIO_MAX_UPLOAD_MB": "lots"})
