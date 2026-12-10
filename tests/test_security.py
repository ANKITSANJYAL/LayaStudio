"""The studio's local API under hostile or broken clients: a key for every request, requests
only from this machine's own pages, request bodies read exactly as declared, and query
numbers that count. Nothing here needs MLX, PyTorch or a model."""

import http.client
import json
import os
import re
import socket
from urllib.parse import urlparse

import pytest
from test_server import KEY, call, studio  # noqa: F401 - studio is a fixture

from systemone_studio import engine, environment, server


def port_of(studio):  # noqa: F811
    return urlparse(studio[0]).port


def auth_lines():
    """The headers every request carries besides Host: the test studio's key."""
    return [f"Authorization: Bearer {KEY}"]


def raw(port, method, path, *, key=KEY, cookie=None, body=None, headers=None):
    """One request: (status, headers, body bytes). key=None sends no key at all."""
    sent = {}
    if key is not None:
        sent["Authorization"] = f"Bearer {key}"
    if cookie is not None:
        sent["Cookie"] = cookie
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        sent["Content-Type"] = "application/json"
    sent.update(headers or {})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, body=data, headers=sent)
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


# ----------------------------------------------------------------------------- the key

WITHOUT_KEY = [
    ("GET", "/api/state", None),
    ("GET", "/api/jobs", None),
    ("GET", "/api/account", None),
    ("GET", "/docs/logo.svg", None),
    ("POST", "/api/jobs", {"kind": "example", "name": "emotion"}),
    ("POST", "/api/account/logout", {}),
    ("POST", "/api/predict", {"models": [], "questions": {}, "state": "x"}),
    ("DELETE", "/api/runs/some-run", {}),
]


@pytest.mark.parametrize(("method", "path", "body"), WITHOUT_KEY)
def test_every_route_refuses_a_request_without_the_key(studio, method, path, body):  # noqa: F811
    status, headers, data = raw(port_of(studio), method, path, key=None, body=body)
    assert status == 401
    assert headers["Content-Type"].startswith("application/json")
    assert "start link" in json.loads(data)["error"]


@pytest.mark.parametrize("wrong", ["nope", KEY[:-1], KEY + "x", KEY.upper(), " " + KEY + "x"])
def test_a_wrong_key_is_refused(studio, wrong):  # noqa: F811
    status, _, _ = raw(port_of(studio), "GET", "/api/state", key=wrong)
    assert status == 401


def test_the_page_itself_stays_locked_without_the_key(studio):  # noqa: F811
    status, headers, data = raw(port_of(studio), "GET", "/", key=None)
    page = data.decode()
    assert status == 401
    assert headers["Content-Type"].startswith("text/html")
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert "start link" in page and "?token=" in page
    assert "<script" not in page  # the locked page runs nothing and shows nothing of the app
    assert "System One Studio" in page and server.PAGE[:200] not in page


def test_the_start_link_trades_the_key_for_a_cookie(studio):  # noqa: F811
    port = port_of(studio)
    status, headers, _ = raw(port, "GET", f"/?token={KEY}", key=None)
    assert status == 303
    assert headers["Location"] == "/"  # the key does not stay in the address bar or history
    cookie = headers["Set-Cookie"]
    name = f"studio-key-{port}"
    assert cookie.startswith(f"{name}={KEY};")
    for attribute in ("HttpOnly", "SameSite=Strict", "Path=/"):
        assert attribute in cookie
    # The cookie alone now opens the page and the API, as it does in the browser.
    status, _, data = raw(port, "GET", "/", key=None, cookie=f"{name}={KEY}")
    assert status == 200 and "System One Studio" in data.decode()
    status, _, data = raw(port, "GET", "/api/state", key=None, cookie=f"{name}={KEY}")
    assert status == 200 and "datasets" in json.loads(data)


def test_the_start_link_keeps_other_parameters(studio):  # noqa: F811
    status, headers, _ = raw(port_of(studio), "GET", f"/?token={KEY}&static=1", key=None)
    assert status == 303 and headers["Location"] == "/?static=1"


def test_a_start_link_with_the_wrong_key_sets_nothing(studio):  # noqa: F811
    status, headers, data = raw(port_of(studio), "GET", "/?token=not-the-key", key=None)
    assert status == 401
    assert headers["Set-Cookie"] is None
    assert "start link" in data.decode()


def test_cookies_are_per_port(studio):  # noqa: F811
    port = port_of(studio)
    other = f"studio-key-{port + 1}={KEY}"  # a second studio's cookie, on the same host
    for cookie in (other, f"studio-key-{port}=wrong", "garbage;;=;"):
        status, _, _ = raw(port, "GET", "/api/state", key=None, cookie=cookie)
        assert status == 401, cookie


def test_without_a_key_set_the_studio_refuses_everything(studio, monkeypatch):  # noqa: F811
    port = port_of(studio)
    monkeypatch.setattr(server.Handler, "token", None)
    for presented in (None, "", KEY):
        status, _, _ = raw(port, "GET", "/api/state", key=presented)
        assert status == 401
    status, headers, _ = raw(port, "GET", "/?token=", key=None)
    assert status == 401 and headers["Set-Cookie"] is None


def test_the_page_returns_to_the_locked_page_when_the_key_changes():
    # The studio restarted: the tab's cookie is stale, so every API call answers 401.
    script = server.APP_JS.decode()
    assert "r.status === 401" in script and "location.reload()" in script


# ----------------------------------------------------------------------------- the key itself


@pytest.fixture
def no_token(monkeypatch):
    for name in environment.names("TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_each_start_gets_a_new_random_key(no_token):
    keys = {server.studio_token() for _ in range(5)}
    assert len(keys) == 5
    assert all(server.TOKEN_PATTERN.fullmatch(k) and len(k) >= 40 for k in keys)


@pytest.mark.parametrize("name", ["SYSTEMONE_STUDIO_TOKEN", "LAYASTUDIO_TOKEN"])
def test_a_chosen_key_is_used_and_checked_under_either_name(no_token, name):
    no_token.setenv(name, "a-key-chosen-for-scripts")
    assert server.studio_token() == "a-key-chosen-for-scripts"
    for bad in ("short", "has space in it here", "semi;colon-breaks-cookies", "x" * 129):
        no_token.setenv(name, bad)
        with pytest.raises(SystemExit, match=name):
            server.studio_token()


def test_the_new_name_wins_over_the_old_one(no_token):
    no_token.setenv("LAYASTUDIO_TOKEN", "the-old-name-key-123")
    no_token.setenv("SYSTEMONE_STUDIO_TOKEN", "the-new-name-key-456")
    assert server.studio_token() == "the-new-name-key-456"


def test_a_job_never_inherits_the_key(no_token, tmp_path):
    # main() reads the key, then removes it, before any job can start.
    no_token.setenv("SYSTEMONE_STUDIO_TOKEN", "a-key-chosen-for-scripts")
    no_token.setenv("LAYASTUDIO_TOKEN", "a-key-chosen-for-scripts")
    seen = {}

    class Stop(Exception):
        pass

    def stop_before_serving(*args, **kwargs):
        seen.update({name: os.environ.get(name) for name in environment.names("TOKEN")})
        raise Stop

    # main() sets process-wide state: give it a copy of the environment, and put back the
    # workspace and the handler's settings afterwards.
    no_token.setattr(os, "environ", dict(os.environ))
    no_token.setattr(engine, "WORKSPACE", engine.WORKSPACE)
    for name in ("studio", "port", "token"):
        no_token.setattr(server.Handler, name, getattr(server.Handler, name))
    no_token.setattr(server, "ThreadingHTTPServer", stop_before_serving)
    no_token.setattr(server, "find_port", lambda port: port)
    with pytest.raises(Stop):
        server.main(["--workspace", str(tmp_path / "ws"), "--no-browser", "--no-download"])
    assert seen == dict.fromkeys(environment.names("TOKEN"))
    assert server.Handler.token == "a-key-chosen-for-scripts"


def test_the_train_command_never_reads_the_key(no_token, monkeypatch):
    # The pods' entry point is untouched: a key that would be refused does not matter there.
    no_token.setenv("SYSTEMONE_STUDIO_TOKEN", "bad key")
    called = []
    monkeypatch.setattr(server, "studio_token", lambda *a: called.append(a))
    with pytest.raises(SystemExit) as stopped:
        server.main(["train", "--help"])
    assert stopped.value.code == 0 and called == []


# ----------------------------------------------------------------------------- where it comes from


def test_a_foreign_host_is_refused_even_with_the_key(studio):  # noqa: F811
    port = port_of(studio)
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1.evil.example", "0.0.0.0"):
        status, _, _ = raw(port, "GET", "/api/state", headers={"Host": host})
        assert status == 403, host
    status, _, _ = raw(port, "GET", "/api/state", headers={"Host": f"localhost:{port}"})
    assert status == 200


def test_a_cross_site_origin_is_refused_even_with_the_key(studio):  # noqa: F811
    port = port_of(studio)
    for origin in ("https://evil.example", "http://127.0.0.1.evil.example", "null"):
        status, _, _ = raw(
            port,
            "POST",
            "/api/jobs",
            body={"kind": "example", "name": "x"},
            headers={"Origin": origin},
        )
        assert status == 403, origin
    status, _, _ = raw(port, "GET", "/api/state", headers={"Origin": f"http://127.0.0.1:{port}"})
    assert status == 200


# ----------------------------------------------------------------------------- request bodies


def send_raw(port, head, body=b"", *, finish=True, wait=15):
    """Send hand-written bytes (http.client refuses to send malformed lengths); return
    (status, error message). finish=False keeps the connection open after the body, like a
    stalled client; the server closes it once it has answered (it speaks HTTP/1.0)."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=wait)
    try:
        lines = [
            head.rstrip("\r\n"),
            f"Host: 127.0.0.1:{port}",
            *auth_lines(),
            "Content-Type: application/json",
        ]
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        sock.sendall(body)
        if finish:
            sock.shutdown(socket.SHUT_WR)
        reply = b""
        while chunk := sock.recv(65536):
            reply += chunk
        head, _, payload = reply.partition(b"\r\n\r\n")
        return int(head.split(b" ", 2)[1]), json.loads(payload or b"{}").get("error", "")
    finally:
        sock.close()


@pytest.mark.parametrize("length", ["-1", "abc", "+2", "2.0", " 0x10", "1" * 13])
def test_a_malformed_content_length_is_refused_at_once(studio, length):  # noqa: F811
    # A negative length used to read until the client hung up, holding a thread. No body is
    # sent: one the server refuses unread can turn its answer into a connection reset.
    status, error = send_raw(
        port_of(studio), f"POST /api/jobs HTTP/1.1\r\nContent-Length: {length}\r\n", finish=False
    )
    assert (status, error) == (400, "Invalid Content-Length")


def test_a_body_over_the_limit_is_refused_before_it_is_read(studio):  # noqa: F811
    status, error = send_raw(
        port_of(studio),
        f"POST /api/datasets HTTP/1.1\r\nContent-Length: {server.MAX_BODY + 1}\r\n",
        finish=False,
    )
    assert status == 413 and "512 MB" in error


def test_a_chunked_body_is_refused_rather_than_read_as_empty(studio):  # noqa: F811
    # Headers only: the old code read no body and ran the request with {} instead.
    status, error = send_raw(
        port_of(studio), "POST /api/jobs HTTP/1.1\r\nTransfer-Encoding: chunked\r\n", finish=False
    )
    assert status == 411 and "Content-Length" in error


def test_a_body_shorter_than_declared_is_refused(studio):  # noqa: F811
    status, error = send_raw(
        port_of(studio), "POST /api/jobs HTTP/1.1\r\nContent-Length: 100\r\n", b'{"kind":'
    )
    assert (status, error) == (400, "The body is shorter than its Content-Length")


def test_a_stalled_body_times_out_instead_of_holding_a_thread(studio, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server.Handler, "timeout", 1)
    status, error = send_raw(
        port_of(studio),
        "POST /api/jobs HTTP/1.1\r\nContent-Length: 100\r\n",
        b'{"kind":',
        finish=False,
    )
    assert status == 408 and "stopped arriving" in error


def test_a_well_formed_body_still_works(studio):  # noqa: F811
    body = b'{"kind": "nonsense"}'
    status, error = send_raw(
        port_of(studio), f"POST /api/jobs HTTP/1.1\r\nContent-Length: {len(body)}\r\n", body
    )
    # Read in full and parsed: the refusal is about the job kind, not about the body.
    assert status == 400 and "nonsense" in error and "Content-Length" not in error


# ----------------------------------------------------------------------------- query numbers


@pytest.mark.parametrize("value", ["-1", "-3", "abc", "1.5", "1" * 10])
def test_a_job_cursor_that_is_not_a_count_is_refused(studio, value):  # noqa: F811
    # A negative cursor sliced from the end and sent the job's last events again.
    status, body = call(studio[0], f"/api/jobs/some-job?since={value}")
    assert status == 400 and "since" in body["error"]


def test_an_errors_limit_that_is_not_a_count_is_refused(studio):  # noqa: F811
    status, body = call(studio[0], "/api/runs/some-run/errors?limit=-5")
    assert status == 400 and "limit" in body["error"]


def test_a_job_cursor_that_is_a_count_still_works(studio):  # noqa: F811
    status, body = call(studio[0], "/api/jobs/some-job?since=0")
    assert status != 400, body


# ----------------------------------------------------------------------------- the page's script


def test_the_page_runs_no_inline_script_and_the_policy_forbids_it(studio):  # noqa: F811
    status, headers, data = raw(port_of(studio), "GET", "/")
    page = data.decode()
    assert status == 200
    assert re.findall(r"<script[^>]*>", page) == ['<script src="/app.js">']
    assert not re.search(r"\son[a-z]+\s*=", page)  # no onclick= and the like
    policy = dict(
        part.strip().split(" ", 1) for part in headers["Content-Security-Policy"].split(";")
    )
    assert policy["script-src"] == "'self'"  # an injected <script> or onclick= does not run


def test_the_script_is_served_with_its_type_behind_the_key(studio):  # noqa: F811
    port = port_of(studio)
    status, headers, data = raw(port, "GET", "/app.js")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert data == server.APP_JS and b"async function api(" in data
    status, _, data = raw(port, "GET", "/app.js", key=None)
    assert status == 401 and data != server.APP_JS


def test_the_script_is_the_whole_of_what_was_inline():
    # Nothing lost in the split: the script still reaches the end of the page's logic.
    assert server.APP_JS.count(b"<script") == 0 and server.APP_JS.count(b"</script") == 0
    assert "</html>" in server.PAGE and "__REPOSITORY__" not in server.PAGE
