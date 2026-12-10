"""The studio's local API under hostile or broken clients: request bodies read exactly as
declared. Nothing here needs MLX, PyTorch or a model."""

import json
import socket
from urllib.parse import urlparse

import pytest
from test_server import studio  # noqa: F401 - pytest fixture

from systemone_studio import server


def port_of(studio):  # noqa: F811
    return urlparse(studio[0]).port


def auth_lines():
    """The headers every request carries besides Host (the key, once the studio has one)."""
    return []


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
