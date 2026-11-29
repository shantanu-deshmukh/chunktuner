"""SSRF guard and fetch limits (no real network: injected resolver + httpx.MockTransport)."""

import socket

import httpx
import pytest

from chunktuner.ingestion.url_guard import (
    URLGuardError,
    fetch,
    is_blocked_address,
    resolve_public,
)

PUBLIC_V4 = "93.184.216.34"
PUBLIC_V6 = "2606:2800:220:1::1"


def _info(ip: str) -> tuple:
    fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sa = (ip, 0, 0, 0) if fam == socket.AF_INET6 else (ip, 0)
    return (fam, socket.SOCK_STREAM, 6, "", sa)


def _resolver(table: dict[str, list[str]]):
    calls: list[str] = []

    def resolve(host, port, family=0, type=0, *a):  # noqa: A002
        calls.append(host)
        if host not in table:
            raise socket.gaierror(socket.EAI_NONAME, "not found")
        return [_info(ip) for ip in table[host]]

    resolve.calls = calls  # type: ignore[attr-defined]
    return resolve


def _transport(handler):
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    t = httpx.MockTransport(wrapped)
    t.seen = seen  # type: ignore[attr-defined]
    return t


def _html(_req: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/html; charset=utf-8"}, content=b"<p>hi</p>"
    )


@pytest.mark.parametrize(
    "ip",
    [
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.1",
        "127.0.0.1",
        "127.8.8.8",
        "169.254.169.254",
        "0.0.0.0",
        "0.1.2.3",
        "100.64.0.1",
        "100.127.255.254",
        "224.0.0.1",
        "239.255.255.250",
        "240.0.0.1",
        "255.255.255.255",
        "192.0.2.1",
        "198.18.0.1",
        "::",
        "::1",
        "fe80::1",
        "fc00::1",
        "fd12:3456::1",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "64:ff9b::7f00:1",
        "64:ff9b::a9fe:a9fe",
        "2002:7f00:1::",
        "2002:a00:1::",
        "2001:db8::1",
    ],
)
def test_blocked_addresses(ip: str) -> None:
    assert is_blocked_address(ip)


@pytest.mark.parametrize("ip", [PUBLIC_V4, "8.8.8.8", "1.1.1.1", PUBLIC_V6, "2606:4700::1111"])
def test_public_addresses_allowed(ip: str) -> None:
    assert not is_blocked_address(ip)


def test_resolve_rejects_if_any_address_private() -> None:
    res = _resolver({"mixed.example": [PUBLIC_V4, "10.0.0.5"]})
    with pytest.raises(URLGuardError, match="SSRF guard"):
        resolve_public("mixed.example", 80, res)


def test_resolve_rejects_private_ipv6_answer() -> None:
    res = _resolver({"v6.example": [PUBLIC_V4, "::ffff:127.0.0.1"]})
    with pytest.raises(URLGuardError, match="SSRF guard"):
        resolve_public("v6.example", 80, res)


def test_resolve_ip_literals() -> None:
    with pytest.raises(URLGuardError, match="SSRF guard"):
        resolve_public("[::1]", 80)
    assert resolve_public(PUBLIC_V4, 80) == PUBLIC_V4


def test_resolve_failure_is_guard_error() -> None:
    with pytest.raises(URLGuardError, match="Could not resolve"):
        resolve_public("nope.example", 80, _resolver({}))


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "gopher://example.com/",
        "http://user:pw@example.com/",
        "http:///nohost",
    ],
)
def test_rejected_urls(url: str) -> None:
    with pytest.raises(URLGuardError):
        fetch(url, resolver=_resolver({"example.com": [PUBLIC_V4]}), transport=_transport(_html))


def test_connection_pinned_to_checked_ip_with_host_and_sni() -> None:
    t = _transport(_html)
    res = fetch(
        "https://docs.example/page?q=1",
        resolver=_resolver({"docs.example": [PUBLIC_V4]}),
        transport=t,
    )
    req = t.seen[0]
    assert req.url.host == PUBLIC_V4
    assert req.url.path == "/page" and req.url.query == b"q=1"
    assert req.headers["host"] == "docs.example"
    assert req.extensions["sni_hostname"] == "docs.example"
    assert req.headers["user-agent"].startswith("chunktuner")
    assert "@" not in req.headers["user-agent"]
    assert res.final_url == "https://docs.example/page?q=1"
    assert res.content_type == "text/html"
    assert res.body == b"<p>hi</p>"


def test_ipv6_pin_and_non_default_port() -> None:
    t = _transport(_html)
    fetch(
        "http://docs.example:8080/",
        resolver=_resolver({"docs.example": [PUBLIC_V6]}),
        transport=t,
    )
    req = t.seen[0]
    assert req.url.host == PUBLIC_V6 and req.url.port == 8080
    assert req.headers["host"] == "docs.example:8080"
    assert "sni_hostname" not in req.extensions


def test_redirect_to_private_host_rejected() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://internal.example/admin"})

    res = _resolver({"pub.example": [PUBLIC_V4], "internal.example": ["10.0.0.7"]})
    with pytest.raises(URLGuardError, match="SSRF guard"):
        fetch("http://pub.example/", resolver=res, transport=_transport(handler))


def test_redirect_to_ip_literal_metadata_rejected() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(301, headers={"location": "http://169.254.169.254/latest/"})

    with pytest.raises(URLGuardError, match="SSRF guard"):
        fetch(
            "http://pub.example/",
            resolver=_resolver({"pub.example": [PUBLIC_V4]}),
            transport=_transport(handler),
        )


def test_redirect_to_file_scheme_rejected() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "file:///etc/passwd"})

    with pytest.raises(URLGuardError, match="scheme"):
        fetch(
            "http://pub.example/",
            resolver=_resolver({"pub.example": [PUBLIC_V4]}),
            transport=_transport(handler),
        )


def test_public_redirect_followed_and_rechecked() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.headers["host"] == "a.example":
            return httpx.Response(302, headers={"location": "https://b.example/final"})
        return _html(req)

    res = _resolver({"a.example": [PUBLIC_V4], "b.example": ["1.1.1.1"]})
    t = _transport(handler)
    out = fetch("http://a.example/start", resolver=res, transport=t)
    assert out.final_url == "https://b.example/final"
    assert [r.url.host for r in t.seen] == [PUBLIC_V4, "1.1.1.1"]
    assert res.calls == ["a.example", "b.example"]


def test_dns_rebinding_second_answer_rejected() -> None:
    """A host that answers public first and private on the next lookup is refused on that hop."""
    answers = iter([[PUBLIC_V4], ["127.0.0.1"]])

    def rebinding(host, port, *a):
        return [_info(ip) for ip in next(answers)]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://rebind.example/again"})

    t = _transport(handler)
    with pytest.raises(URLGuardError, match="SSRF guard"):
        fetch("http://rebind.example/", resolver=rebinding, transport=t)
    assert [r.url.host for r in t.seen] == [PUBLIC_V4]


def test_redirect_limit() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "/loop"})

    with pytest.raises(URLGuardError, match="Too many redirects"):
        fetch(
            "http://pub.example/",
            max_redirects=3,
            resolver=_resolver({"pub.example": [PUBLIC_V4]}),
            transport=_transport(handler),
        )


def test_oversize_by_content_length() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/plain", "content-length": "999999"}, content=b"x"
        )

    with pytest.raises(URLGuardError, match="limit"):
        fetch(
            "http://pub.example/",
            max_bytes=1000,
            resolver=_resolver({"pub.example": [PUBLIC_V4]}),
            transport=_transport(handler),
        )


def test_oversize_by_stream() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        def body():
            for _ in range(10):
                yield b"x" * 500

        return httpx.Response(200, headers={"content-type": "text/plain"}, content=body())

    with pytest.raises(URLGuardError, match="limit"):
        fetch(
            "http://pub.example/",
            max_bytes=1000,
            resolver=_resolver({"pub.example": [PUBLIC_V4]}),
            transport=_transport(handler),
        )


@pytest.mark.parametrize("ctype", ["application/json", "image/png", "application/zip", ""])
def test_wrong_content_type_rejected(ctype: str) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": ctype}, content=b"{}")

    with pytest.raises(URLGuardError, match="content type"):
        fetch(
            "http://pub.example/data",
            resolver=_resolver({"pub.example": [PUBLIC_V4]}),
            transport=_transport(handler),
        )


def test_pdf_octet_stream_by_extension() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "application/octet-stream"}, content=b"%PDF-1.7"
        )

    out = fetch(
        "http://pub.example/paper.pdf",
        resolver=_resolver({"pub.example": [PUBLIC_V4]}),
        transport=_transport(handler),
    )
    assert out.content_type == "application/pdf"


def test_http_error_status() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(404, headers={"content-type": "text/html"}, content=b"no")

    with pytest.raises(URLGuardError, match="HTTP 404"):
        fetch(
            "http://pub.example/",
            resolver=_resolver({"pub.example": [PUBLIC_V4]}),
            transport=_transport(handler),
        )


def test_real_loopback_server_blocked_before_connect() -> None:
    """Default resolver + default transport: a 127.0.0.1 URL never reaches the socket layer."""
    with pytest.raises(URLGuardError, match="SSRF guard"):
        fetch("http://127.0.0.1:9/", timeout=2)
    with pytest.raises(URLGuardError, match="SSRF guard"):
        fetch("http://localhost:9/", timeout=2)
