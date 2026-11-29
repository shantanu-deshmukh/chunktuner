"""SSRF-guarded HTTP(S) fetcher used by ``URLIngestor``.

Every hop is checked: the host is resolved with ``getaddrinfo`` (IPv4 and IPv6), every address
must be public, and the connection is pinned to the checked address (IP literal in the URL,
original ``Host`` header, ``sni_hostname`` for TLS) so a second DNS answer cannot be used.
Redirects are followed manually with a hop limit, the body is capped in bytes and time, and
only text, markdown, HTML and PDF content types are accepted.
"""

import ipaddress
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import urljoin, urlsplit

import httpx

DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_REDIRECTS = 5

TEXT_CONTENT_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "text/plain", "text/markdown", "text/x-markdown"}
)
PDF_CONTENT_TYPE = "application/pdf"

_EXTRA_BLOCKED = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
)
_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))

Resolver = Callable[..., list]


class URLGuardError(ValueError):
    """Raised when a URL is refused by the SSRF guard or the fetch limits."""


@dataclass(frozen=True)
class FetchResult:
    url: str
    final_url: str
    content_type: str
    charset: str | None
    body: bytes


def _user_agent() -> str:
    try:
        return f"chunktuner/{version('chunktuner')}"
    except PackageNotFoundError:  # pragma: no cover
        return "chunktuner"


def _embedded_ipv4(addr: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    if addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    if addr.sixtofour is not None:
        return addr.sixtofour
    if addr.teredo is not None:
        return addr.teredo[1]
    if any(addr in net for net in _NAT64):
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return None


def is_blocked_address(ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True unless ``ip`` is public unicast; embedded IPv4 (mapped/6to4/NAT64) is re-checked."""
    addr = ipaddress.ip_address(ip) if isinstance(ip, str) else ip
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.scope_id:
            return True
        inner = _embedded_ipv4(ipaddress.IPv6Address(int(addr)))
        if inner is not None and is_blocked_address(inner):
            return True
    if (
        not addr.is_global
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_private
    ):
        return True
    return any(addr.version == net.version and addr in net for net in _EXTRA_BLOCKED)


def resolve_public(host: str, port: int, resolver: Resolver = socket.getaddrinfo) -> str:
    """Resolve ``host`` (v4 and v6) and return one checked address; reject if any is blocked."""
    try:
        literal = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        literal = None
    if literal is not None:
        if is_blocked_address(literal):
            raise URLGuardError(
                f"SSRF guard: {host!r} is a private, loopback, link-local or reserved address. "
                "Only public URLs are permitted."
            )
        return str(literal)
    try:
        infos = resolver(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise URLGuardError(f"Could not resolve host {host!r}: {e}") from e
    addrs: list[str] = []
    for info in infos:
        raw = str(info[4][0]).split("%", 1)[0]
        if raw not in addrs:
            addrs.append(raw)
    if not addrs:
        raise URLGuardError(f"Could not resolve host {host!r}")
    for raw in addrs:
        try:
            blocked = is_blocked_address(raw)
        except ValueError:
            blocked = True
        if blocked:
            raise URLGuardError(
                f"SSRF guard: {host!r} resolves to a private, loopback, link-local or reserved "
                f"address ({raw}). Only public URLs are permitted."
            )
    return addrs[0]


def _check_url(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise URLGuardError(f"Unsupported URL scheme: {parts.scheme!r} (only http and https)")
    if parts.username is not None or parts.password is not None:
        raise URLGuardError("URLs with embedded credentials are not allowed")
    host = parts.hostname
    if not host:
        raise URLGuardError(f"URL has no host: {url!r}")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as e:
        raise URLGuardError(f"Invalid port in URL: {url!r}") from e
    return scheme, host, port


def is_allowed_content_type(content_type: str, url: str) -> bool:
    if content_type in TEXT_CONTENT_TYPES or content_type == PDF_CONTENT_TYPE:
        return True
    return content_type in ("application/octet-stream", "") and urlsplit(url).path.lower().endswith(
        ".pdf"
    )


def fetch(
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout: float = DEFAULT_TIMEOUT,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    resolver: Resolver | None = None,
    transport: httpx.BaseTransport | None = None,
) -> FetchResult:
    """GET ``url`` through the SSRF guard; raise ``URLGuardError`` on any refusal or limit."""
    resolve = resolver or socket.getaddrinfo
    deadline = time.monotonic() + timeout
    current = url
    headers = {
        "User-Agent": _user_agent(),
        "Accept": "text/html, text/markdown, text/plain, application/pdf;q=0.9, */*;q=0.1",
    }
    with httpx.Client(
        follow_redirects=False,
        trust_env=False,
        timeout=httpx.Timeout(timeout),
        transport=transport,
    ) as client:
        for _hop in range(max_redirects + 1):
            if time.monotonic() > deadline:
                raise URLGuardError(f"Fetching {url!r} exceeded {timeout:g}s")
            scheme, host, port = _check_url(current)
            ip = resolve_public(host, port, resolve)
            pinned = httpx.URL(current).copy_with(host=ip)
            default_port = 443 if scheme == "https" else 80
            host_header = host if port == default_port else f"{host}:{port}"
            extensions = {"sni_hostname": host} if scheme == "https" else {}
            request = client.build_request(
                "GET",
                pinned,
                headers={**headers, "Host": host_header},
                extensions=extensions,
            )
            try:
                resp = client.send(request, stream=True)
            except httpx.HTTPError as e:
                raise URLGuardError(f"Fetching {current!r} failed: {e}") from e
            try:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise URLGuardError(f"Redirect from {current!r} has no Location header")
                    current = urljoin(current, location)
                    continue
                if resp.status_code >= 400:
                    raise URLGuardError(f"Fetching {current!r} returned HTTP {resp.status_code}")
                ctype_header = resp.headers.get("content-type") or ""
                ctype = ctype_header.split(";")[0].strip().lower()
                if not is_allowed_content_type(ctype, current):
                    raise URLGuardError(
                        f"Unsupported content type {ctype or '(none)'!r} from {current!r}; "
                        "allowed: HTML, plain text, markdown, PDF"
                    )
                length = resp.headers.get("content-length")
                if length is not None and length.isdigit() and int(length) > max_bytes:
                    raise URLGuardError(
                        f"Response from {current!r} is {int(length)} bytes; limit is {max_bytes}"
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise URLGuardError(
                            f"Response from {current!r} exceeds the {max_bytes}-byte limit"
                        )
                    if time.monotonic() > deadline:
                        raise URLGuardError(f"Fetching {current!r} exceeded {timeout:g}s")
                    chunks.append(chunk)
                if ctype == "" or ctype == "application/octet-stream":
                    ctype = PDF_CONTENT_TYPE
                return FetchResult(
                    url=url,
                    final_url=current,
                    content_type=ctype,
                    charset=resp.charset_encoding,
                    body=b"".join(chunks),
                )
            except httpx.HTTPError as e:
                raise URLGuardError(f"Fetching {current!r} failed: {e}") from e
            finally:
                resp.close()
        raise URLGuardError(f"Too many redirects (limit {max_redirects}) starting at {url!r}")
