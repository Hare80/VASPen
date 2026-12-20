"""Bounded, read-only HTTPS access to the two Materials Project services."""

from __future__ import annotations

from threading import Event

from PySide6.QtCore import QEventLoop, QTimer, QUrl
from PySide6.QtNetwork import (
    QNetworkAccessManager, QNetworkProxyFactory, QNetworkProxyQuery,
    QNetworkReply, QNetworkRequest,
)

from vaspen import __version__
from vaspen.core.materials_project import (
    MAX_BYTES, MPError, SearchPage, decode_page, search_url, valid_key,
)


def _fetch(url: str, key: str, cancel: Event) -> bytes:
    """Run inside the worker's Qt event loop. System proxy and CA trust apply."""
    address = QUrl(url)
    host = "api.materialsproject.org" if key else "optimade.materialsproject.org"
    if (address.scheme() != "https" or address.host() != host or address.userInfo()
            or address.port(443) != 443):
        raise MPError("request")
    if cancel.is_set():
        raise MPError("cancel")
    net = QNetworkAccessManager()
    # Ask the OS for this URL's proxy, without changing global proxy settings.
    proxies = QNetworkProxyFactory.systemProxyForQuery(QNetworkProxyQuery(address))
    if proxies:
        net.setProxy(proxies[0])
    request = QNetworkRequest(address)
    request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.ManualRedirectPolicy)
    request.setAttribute(QNetworkRequest.CookieLoadControlAttribute, QNetworkRequest.Manual)
    request.setAttribute(QNetworkRequest.CookieSaveControlAttribute, QNetworkRequest.Manual)
    request.setAttribute(QNetworkRequest.AuthenticationReuseAttribute, QNetworkRequest.Manual)
    request.setRawHeader(b"Accept", b"application/json, application/vnd.api+json")
    request.setRawHeader(b"User-Agent", ("VASPen/" + __version__).encode("ascii"))
    if key:
        request.setRawHeader(b"X-API-KEY", key.encode("ascii"))
    request.setTransferTimeout(12000)
    loop = QEventLoop()
    reply = net.get(request)
    reply.setReadBufferSize(128 * 1024)
    chunks = bytearray()
    error = None

    def abort(code: str):
        nonlocal error
        error = code
        reply.abort()
        loop.quit()

    def collect():
        if not error:
            chunks.extend(bytes(reply.readAll()))
            if len(chunks) > MAX_BYTES:
                abort("size")

    limit = QTimer()
    limit.setSingleShot(True)
    limit.timeout.connect(lambda: abort("timeout"))
    stop = QTimer()
    stop.timeout.connect(lambda: abort("cancel") if cancel.is_set() else None)
    reply.readyRead.connect(collect)
    reply.finished.connect(loop.quit)
    limit.start(22000)
    stop.start(100)
    if not reply.isFinished():
        loop.exec()
    stop.stop()
    limit.stop()
    collect()
    if error:
        raise MPError(error)
    status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
    if status in (401, 403):
        raise MPError("auth" if key else "forbidden")
    if status == 429:
        raise MPError("limit")
    if status == 404:
        raise MPError("missing")
    if status in (400, 422):
        raise MPError("query")
    if status and status != 200:
        raise MPError("service")
    if reply.error() == QNetworkReply.SslHandshakeFailedError:
        raise MPError("tls")
    if reply.error() == QNetworkReply.TimeoutError:
        raise MPError("timeout")
    if reply.error() != QNetworkReply.NoError or status != 200:
        raise MPError("network")
    return bytes(chunks)


def search(text: str, offset: int, key: str, cancel: Event) -> SearchPage:
    """Make one user-requested search. Never switch providers silently."""
    if key and not valid_key(key):
        raise MPError("auth")
    url = search_url(text, offset, authenticated=bool(key))
    try:
        raw = _fetch(url, key, cancel)
    except MPError as exc:
        # One retry for dropped connections only. Never retry rejected
        # credentials, rate limits, malformed data or certificate errors.
        if exc.args != ("network",) or cancel.wait(0.35):
            raise
        raw = _fetch(url, key, cancel)
    if cancel.is_set():
        raise MPError("cancel")
    return decode_page(raw, text, offset, authenticated=bool(key))
