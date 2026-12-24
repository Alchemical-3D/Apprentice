"""Pure-stdlib cooperative + socket-abortable request cancellation for Apprentice MCP."""
from __future__ import annotations

import contextlib
import contextvars
import http.client
import socket
import threading
import urllib.request
from typing import Any, Callable


class RequestCancelledError(RuntimeError):
    """Raised when an in-flight MCP request is cancelled by the client."""


class CancelToken:
    """Thread-safe cooperative + socket-abortable cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._closers: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            closers = list(self._closers)
            self._closers.clear()
        for fn in closers:
            with contextlib.suppress(Exception):
                fn()

    def register_closer(self, fn: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            already = self._event.is_set()
            if not already:
                self._closers.append(fn)
        if already:
            with contextlib.suppress(Exception):
                fn()

        def _unregister() -> None:
            with self._lock:
                with contextlib.suppress(ValueError):
                    self._closers.remove(fn)

        return _unregister

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise RequestCancelledError("Request cancelled by client.")


_CURRENT_CANCEL_TOKEN: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar(
    "apprentice_cancel_token", default=None,
)


def get_cancel_token() -> CancelToken | None:
    return _CURRENT_CANCEL_TOKEN.get()


def set_cancel_token(token: CancelToken | None) -> contextvars.Token[CancelToken | None]:
    return _CURRENT_CANCEL_TOKEN.set(token)


def reset_cancel_token(ctx_token: contextvars.Token[CancelToken | None]) -> None:
    _CURRENT_CANCEL_TOKEN.reset(ctx_token)


def is_request_cancelled() -> bool:
    tok = _CURRENT_CANCEL_TOKEN.get()
    return bool(tok is not None and tok.is_cancelled)


def _abort_http_conn(conn: http.client.HTTPConnection) -> None:
    sock = getattr(conn, "sock", None)
    if sock is not None:
        with contextlib.suppress(Exception):
            sock.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(Exception):
        conn.close()


class AbortableHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        tok = get_cancel_token()
        self._unreg_cancel: Callable[[], None] | None = (
            tok.register_closer(lambda: _abort_http_conn(self)) if tok is not None else None
        )

    def close(self) -> None:
        unreg = getattr(self, "_unreg_cancel", None)
        if unreg is not None:
            self._unreg_cancel = None
            unreg()
        super().close()


class AbortableHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        tok = get_cancel_token()
        self._unreg_cancel: Callable[[], None] | None = (
            tok.register_closer(lambda: _abort_http_conn(self)) if tok is not None else None
        )

    def close(self) -> None:
        unreg = getattr(self, "_unreg_cancel", None)
        if unreg is not None:
            self._unreg_cancel = None
            unreg()
        super().close()


class AbortableHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(AbortableHTTPConnection, req)


class AbortableHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(AbortableHTTPSConnection, req, context=self._context)
