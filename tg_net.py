"""Network helpers for the Telegram bot.

Some Windows / ISP setups make python-telegram-bot's httpx client hang
(IPv6 first, filtered routes) while plain `requests` works. So we:
  1. force IPv4 + HTTP/1.1 on the httpx client, and
  2. offer a `requests`-based client as a fallback (picked automatically
     when a quick probe shows httpx can't reach Telegram).

TELEGRAM_HTTP = auto (default) | httpx | requests
"""

from __future__ import annotations

import asyncio
import os

import requests
from telegram.error import NetworkError, TimedOut
from telegram.request import BaseRequest, HTTPXRequest

DEFAULT_TIMEOUT = 40.0


class RequestsRequest(BaseRequest):
    """python-telegram-bot request backend that uses `requests`."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT, proxy: str | None = None):
        self._timeout = timeout
        self._proxy = proxy
        self._session: requests.Session | None = None

    @property
    def read_timeout(self) -> float | None:
        return self._timeout

    async def initialize(self) -> None:
        self._session = requests.Session()
        if self._proxy:
            self._session.proxies = {"http": self._proxy, "https": self._proxy}

    async def shutdown(self) -> None:
        if self._session:
            self._session.close()
            self._session = None

    async def do_request(self, url, method, request_data=None, read_timeout=BaseRequest.DEFAULT_NONE,
                         write_timeout=BaseRequest.DEFAULT_NONE, connect_timeout=BaseRequest.DEFAULT_NONE,
                         pool_timeout=BaseRequest.DEFAULT_NONE):
        if self._session is None:
            await self.initialize()
        read = self._timeout if not isinstance(read_timeout, (int, float)) else read_timeout
        connect = self._timeout if not isinstance(connect_timeout, (int, float)) else connect_timeout
        data = request_data.json_parameters if request_data else None
        files = request_data.multipart_data if request_data else None

        def _call():
            return self._session.request(
                method, url, data=data, files=files or None,
                headers={"User-Agent": self.USER_AGENT}, timeout=(connect, read),
            )

        try:
            res = await asyncio.to_thread(_call)
        except (requests.ConnectTimeout, requests.ReadTimeout) as err:
            raise TimedOut() from err
        except requests.RequestException as err:
            raise NetworkError(f"requests.{err.__class__.__name__}: {err}") from err
        return res.status_code, res.content


def _httpx_request(pool: int, timeout: float, proxy: str | None) -> HTTPXRequest:
    import httpx

    kwargs = {}
    if not proxy:  # a custom transport would bypass the proxy
        kwargs["transport"] = httpx.AsyncHTTPTransport(local_address="0.0.0.0", http2=False)
    return HTTPXRequest(
        connection_pool_size=pool,
        connect_timeout=timeout, read_timeout=timeout,
        write_timeout=timeout, pool_timeout=timeout,
        http_version="1.1", proxy=proxy, httpx_kwargs=kwargs,
    )


def httpx_reachable(proxy: str | None, base: str = "https://api.telegram.org") -> bool:
    """Quick sync probe: can httpx (IPv4, HTTP/1.1) reach Telegram within 12s?"""
    import httpx

    try:
        kwargs = {"proxy": proxy} if proxy else {"transport": httpx.HTTPTransport(local_address="0.0.0.0")}
        with httpx.Client(timeout=12, **kwargs) as client:
            client.get(base)  # any HTTP answer (even 404) means it's reachable
        return True
    except Exception:
        return False


def pick_mode(proxy: str | None, base: str = "https://api.telegram.org") -> str:
    mode = os.environ.get("TELEGRAM_HTTP", "auto").strip().lower()
    if mode in ("httpx", "requests"):
        return mode
    return "httpx" if httpx_reachable(proxy, base) else "requests"


def make_requests(mode: str, timeout: float, proxy: str | None):
    """Returns (request, get_updates_request)."""
    if mode == "requests":
        return RequestsRequest(timeout, proxy), RequestsRequest(timeout, proxy)
    return _httpx_request(16, timeout, proxy), _httpx_request(2, timeout, proxy)
