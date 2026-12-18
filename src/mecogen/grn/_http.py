"""Small HTTP helper for the public biology web services (standard library only).

Retries 429/5xx with exponential backoff and spaces requests per host so the services' rate limits
are respected (NCBI E-utilities: 3 requests/s, 10/s with an API key in NCBI_API_KEY).
"""
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "mecogen-grn (python urllib)"
_MIN_INTERVAL = {"eutils.ncbi.nlm.nih.gov": 0.34, "string-db.org": 1.0}
_last = {}
_lock = threading.Lock()


def _wait(host):
    interval = _MIN_INTERVAL.get(host, 0.1)
    if host == "eutils.ncbi.nlm.nih.gov" and os.environ.get("NCBI_API_KEY"):
        interval = 0.11
    with _lock:
        now = time.monotonic()
        delay = _last.get(host, 0.0) + interval - now
        if delay > 0:
            time.sleep(delay)
        _last[host] = time.monotonic()


def get(url, params=None, accept=None, timeout=60, retries=4):
    """GET `url` with query `params`; returns the body as text. Raises RuntimeError after `retries` failures."""
    if params:
        url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params, doseq=True)
    host = urllib.parse.urlparse(url).netloc
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    err = None
    for attempt in range(retries + 1):
        _wait(host)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            err = e
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {e.code} for {url}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            err = e
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"giving up on {url} after {retries + 1} attempts: {err}")


def get_json(url, params=None, timeout=60):
    return json.loads(get(url, params, accept="application/json", timeout=timeout))


def ncbi_params(params):
    """Add the E-utilities tool name (and the user's NCBI_API_KEY, if set) to `params`."""
    p = dict(params, tool="mecogen")
    if os.environ.get("NCBI_API_KEY"):
        p["api_key"] = os.environ["NCBI_API_KEY"]
    return p
