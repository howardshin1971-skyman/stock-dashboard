"""공통 유틸: HTTP 세션, 숫자 파싱, 로그."""
from __future__ import annotations

import re
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

KST = timezone(timedelta(hours=9))

_session = None


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        s.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            ),
            "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8",
        })
        _session = s
    return _session


def get(url: str, retries: int = 3, sleep: float = 0.15, **kw) -> requests.Response | None:
    for i in range(retries):
        try:
            r = session().get(url, timeout=15, **kw)
            time.sleep(sleep)  # 서버 부담 줄이기
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    return None


def num(text) -> float | None:
    """'1,234', '+5.3%', '-', 'N/A' 등을 float 로."""
    if text is None:
        return None
    t = re.sub(r"[^\d.\-+]", "", str(text).strip())
    if t in ("", "-", "+", ".", "-."):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def now_kst() -> datetime:
    return datetime.now(KST)


def log(*a):
    print(f"[{now_kst():%H:%M:%S}]", *a, file=sys.stderr, flush=True)
