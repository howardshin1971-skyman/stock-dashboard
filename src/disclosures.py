"""DART 공시 위험 필터.

후보 종목의 최근 N일 공시 제목을 분류해
  - 심각(severe)  : 횡령·배임, 관리종목, 상장적격성, 감사의견 등 → 추천에서 제외
  - 주의(caution) : 유상증자, CB/BW/EB 발행, 감자, 최대주주 변경, 투자경고 등 → 감점
  - 호재(positive): 공급계약(수주), 자사주 취득·소각, 무상증자 → 소폭 가점
DART_API_KEY 가 없으면 아무것도 하지 않는다.
"""
from __future__ import annotations

import os
from datetime import timedelta

from common import get, log, now_kst

DART = "https://opendart.fss.or.kr/api"
VIEW = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo="

# (키워드, 분류, 짧은 설명). 제목의 공백은 제거한 뒤 비교한다. 위에서부터 먼저 걸리는 규칙 적용.
RULES = [
    ("횡령", "severe", "횡령"), ("배임", "severe", "배임"),
    ("관리종목", "severe", "관리종목"), ("상장적격성", "severe", "상장적격성 심사"),
    ("상장폐지", "severe", "상장폐지 관련"), ("감사의견", "severe", "감사의견 관련"),
    ("회생절차", "severe", "회생절차"), ("부도", "severe", "부도"),
    ("영업정지", "severe", "영업정지"), ("불성실공시법인", "severe", "불성실공시"),
    ("유상증자", "caution", "유상증자"), ("전환사채", "caution", "전환사채(CB) 발행"),
    ("신주인수권부사채", "caution", "신주인수권부사채(BW) 발행"),
    ("교환사채", "caution", "교환사채(EB) 발행"), ("감자결정", "caution", "감자"),
    ("최대주주변경", "caution", "최대주주 변경"), ("자기주식처분", "caution", "자사주 처분"),
    ("투자위험", "caution", "투자위험 지정"), ("투자경고", "caution", "투자경고 지정"),
    ("투자주의", "caution", "투자주의 지정"), ("단기과열", "caution", "단기과열 지정"),
    ("소송등의제기", "caution", "소송 제기"),
    ("단일판매ㆍ공급계약", "positive", "공급계약(수주)"), ("단일판매·공급계약", "positive", "공급계약(수주)"),
    ("단일판매공급계약", "positive", "공급계약(수주)"),
    ("자기주식취득결정", "positive", "자사주 취득"), ("자기주식소각", "positive", "자사주 소각"),
    ("주식소각결정", "positive", "주식 소각"), ("무상증자결정", "positive", "무상증자"),
]
LABEL = {"severe": "⛔", "caution": "⚠", "positive": "📢"}


def classify(title: str) -> tuple[str, str] | None:
    t = (title or "").replace(" ", "")
    for kw, kind, desc in RULES:
        if kw in t:
            return kind, desc
    return None


def _list(key: str, corp: str, days: int) -> list[dict]:
    end = now_kst()
    start = end - timedelta(days=days)
    r = get(f"{DART}/list.json?crtfc_key={key}&corp_code={corp}"
            f"&bgn_de={start:%Y%m%d}&end_de={end:%Y%m%d}&page_count=100", retries=2, sleep=0.1)
    if r is None:
        return []
    try:
        js = r.json()
    except ValueError:
        return []
    st = js.get("status")
    if st in ("010", "011", "012", "020"):
        raise RuntimeError(f"DART 오류 {st}: {js.get('message')}")
    if st != "000":
        return []
    return js.get("list") or []


def evaluate(items: list[dict], cfg: dict) -> dict:
    """공시 목록 → 점수 조정·제외 여부·신호."""
    out, adj, exclude, sig = [], 0.0, False, []
    seen = set()
    for it in items:
        c = classify(it.get("report_nm", ""))
        if not c:
            continue
        kind, desc = c
        sub = "종속회사" in (it.get("report_nm") or "")
        out.append({"date": it.get("rcept_dt"), "title": (it.get("report_nm") or "").strip(),
                    "kind": kind, "desc": desc + (" (종속회사)" if sub else ""),
                    "url": VIEW + str(it.get("rcept_no", ""))})
        if desc in seen:  # 같은 종류는 한 번만 반영
            continue
        seen.add(desc)
        if kind == "severe" and not sub:
            exclude = True
            sig.append(f"⛔ 추천 제외: {desc} 공시")
        elif kind == "severe" or kind == "caution":
            adj -= cfg.get("caution_penalty", 10) * (0.5 if sub else 1)
            sig.append(f"⚠ 공시: {desc}{' (종속회사)' if sub else ''}")
        elif kind == "positive":
            adj += cfg.get("positive_bonus", 3) * (0.5 if sub else 1)
            sig.append(f"📢 공시: {desc}")
    floor = -2 * cfg.get("caution_penalty", 10)  # 감점 하한
    return {"items": out[:8], "adj": max(adj, floor), "exclude": exclude, "signals": sig}


def scan(codes: list[str], cfg: dict) -> dict[str, dict]:
    key = os.environ.get("DART_API_KEY")
    if not key:
        log("DART_API_KEY 없음 → 공시 필터 생략")
        return {}
    import earnings
    cmap = earnings._corp_codes(key)
    out = {}
    for code in codes:
        corp = cmap.get(code)
        if not corp:
            continue
        try:
            items = _list(key, corp, cfg.get("lookback_days", 30))
        except RuntimeError as e:
            log(f"{e} → 공시 조회 중단")
            break
        res = evaluate(items, cfg)
        if res["items"]:
            out[code] = res
    n_ex = sum(1 for v in out.values() if v["exclude"])
    log(f"공시 점검: {len(codes)}개 중 {len(out)}개 해당 (제외 {n_ex}개)")
    return out
