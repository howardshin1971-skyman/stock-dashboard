"""실적 성장(최근 분기 YoY) 수집.

CAN SLIM 의 C(최근 분기 이익 급증)에 해당하는 데이터.
1순위: OpenDART (금융감독원 전자공시, 무료 API 키 필요 → GitHub Secret DART_API_KEY)
2순위: yfinance (키 불필요, 국내 종목은 데이터가 빠지는 경우가 있음)

반환(종목코드별):
  revenue_growth / op_income_growth / net_income_growth : 전년 동기 대비 증가율(%)
  op_turnaround : 영업이익 적자→흑자 전환
  op_loss       : 최근 분기 영업적자
  earnings_period : 예) "2026 3Q"
  earnings_source : "DART" / "yfinance"
"""
from __future__ import annotations

import io
import os
import xml.etree.ElementTree as ET
import zipfile

from common import get, log, now_kst, num

DART = "https://opendart.fss.or.kr/api"
REPORTS = {"11013": "1Q", "11012": "2Q", "11014": "3Q", "11011": "연간"}
ACCOUNTS = {"매출액": "rev", "수익(매출액)": "rev", "영업수익": "rev",
            "영업이익": "op", "영업이익(손실)": "op",
            "당기순이익": "ni", "당기순이익(손실)": "ni"}


def _growth(cur, prev):
    if cur is None or prev is None or prev <= 0:
        return None
    return (cur / prev - 1) * 100


def _summarize(cur: dict, prev: dict, period: str, source: str) -> dict:
    op_c, op_p = cur.get("op"), prev.get("op")
    return {
        "revenue_growth": _growth(cur.get("rev"), prev.get("rev")),
        "op_income_growth": _growth(op_c, op_p),
        "net_income_growth": _growth(cur.get("ni"), prev.get("ni")),
        "op_turnaround": bool(op_c is not None and op_p is not None and op_p <= 0 < op_c),
        "op_loss": bool(op_c is not None and op_c < 0),
        "earnings_period": period,
        "earnings_source": source,
    }


# ───────────────────────── OpenDART ─────────────────────────
_corp_map: dict[str, str] | None = None


def _dart_key() -> str | None:
    return os.environ.get("DART_API_KEY") or None


def _corp_codes(key: str) -> dict[str, str]:
    """종목코드(6자리) → DART 고유번호(8자리)."""
    global _corp_map
    if _corp_map is not None:
        return _corp_map
    _corp_map = {}
    r = get(f"{DART}/corpCode.xml?crtfc_key={key}", retries=2)
    if r is None:
        log("DART 고유번호 목록 다운로드 실패")
        return _corp_map
    try:
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            root = ET.fromstring(z.read(z.namelist()[0]))
        for it in root.iter("list"):
            sc = (it.findtext("stock_code") or "").strip()
            if sc:
                _corp_map[sc] = it.findtext("corp_code").strip()
        log(f"DART 고유번호 {len(_corp_map)}개 로드")
    except Exception as e:
        log(f"DART 고유번호 파싱 실패: {e!r} (응답 앞부분: {r.content[:120]!r})")
    return _corp_map


def _report_candidates() -> list[tuple[int, str]]:
    """최근 보고서부터 시도할 (사업연도, 보고서코드) 순서."""
    y = now_kst().year
    return [(y, "11014"), (y, "11012"), (y, "11013"), (y - 1, "11011"), (y - 1, "11014")]


def _dart_one(key: str, corp: str) -> dict | None:
    for year, rc in _report_candidates():
        r = get(f"{DART}/fnlttSinglAcnt.json?crtfc_key={key}&corp_code={corp}"
                f"&bsns_year={year}&reprt_code={rc}", retries=2, sleep=0.1)
        if r is None:
            continue
        try:
            js = r.json()
        except ValueError:
            continue
        status = js.get("status")
        if status in ("010", "011", "012", "020"):  # 키 오류·IP 차단·한도 초과 → 더 시도해도 소용없음
            raise RuntimeError(f"DART 오류 {status}: {js.get('message')}")
        if status != "000":
            continue
        rows = js.get("list") or []
        for fs in ("CFS", "OFS"):  # 연결 우선, 없으면 개별
            cur, prev = {}, {}
            for it in rows:
                if it.get("fs_div") != fs or it.get("sj_div") not in ("IS", "CIS"):
                    continue
                k = ACCOUNTS.get((it.get("account_nm") or "").replace(" ", ""))
                if not k or k in cur:
                    continue
                cur[k] = num(it.get("thstrm_amount"))
                # 분기/반기: 전년 동분기(frmtrm_q_amount), 연간: 전기(frmtrm_amount)
                prev[k] = num(it.get("frmtrm_q_amount")) if rc != "11011" else None
                if prev[k] is None:
                    prev[k] = num(it.get("frmtrm_amount"))
            if cur.get("op") is not None or cur.get("rev") is not None:
                return _summarize(cur, prev, f"{year} {REPORTS[rc]}", "DART")
    return None


def _from_dart(codes: list[str]) -> dict[str, dict]:
    key = _dart_key()
    if not key:
        return {}
    cmap = _corp_codes(key)
    out = {}
    for code in codes:
        corp = cmap.get(code)
        if not corp:
            continue
        try:
            res = _dart_one(key, corp)
        except RuntimeError as e:
            log(f"{e} → DART 조회 중단")
            break
        if res:
            out[code] = res
    log(f"DART 실적 확보: {len(out)}/{len(codes)}")
    return out


# ───────────────────────── yfinance ─────────────────────────
def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if x != x else x  # NaN 제외


def _yf_row(df, names):
    for n in names:
        if n in df.index:
            return df.loc[n]
    return None


def _from_yf(codes: list[str], boards: dict[str, str]) -> dict[str, dict]:
    try:
        import yfinance as yf
    except ImportError:
        return {}
    out = {}
    for code in codes:
        sym = code + (".KQ" if boards.get(code) == "KOSDAQ" else ".KS")
        try:
            t = yf.Ticker(sym)
            q = t.quarterly_income_stmt
            period, cur, prev = None, {}, {}
            if q is not None and q.shape[1] >= 5:  # 최근 분기 vs 4분기 전 = 전년 동기
                q = q.sort_index(axis=1, ascending=False)
                c0, c4 = q.columns[0], q.columns[4]
                period = f"{c0.year} {(c0.month - 1) // 3 + 1}Q"
                src = q
                idx = (c0, c4)
            else:
                a = t.income_stmt
                if a is None or a.shape[1] < 2:
                    continue
                a = a.sort_index(axis=1, ascending=False)
                c0, c1 = a.columns[0], a.columns[1]
                period = f"{c0.year} 연간"
                src = a
                idx = (c0, c1)
            for k, names in (("rev", ["Total Revenue", "Operating Revenue"]),
                             ("op", ["Operating Income", "Total Operating Income As Reported"]),
                             ("ni", ["Net Income", "Net Income Common Stockholders"])):
                row = _yf_row(src, names)
                if row is not None:
                    cur[k] = _f(row.get(idx[0]))
                    prev[k] = _f(row.get(idx[1]))
            if cur:
                out[code] = _summarize(cur, prev, period, "yfinance")
        except Exception:
            continue
    log(f"yfinance 실적 확보: {len(out)}/{len(codes)}")
    return out


def collect(codes: list[str], boards: dict[str, str]) -> dict[str, dict]:
    out = _from_dart(codes)
    rest = [c for c in codes if c not in out]
    if rest:
        out.update(_from_yf(rest, boards))
    return out
