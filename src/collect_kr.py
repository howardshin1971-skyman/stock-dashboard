"""국내 주식 수집: 코스피200 + 코스닥150.

- 종목 목록: pykrx 지수 구성종목 → 실패 시 FinanceDataReader 시가총액 상위로 대체
- 가격: FinanceDataReader (네이버/KRX)
- 수급: 네이버 금융 '외국인·기관' 페이지 (기관/외국인 일별 순매매량)
- 재무: 네이버 금융 종목 메인 (PER, PBR, 배당, ROE, 매출·영업이익 성장)
"""
from __future__ import annotations

import os
import re
from datetime import timedelta

import pandas as pd
from bs4 import BeautifulSoup

from common import get, log, now_kst, num

NAVER = "https://finance.naver.com/item"


# ───────────────────────── 종목 목록 ─────────────────────────
EXCLUDE = "우$|우B$|우C$|\\d우$|스팩|리츠"


def _naver_market_sum(sosok: int, n: int, mkt: str) -> list[dict]:
    """네이버 시가총액 순위 페이지 (sosok 0=코스피, 1=코스닥). 페이지당 50종목."""
    rows = []
    page = 1
    while len(rows) < n and page <= 10:
        r = get(f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}")
        if r is None:
            break
        soup = BeautifulSoup(r.content.decode("euc-kr", "replace"), "lxml")
        links = soup.select("table.type_2 a.tltle")
        if not links:
            break
        for a in links:
            m = re.search(r"code=(\d{6})", a.get("href", ""))
            name = a.get_text(strip=True)
            if m and not re.search(EXCLUDE, name):
                rows.append({"code": m.group(1), "name": name, "market": mkt})
        page += 1
    return rows[:n]


def universe() -> pd.DataFrame:
    """columns: code, name, market. pykrx 지수 구성 → 네이버 시총 상위 → FDR 시총 상위 순으로 시도."""
    # 1) pykrx: 실제 코스피200·코스닥150 구성종목
    try:
        from pykrx import stock

        rows = []
        for idx, mkt in (("1028", "KOSPI"), ("2203", "KOSDAQ")):
            codes = stock.get_index_portfolio_deposit_file(idx)
            if not codes or len(codes) < 100:
                raise RuntimeError(f"구성종목 {len(codes or [])}개")
            rows += [{"code": c, "name": stock.get_market_ticker_name(c), "market": mkt} for c in codes]
        log(f"KR 종목 목록: pykrx 지수 구성 {len(rows)}개")
        return pd.DataFrame(rows).drop_duplicates("code")
    except Exception as e:
        log(f"pykrx 실패 ({e!r}) → 네이버 시가총액 상위로 대체")

    # 2) 네이버 시가총액 상위 (코스피 200 + 코스닥 150)
    rows = _naver_market_sum(0, 200, "KOSPI") + _naver_market_sum(1, 150, "KOSDAQ")
    if len(rows) >= 200:
        log(f"KR 종목 목록: 네이버 시총 상위 {len(rows)}개")
        return pd.DataFrame(rows).drop_duplicates("code")
    log(f"네이버 시총 목록 부족({len(rows)}개) → FinanceDataReader 로 대체")

    # 3) FinanceDataReader
    import FinanceDataReader as fdr

    listing = fdr.StockListing("KRX").rename(columns={"Code": "code", "Name": "name", "Market": "market"})
    rows = []
    for mkt, n in (("KOSPI", 200), ("KOSDAQ", 150)):
        sub = listing[listing["market"] == mkt].sort_values("Marcap", ascending=False)
        sub = sub[~sub["name"].str.contains(EXCLUDE, regex=True)]
        rows += [{"code": r.code, "name": r.name, "market": mkt} for r in sub.head(n).itertuples()]
    log(f"KR 종목 목록: FDR 시총 상위 {len(rows)}개")
    return pd.DataFrame(rows).drop_duplicates("code")


# ───────────────────────── 가격 ─────────────────────────
def _naver_chart(symbol: str, count: int) -> pd.DataFrame | None:
    """네이버 차트 API (종목코드 또는 KOSPI/KOSDAQ). 수정주가 아님에 유의."""
    r = get(f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0",
            sleep=0.05)
    if r is None:
        return None
    items = re.findall(r'data="([^"]+)"', r.content.decode("euc-kr", "replace"))
    rows = []
    for it in items:
        p = it.split("|")
        if len(p) >= 6:
            rows.append([pd.Timestamp(p[0]), *map(float, p[1:6])])
    if not rows:
        return None
    return pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"]).set_index("Date")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """거래정지일 등 0 으로 채워진 행 제거."""
    df = df[df["Close"] > 0].copy()
    for c in ("Open", "High", "Low"):
        df.loc[df[c] <= 0, c] = df["Close"]
    return df


def _price_one(code: str, start: str, count: int) -> pd.DataFrame | None:
    try:
        import FinanceDataReader as fdr

        df = fdr.DataReader(code, start)
        if df is not None and len(df) > 100:
            return _clean(df[["Open", "High", "Low", "Close", "Volume"]].astype(float))
    except Exception:
        pass
    df = _naver_chart(code, count)
    if df is not None and len(df) > 100:
        return _clean(df)
    return None


def prices(codes: list[str], lookback_days: int) -> dict[str, pd.DataFrame]:
    start = (now_kst() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    count = int(lookback_days * 0.7) + 10
    out, fails = {}, 0
    for i, code in enumerate(codes, 1):
        df = _price_one(code, start, count)
        if df is not None:
            out[code] = df
        else:
            fails += 1
        if i % 50 == 0:
            log(f"  KR 가격 {i}/{len(codes)} (실패 {fails})")
    return out


# ───────────────────────── 수급 ─────────────────────────
def _naver_flows(code: str, days: int = 20) -> dict | None:
    """네이버 외국인·기관 순매매 (최근 days 거래일)."""
    rows = []
    for page in (1, 2):
        r = get(f"{NAVER}/frgn.naver?code={code}&page={page}", retries=1)
        if r is None:
            break
        soup = BeautifulSoup(r.content.decode("euc-kr", "replace"), "lxml")
        tables = soup.select("table.type2")
        if len(tables) < 2:
            break
        for tr in tables[1].select("tr"):
            tds = [td.get_text(strip=True) for td in tr.select("td")]
            if len(tds) < 9 or not tds[0] or "." not in tds[0]:
                continue
            rows.append({
                "date": tds[0], "close": num(tds[1]), "volume": num(tds[4]),
                "inst": num(tds[5]) or 0.0, "foreign": num(tds[6]) or 0.0,
                "foreign_ratio": num(tds[8]),
            })
        if len(rows) >= days:
            break
    if not rows:
        return None
    df = pd.DataFrame(rows[:days])  # 최신 → 과거 순
    val = lambda col, n: float((df[col].head(n) * df["close"].head(n)).sum())  # noqa: E731

    def streak(col):
        k = 0
        for x in df[col]:
            if x > 0:
                k += 1
            else:
                break
        return k

    fr = df["foreign_ratio"].dropna()
    return {
        "foreign_5d": val("foreign", 5), "foreign_20d": val("foreign", 20),
        "inst_5d": val("inst", 5), "inst_20d": val("inst", 20),
        "foreign_streak": streak("foreign"), "inst_streak": streak("inst"),
        "foreign_ratio": float(fr.iloc[0]) if len(fr) else None,
        "foreign_ratio_chg": float(fr.iloc[0] - fr.iloc[-1]) if len(fr) > 1 else None,
    }


# ───────────────────────── 재무 ─────────────────────────
def _naver_fundamentals(code: str) -> dict:
    out = {}
    r = get(f"{NAVER}/main.naver?code={code}", retries=1)
    if r is None:
        return out
    soup = BeautifulSoup(r.content.decode("euc-kr", "replace"), "lxml")
    for key, sel in (("per", "#_per"), ("pbr", "#_pbr"), ("div_yield", "#_dvr")):
        el = soup.select_one(sel)
        out[key] = num(el.get_text()) if el else None
    sector = soup.select_one("div.section.trade_compare h4 em a, div.trade_compare h4 em a")
    if sector:
        out["sector"] = sector.get_text(strip=True)

    # 기업실적분석 표: 연간 4열(마지막은 추정치 E) + 분기 6열
    tbl = soup.select_one("div.section.cop_analysis table")
    if tbl is not None:
        heads = [th.get_text(strip=True) for th in tbl.select("thead tr")[1].select("th")] \
            if len(tbl.select("thead tr")) > 1 else []
        annual_heads = heads[:4]
        actual_idx = [i for i, h in enumerate(annual_heads) if "(E)" not in h]
        data = {}
        for tr in tbl.select("tbody tr"):
            th = tr.select_one("th")
            if not th:
                continue
            data[th.get_text(strip=True)] = [num(td.get_text()) for td in tr.select("td")][:4]

        def pick(label_start):
            for k, v in data.items():
                if k.startswith(label_start):
                    return v
            return None

        def growth(vals):
            if not vals or len(actual_idx) < 2:
                return None
            a, b = vals[actual_idx[-2]], vals[actual_idx[-1]]
            if a is None or b is None or a <= 0:
                return None
            return (b / a - 1) * 100

        roe = pick("ROE")
        if roe and actual_idx:
            out["roe"] = roe[actual_idx[-1]]
        out["revenue_growth"] = growth(pick("매출액"))
        out["op_income_growth"] = growth(pick("영업이익"))
    return out


# ───────────────────────── KRX(pykrx) 대체 경로 ─────────────────────────
# KRX 정보데이터시스템은 로그인이 필요하다. GitHub Secrets 에 KRX_ID / KRX_PW 를 넣으면 사용된다.
_state = {"naver_fail": 0, "krx_funda": None, "krx_date": None}
NAVER_GIVE_UP = 5  # 네이버가 연속 5번 실패하면 이후엔 건너뜀 (해외 IP 차단 등)


def _krx_ready() -> bool:
    return bool(os.environ.get("KRX_ID") and os.environ.get("KRX_PW"))


def _krx_date() -> str:
    if _state["krx_date"] is None:
        from pykrx import stock
        try:
            _state["krx_date"] = stock.get_nearest_business_day_in_a_week()
        except Exception:
            _state["krx_date"] = now_kst().strftime("%Y%m%d")
    return _state["krx_date"]


def _krx_flows(code: str, days: int = 20) -> dict | None:
    from pykrx import stock

    end = _krx_date()
    start = (pd.Timestamp(end) - pd.Timedelta(days=days * 2)).strftime("%Y%m%d")
    df = stock.get_market_trading_value_by_date(start, end, code)
    if df is None or df.empty or "외국인합계" not in df:
        return None
    df = df.sort_index(ascending=False).head(days)  # 최신 → 과거

    def streak(col):
        k = 0
        for x in df[col]:
            if x > 0:
                k += 1
            else:
                break
        return k

    return {
        "foreign_5d": float(df["외국인합계"].head(5).sum()), "foreign_20d": float(df["외국인합계"].sum()),
        "inst_5d": float(df["기관합계"].head(5).sum()), "inst_20d": float(df["기관합계"].sum()),
        "foreign_streak": streak("외국인합계"), "inst_streak": streak("기관합계"),
        "foreign_ratio": None, "foreign_ratio_chg": None,
    }


def _krx_fundamentals(code: str) -> dict:
    if _state["krx_funda"] is None:
        from pykrx import stock
        try:
            _state["krx_funda"] = stock.get_market_fundamental(_krx_date(), market="ALL")
        except Exception as e:
            log(f"KRX 재무 조회 실패: {e!r}")
            _state["krx_funda"] = pd.DataFrame()
    t = _state["krx_funda"]
    if t is None or t.empty or code not in t.index:
        return {}
    r = t.loc[code]
    eps, bps = float(r.get("EPS", 0) or 0), float(r.get("BPS", 0) or 0)
    return {
        "per": float(r["PER"]) if r.get("PER") else None,
        "pbr": float(r["PBR"]) if r.get("PBR") else None,
        "div_yield": float(r["DIV"]) if r.get("DIV") is not None else None,
        "roe": eps / bps * 100 if bps > 0 else None,
    }


def _naver_try(fn, code):
    if _state["naver_fail"] >= NAVER_GIVE_UP:
        return None
    try:
        res = fn(code)
    except Exception:
        res = None
    if res:
        _state["naver_fail"] = 0
    else:
        _state["naver_fail"] += 1
        if _state["naver_fail"] == NAVER_GIVE_UP:
            log("네이버 금융 응답 없음 → 이후 네이버 조회 생략" + (" (KRX 로 대체)" if _krx_ready() else ""))
    return res


def flows(code: str) -> dict | None:
    """수급: 네이버 → KRX(pykrx, 로그인 필요) 순."""
    res = _naver_try(_naver_flows, code)
    if not res and _krx_ready():
        try:
            res = _krx_flows(code)
        except Exception as e:
            log(f"  KRX 수급 실패 {code}: {e!r}")
    return res


def fundamentals(code: str) -> dict:
    """재무: 네이버 → KRX(pykrx, 로그인 필요) 순. 둘 다 없으면 빈 dict."""
    res = _naver_try(_naver_fundamentals, code)
    if not res or res.get("per") is None:
        krx = _krx_fundamentals(code) if _krx_ready() else {}
        res = {**krx, **{k: v for k, v in (res or {}).items() if v is not None}}
    return res or {}


# ───────────────────────── 지수 (시장 체제 감지용) ─────────────────────────
def index_prices(lookback_days: int) -> dict[str, pd.DataFrame | None]:
    import FinanceDataReader as fdr

    start = (now_kst() - timedelta(days=max(lookback_days, 420))).strftime("%Y-%m-%d")
    out = {}
    for name, sym in (("코스피", "KS11"), ("코스닥", "KQ11")):
        df = None
        try:
            df = fdr.DataReader(sym, start)[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        except Exception as e:
            log(f"지수(FDR) 실패 {name}: {e!r}")
        if df is None or len(df) < 210:
            df = _naver_chart("KOSPI" if sym == "KS11" else "KOSDAQ", 320)
        out[name] = df
        log(f"지수 {name}: {0 if df is None else len(df)}일")
    return out


# ───────────────────────── 실적 성장 ─────────────────────────
def earnings(codes: list[str], boards: dict[str, str]) -> dict[str, dict]:
    import earnings as _e
    return _e.collect(codes, boards)


# ───────────────────────── 공시 위험 필터 ─────────────────────────
def disclosures(codes: list[str], cfg: dict) -> dict[str, dict]:
    import disclosures as _d
    return _d.scan(codes, cfg)
