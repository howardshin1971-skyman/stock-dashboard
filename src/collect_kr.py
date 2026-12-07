"""국내 주식 수집: 코스피200 + 코스닥150.

- 종목 목록: pykrx 지수 구성종목 → 실패 시 FinanceDataReader 시가총액 상위로 대체
- 가격: FinanceDataReader (네이버/KRX)
- 수급: 네이버 금융 '외국인·기관' 페이지 (기관/외국인 일별 순매매량)
- 재무: 네이버 금융 종목 메인 (PER, PBR, 배당, ROE, 매출·영업이익 성장)
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
from bs4 import BeautifulSoup

from common import get, log, now_kst, num

NAVER = "https://finance.naver.com/item"


# ───────────────────────── 종목 목록 ─────────────────────────
def universe() -> pd.DataFrame:
    """columns: code, name, market"""
    import FinanceDataReader as fdr

    listing = fdr.StockListing("KRX")
    listing = listing.rename(columns={"Code": "code", "Name": "name", "Market": "market"})
    names = dict(zip(listing["code"], listing["name"]))

    rows = []
    try:
        from pykrx import stock

        for idx, mkt in (("1028", "KOSPI"), ("2203", "KOSDAQ")):
            codes = stock.get_index_portfolio_deposit_file(idx)
            if not codes:
                raise RuntimeError("빈 구성종목")
            rows += [{"code": c, "name": names.get(c, c), "market": mkt} for c in codes]
        log(f"KR 구성종목(pykrx): {len(rows)}개")
    except Exception as e:  # KRX 사이트 변경·로그인 요구 등
        log(f"pykrx 지수 구성종목 실패 → 시가총액 상위로 대체 ({e})")
        rows = []
        for mkt, n in (("KOSPI", 200), ("KOSDAQ", 150)):
            sub = listing[listing["market"] == mkt].sort_values("Marcap", ascending=False)
            # 우선주·스팩·리츠 제외
            sub = sub[~sub["name"].str.contains("우$|우B$|스팩|리츠", regex=True)]
            rows += [{"code": r.code, "name": r.name, "market": mkt} for r in sub.head(n).itertuples()]
    return pd.DataFrame(rows).drop_duplicates("code")


# ───────────────────────── 가격 ─────────────────────────
def prices(codes: list[str], lookback_days: int) -> dict[str, pd.DataFrame]:
    import FinanceDataReader as fdr

    start = (now_kst() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    out = {}
    for i, code in enumerate(codes, 1):
        try:
            df = fdr.DataReader(code, start)
            if len(df):
                out[code] = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        except Exception as e:
            log(f"  가격 실패 {code}: {e}")
        if i % 50 == 0:
            log(f"  KR 가격 {i}/{len(codes)}")
    return out


# ───────────────────────── 수급 ─────────────────────────
def flows(code: str, days: int = 20) -> dict | None:
    """네이버 외국인·기관 순매매 (최근 days 거래일)."""
    rows = []
    for page in (1, 2):
        r = get(f"{NAVER}/frgn.naver?code={code}&page={page}")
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
def fundamentals(code: str) -> dict:
    out = {}
    r = get(f"{NAVER}/main.naver?code={code}")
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
