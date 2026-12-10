"""미국 주식 수집: S&P500.

- 종목 목록: 위키백과 → 실패 시 GitHub datasets CSV
- 가격: yfinance 일괄 다운로드
- 지수: S&P500·나스닥 (yfinance → FinanceDataReader)
- 재무: yfinance Ticker.info → 비어 있으면 SEC EDGAR(미국 공시) 재무제표로 직접 계산
- 수급: 미국은 일별 투자자별 매매 공개 데이터가 없어 거래량 기반 매집 지표로 대체 (indicators.py)
"""
from __future__ import annotations

import time
from io import StringIO

import pandas as pd

from common import get, log, session

WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
SEC_UA = "stock-dashboard howardshin1971-skyman@users.noreply.github.com"  # SEC 는 연락처가 담긴 User-Agent 를 요구

_last_close: dict[str, float] = {}
_state = {"yf_fail": 0}


def universe() -> pd.DataFrame:
    """columns: code, name, market, sector"""
    df = None
    r = get(WIKI)
    if r is not None:
        try:
            df = pd.read_html(StringIO(r.text))[0]
            df = df.rename(columns={"Symbol": "code", "Security": "name", "GICS Sector": "sector"})
        except Exception as e:
            log(f"위키 파싱 실패: {e}")
            df = None
    if df is None:
        r = get(CSV)
        df = pd.read_csv(StringIO(r.text)).rename(
            columns={"Symbol": "code", "Security": "name", "GICS Sector": "sector", "Name": "name", "Sector": "sector"})
    df["code"] = df["code"].str.replace(".", "-", regex=False)  # BRK.B → BRK-B
    df["market"] = "S&P500"
    log(f"US 구성종목: {len(df)}개")
    return df[["code", "name", "market", "sector"]]


def prices(codes: list[str], lookback_days: int) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    period = "2y" if lookback_days > 365 else "1y"
    out = {}
    for i in range(0, len(codes), 100):
        batch = codes[i:i + 100]
        data = yf.download(batch, period=period, group_by="ticker", auto_adjust=True,
                           threads=True, progress=False)
        for t in batch:
            try:
                df = data[t] if len(batch) > 1 else data
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).astype(float)
                if len(df):
                    out[t] = df
                    _last_close[t] = float(df["Close"].iloc[-1])
            except Exception:
                pass
        log(f"  US 가격 {min(i + 100, len(codes))}/{len(codes)}")
    return out


# ───────────────────────── 지수 (시장 체제 감지용) ─────────────────────────
def index_prices(lookback_days: int) -> dict[str, pd.DataFrame | None]:
    """S&P500, 나스닥. yfinance(두 방식) → FinanceDataReader 순으로 시도."""
    cols = ["Open", "High", "Low", "Close", "Volume"]

    def tidy(df):
        if df is None or len(df) == 0:
            return None
        if hasattr(df.columns, "levels"):
            df.columns = df.columns.get_level_values(0)
        df = df[[c for c in cols if c in df.columns]].dropna(subset=["Close"]).astype(float)
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        if "Volume" not in df:
            df["Volume"] = 0.0
        return df if len(df) >= 210 else None

    out = {}
    for name, ysym, fsym in (("S&P500", "^GSPC", "US500"), ("나스닥", "^IXIC", "IXIC")):
        df, errs = None, []
        try:
            import yfinance as yf
            df = tidy(yf.Ticker(ysym).history(period="2y", auto_adjust=True))
            if df is None:
                df = tidy(yf.download(ysym, period="2y", auto_adjust=True, progress=False))
        except Exception as e:
            errs.append(f"yfinance {e!r}")
        if df is None:
            try:
                import FinanceDataReader as fdr
                df = tidy(fdr.DataReader(fsym, (pd.Timestamp.today() - pd.Timedelta(days=760)).strftime("%Y-%m-%d")))
            except Exception as e:
                errs.append(f"FDR {e!r}")
        out[name] = df
        log(f"지수 {name}: {0 if df is None else len(df)}일" + (f" ({'; '.join(errs)})" if errs and df is None else ""))
    return out


# ───────────────────────── 재무 ─────────────────────────
def _from_yf(code: str) -> dict:
    """yfinance .info. 연속 실패하면(야후 차단·한도) 이후엔 건너뛴다."""
    if _state["yf_fail"] >= 5:
        return {}
    import yfinance as yf

    try:
        info = yf.Ticker(code).info or {}
    except Exception as e:
        _state["yf_fail"] += 1
        if _state["yf_fail"] <= 2:
            log(f"  yfinance 재무 실패 {code}: {e!r}")
        if _state["yf_fail"] == 5:
            log("  yfinance 재무가 계속 실패 → 이후 SEC 공시 데이터로만 계산")
        return {}
    if not info.get("trailingPE") and not info.get("priceToBook"):
        _state["yf_fail"] += 1
        return {}
    _state["yf_fail"] = 0
    pct = lambda x: x * 100 if isinstance(x, (int, float)) else None  # noqa: E731
    return {
        "per": info.get("trailingPE"),
        "forward_per": info.get("forwardPE"),
        "pbr": info.get("priceToBook"),
        "roe": pct(info.get("returnOnEquity")),
        "revenue_growth": pct(info.get("revenueGrowth")),
        "op_income_growth": pct(info.get("earningsGrowth")),
        "div_yield": info.get("dividendYield"),
        "market_cap": info.get("marketCap"),
        "sector": info.get("sector"),
        "target_price": info.get("targetMeanPrice"),
        "analyst_rating": info.get("recommendationKey"),
        "earnings_period": "최근 분기" if info.get("revenueGrowth") is not None else None,
        "earnings_source": "yfinance",
    }


# SEC EDGAR (미국 증권거래위원회 공시, 무료·키 불필요)
_cik: dict[str, str] | None = None


def _sec_get(url: str):
    for i in range(3):
        try:
            r = session().get(url, headers={"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}, timeout=20)
            time.sleep(0.12)  # SEC 한도: 초당 10회
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(1 + i)
    return None


def _cik_map() -> dict[str, str]:
    global _cik
    if _cik is None:
        js = _sec_get("https://www.sec.gov/files/company_tickers.json") or {}
        _cik = {v["ticker"].upper().replace(".", "-"): str(v["cik_str"]).zfill(10) for v in js.values()}
        log(f"SEC 종목코드 {len(_cik)}개 로드")
    return _cik


def _facts(cik: str, concept: str, taxonomy: str = "us-gaap") -> list[dict]:
    js = _sec_get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{concept}.json")
    if not js:
        return []
    for unit, rows in (js.get("units") or {}).items():
        if unit in ("USD", "shares", "USD/shares"):
            return [r for r in rows if r.get("form") in ("10-K", "10-Q", "10-K/A", "10-Q/A")]
    return []


def _dur(r) -> int | None:
    if not r.get("start"):
        return None
    return (pd.Timestamp(r["end"]) - pd.Timestamp(r["start"])).days


def _dedupe(rows):
    d = {}
    for r in rows:
        d[(r.get("start"), r["end"])] = r  # 나중에 제출된 값이 덮어씀(정정 반영)
    return list(d.values())


def ttm(rows: list[dict]) -> float | None:
    """흐름 항목(순이익 등)의 최근 12개월 합: 최근 연간 + (올해 누적 − 작년 같은 기간 누적)."""
    rows = _dedupe([r for r in rows if _dur(r)])
    annual = sorted([r for r in rows if 350 <= _dur(r) <= 380], key=lambda r: r["end"])
    if not annual:
        return None
    a = annual[-1]
    ytd = sorted([r for r in rows if 80 <= _dur(r) < 350 and r["end"] > a["end"] and r["start"] > a["start"]],
                 key=lambda r: (r["end"], _dur(r)))
    if ytd:
        y = ytd[-1]
        y_end = pd.Timestamp(y["end"])
        prior = [r for r in rows if abs((pd.Timestamp(r["end"]) - (y_end - pd.DateOffset(years=1))).days) <= 10
                 and abs(_dur(r) - _dur(y)) <= 10]
        if prior:
            return float(a["val"]) + float(y["val"]) - float(prior[-1]["val"])
    if (pd.Timestamp.today() - pd.Timestamp(a["end"])).days <= 460:
        return float(a["val"])
    return None


def quarter_yoy(rows: list[dict]) -> tuple[float | None, float | None, str | None]:
    """최근 분기(3개월) 값과 전년 동분기 값. 없으면 최근 연간 vs 전년 연간."""
    rows = _dedupe([r for r in rows if _dur(r)])
    q = sorted([r for r in rows if 80 <= _dur(r) <= 100], key=lambda r: r["end"])
    if q:
        cur = q[-1]
        e = pd.Timestamp(cur["end"])
        prev = [r for r in q if abs((pd.Timestamp(r["end"]) - (e - pd.DateOffset(years=1))).days) <= 10]
        if prev and (pd.Timestamp.today() - e).days <= 200:
            return float(cur["val"]), float(prev[-1]["val"]), f"{e.year} {(e.month - 1) // 3 + 1}Q"
    a = sorted([r for r in rows if 350 <= _dur(r) <= 380], key=lambda r: r["end"])
    if len(a) >= 2:
        return float(a[-1]["val"]), float(a[-2]["val"]), f"{pd.Timestamp(a[-1]['end']).year} 연간"
    return None, None, None


def _latest_instant(rows: list[dict]) -> float | None:
    rows = [r for r in rows if not r.get("start")]
    if not rows:
        return None
    return float(sorted(rows, key=lambda r: r["end"])[-1]["val"])


def _first(cik, concepts, taxonomy="us-gaap"):
    for c in concepts:
        rows = _facts(cik, c, taxonomy)
        if rows:
            return rows
    return []


def _growth(cur, prev):
    if cur is None or prev is None or prev <= 0:
        return None
    return (cur / prev - 1) * 100


def _from_sec(code: str) -> dict:
    cik = _cik_map().get(code.upper())
    price = _last_close.get(code)
    if not cik:
        return {}
    ni = _first(cik, ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"])
    eq = _first(cik, ["StockholdersEquity",
                      "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"])
    sh = _first(cik, ["EntityCommonStockSharesOutstanding"], "dei") or \
        _first(cik, ["WeightedAverageNumberOfDilutedSharesOutstanding"])
    rev = _first(cik, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"])
    op = _first(cik, ["OperatingIncomeLoss"])

    ni_ttm = ttm(ni)
    equity = _latest_instant(eq)
    shares = _latest_instant(sh) if sh and not sh[0].get("start") else (
        float(sorted(sh, key=lambda r: r["end"])[-1]["val"]) if sh else None)
    out = {"earnings_source": "SEC"}
    if price and shares:
        mcap = price * shares
        out["market_cap"] = mcap
        if ni_ttm:
            out["per"] = mcap / ni_ttm if ni_ttm > 0 else -abs(mcap / ni_ttm)  # 적자는 음수 PER
        if equity and equity > 0:
            out["pbr"] = mcap / equity
    if ni_ttm is not None and equity and equity > 0:
        out["roe"] = ni_ttm / equity * 100
    r_c, r_p, period = quarter_yoy(rev)
    o_c, o_p, period_o = quarter_yoy(op if op else ni)
    n_c, n_p, _ = quarter_yoy(ni)
    out.update({
        "revenue_growth": _growth(r_c, r_p),
        "op_income_growth": _growth(o_c, o_p),
        "net_income_growth": _growth(n_c, n_p),
        "op_turnaround": bool(o_c is not None and o_p is not None and o_p <= 0 < o_c),
        "op_loss": bool(o_c is not None and o_c < 0),
        "earnings_period": period or period_o,
    })
    return out


def fundamentals(code: str) -> dict:
    res = _from_yf(code)
    if res.get("per") is None and res.get("pbr") is None:
        sec = _from_sec(code)
        res = {**sec, **{k: v for k, v in res.items() if v is not None}}
    return res
