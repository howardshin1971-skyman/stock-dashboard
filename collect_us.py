"""미국 주식 수집: S&P500.

- 종목 목록: 위키백과 → 실패 시 GitHub datasets CSV
- 가격: yfinance 일괄 다운로드
- 재무: yfinance Ticker.info (후보 종목만)
- 수급: 미국은 일별 투자자별 매매 공개 데이터가 없어 거래량 기반 매집 지표로 대체 (indicators.py)
"""
from __future__ import annotations

from io import StringIO

import pandas as pd

from common import get, log

WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"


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
            except Exception:
                pass
        log(f"  US 가격 {min(i + 100, len(codes))}/{len(codes)}")
    return out


def fundamentals(code: str) -> dict:
    import yfinance as yf

    try:
        info = yf.Ticker(code).info or {}
    except Exception as e:
        log(f"  재무 실패 {code}: {e}")
        return {}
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
        "earnings_period": "최근 분기" if info.get("revenueGrowth") is not None else None,
        "analyst_rating": info.get("recommendationKey"),
    }


def index_prices(lookback_days: int) -> dict[str, pd.DataFrame | None]:
    """시장 체제 감지용 지수: S&P500, 나스닥. yfinance(두 방식) → FinanceDataReader 순으로 시도."""
    cols = ["Open", "High", "Low", "Close", "Volume"]

    def tidy(df):
        if df is None or len(df) == 0:
            return None
        if hasattr(df.columns, "levels"):  # 멀티인덱스 컬럼 정리
            df.columns = df.columns.get_level_values(0)
        df = df[[c for c in cols if c in df.columns]].dropna(subset=["Close"]).astype(float)
        if df.index.tz is not None:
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
