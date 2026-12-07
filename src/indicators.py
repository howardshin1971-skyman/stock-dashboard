"""가격 데이터(OHLCV)에서 기술적 지표와 시그널을 계산한다.

입력 df: DatetimeIndex, 컬럼 Open, High, Low, Close, Volume (오래된 날짜 → 최근 순)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _safe(x, nd=4):
    """NaN/inf 를 None 으로 바꿔 JSON 직렬화가 가능하게."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, nd)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def vcp_metrics(df: pd.DataFrame) -> dict:
    """VCP(변동성 수축 패턴) 근사.

    최근 60거래일을 20일씩 3구간으로 나눠 구간별 (고가-저가)/고가 폭을 구한다.
    폭이 점점 줄어들고(수축), 마지막 구간 거래량이 줄었으면 VCP 형태로 본다.
    """
    if len(df) < 60:
        return {"vcp": False, "vcp_contractions": [], "vcp_score": 0.0}
    recent = df.iloc[-60:]
    ranges, vols = [], []
    for i in range(3):
        seg = recent.iloc[i * 20:(i + 1) * 20]
        hi, lo = seg["High"].max(), seg["Low"].min()
        ranges.append((hi - lo) / hi if hi > 0 else np.nan)
        vols.append(seg["Volume"].mean())
    contracting = ranges[0] > ranges[1] > ranges[2]
    vol_dry = vols[2] < vols[0]
    tight = ranges[2] < 0.12  # 마지막 구간 변동폭 12% 미만
    score = 0.0
    if ranges[0] > ranges[1]:
        score += 0.3
    if ranges[1] > ranges[2]:
        score += 0.3
    if vol_dry:
        score += 0.2
    if tight:
        score += 0.2
    return {
        "vcp": bool(contracting and vol_dry and tight),
        "vcp_contractions": [_safe(r * 100, 1) for r in ranges],
        "vcp_score": score,
    }


def technical_metrics(df: pd.DataFrame) -> dict | None:
    """한 종목의 기술적 지표 묶음. 데이터가 부족하면 None."""
    if df is None or len(df) < 130:
        return None
    df = df.dropna(subset=["Close"])
    c, v = df["Close"], df["Volume"]
    last = c.iloc[-1]
    ma = {n: c.rolling(n).mean().iloc[-1] for n in (5, 20, 50, 60, 120, 200)}
    high52 = df["High"].iloc[-252:].max()
    low52 = df["Low"].iloc[-252:].min()

    def ret(n):
        return last / c.iloc[-n - 1] - 1 if len(c) > n else np.nan

    vol5 = v.iloc[-5:].mean()
    vol50 = v.iloc[-50:].mean()
    tv20 = (c * v).iloc[-20:].mean()  # 평균 거래대금
    r = rsi(c).iloc[-1]

    # 거래량 기반 매집 지표 (미장 수급 대용)
    up = c.diff() > 0
    upvol = v[-20:][up[-20:]].sum()
    downvol = v[-20:][~up[-20:]].sum()
    ud_ratio = upvol / downvol if downvol > 0 else np.nan
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    obv_slope = (obv.iloc[-1] - obv.iloc[-21]) / (v.iloc[-60:].mean() * 20) if len(obv) > 21 else np.nan

    m = {
        "close": _safe(last, 4),
        "change_pct": _safe((last / c.iloc[-2] - 1) * 100, 2),
        "ma20": _safe(ma[20]), "ma50": _safe(ma[50]), "ma60": _safe(ma[60]),
        "ma120": _safe(ma[120]), "ma200": _safe(ma[200]),
        "high52": _safe(high52), "low52": _safe(low52),
        "from_high52_pct": _safe((last / high52 - 1) * 100, 2),
        "from_low52_pct": _safe((last / low52 - 1) * 100, 2),
        "ret_1m": _safe(ret(21) * 100, 2),
        "ret_3m": _safe(ret(63) * 100, 2),
        "ret_6m": _safe(ret(126) * 100, 2),
        "vol_ratio": _safe(vol5 / vol50 if vol50 > 0 else np.nan, 2),
        "trading_value_20d": _safe(tv20, 0),
        "rsi14": _safe(r, 1),
        "updown_vol_ratio": _safe(ud_ratio, 2),
        "obv_slope": _safe(obv_slope, 3),
        "aligned": bool(last > ma[20] > ma[60] > ma[120]),
        "above_ma200": bool(not np.isnan(ma[200]) and last > ma[200]),
    }
    m.update(vcp_metrics(df))
    return m


def technical_raw_score(m: dict) -> float:
    """시장 내 백분위 변환 전, 규칙 기반 기술 점수(0~100)."""
    s = 0.0
    # 1) 추세 (최대 30)
    if m["aligned"]:
        s += 20
    elif m["close"] and m["ma60"] and m["close"] > m["ma60"]:
        s += 8
    if m["above_ma200"]:
        s += 10
    # 2) 52주 고점 근접 (최대 20)
    fh = m["from_high52_pct"]
    if fh is not None:
        if fh >= -5:
            s += 20
        elif fh >= -15:
            s += 12
        elif fh >= -25:
            s += 5
    # 3) VCP (최대 20)
    s += 20 * (m["vcp_score"] or 0)
    # 4) 거래량 증가 (최대 15)
    vr = m["vol_ratio"] or 0
    s += 15 if vr >= 2 else 10 if vr >= 1.5 else 5 if vr >= 1.1 else 0
    # 5) RSI 과열 감점 / 적정 가점 (최대 15)
    r = m["rsi14"] or 50
    if 50 <= r <= 70:
        s += 15
    elif 40 <= r < 50 or 70 < r <= 78:
        s += 8
    elif r > 85:
        s -= 10
    return max(0.0, min(100.0, s))


def technical_signals(m: dict) -> list[str]:
    """사람이 읽을 수 있는 추천 근거 문장."""
    out = []
    if m["aligned"]:
        out.append("이동평균 정배열 (20>60>120일)")
    if m["from_high52_pct"] is not None and m["from_high52_pct"] >= -5:
        out.append(f"52주 신고가 근접 ({m['from_high52_pct']:+.1f}%)")
    if m["vcp"]:
        cs = " → ".join(f"{x:.0f}%" for x in m["vcp_contractions"] if x is not None)
        out.append(f"VCP 변동성 수축 ({cs})")
    if (m["vol_ratio"] or 0) >= 1.5:
        out.append(f"거래량 급증 (평소 대비 {m['vol_ratio']:.1f}배)")
    if m["rsi14"] and m["rsi14"] > 80:
        out.append(f"⚠ RSI 과열 ({m['rsi14']:.0f})")
    return out


# ───────────────────────── 리스크 ─────────────────────────
def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def risk_metrics(df: pd.DataFrame, index_close: pd.Series | None = None) -> dict:
    """변동성·손절 참고선·최대낙폭·베타. 매매 지시가 아닌 참고 정보."""
    c = df["Close"]
    last = float(c.iloc[-1])
    a = float(atr(df).iloc[-1])
    rets = c.pct_change().dropna()
    vol60 = float(rets.iloc[-60:].std() * np.sqrt(252) * 100)
    yr = c.iloc[-252:]
    mdd = float(((yr / yr.cummax()) - 1).min() * 100)
    cur_dd = float((last / yr.max() - 1) * 100)
    low20 = float(df["Low"].iloc[-20:].min())
    stop_atr = last - 2 * a
    beta = None
    if index_close is not None and len(index_close) > 60:
        ir = index_close.pct_change()
        j = pd.concat([rets, ir], axis=1, join="inner").dropna().iloc[-250:]
        if len(j) > 60 and j.iloc[:, 1].var() > 0:
            beta = float(j.iloc[:, 0].cov(j.iloc[:, 1]) / j.iloc[:, 1].var())
    return {
        "atr14": _safe(a, 4),
        "atr_pct": _safe(a / last * 100, 2),
        "volatility_60d": _safe(vol60, 1),          # 연환산 변동성(%)
        "mdd_1y": _safe(mdd, 1),                     # 1년 최대낙폭(%)
        "drawdown_now": _safe(cur_dd, 1),            # 1년 고점 대비 현재(%)
        "stop_atr": _safe(stop_atr, 4),              # 현재가 - 2×ATR
        "stop_atr_pct": _safe((stop_atr / last - 1) * 100, 2),
        "stop_low20": _safe(low20, 4),               # 최근 20일 최저가
        "stop_low20_pct": _safe((low20 / last - 1) * 100, 2),
        "beta": _safe(beta, 2),
    }


def risk_level(atr_pct_rank: float | None) -> str | None:
    """후보 내 ATR% 백분위 → 낮음/보통/높음."""
    if atr_pct_rank is None or np.isnan(atr_pct_rank):
        return None
    return "높음" if atr_pct_rank >= 70 else "낮음" if atr_pct_rank <= 30 else "보통"
