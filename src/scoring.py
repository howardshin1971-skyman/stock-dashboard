"""점수화: 각 요소를 0~100 으로 만들고 가중합으로 최종 점수 계산.

원칙: 점수는 결정적 공식으로 계산(재현 가능), AI 는 뉴스 감성·해설만 담당.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pct_rank(s: pd.Series, higher_better: bool = True) -> pd.Series:
    """시장 내 백분위(0~100). 결측은 NaN 유지."""
    r = s.rank(pct=True, ascending=higher_better)
    return r * 100


def _mean_available(df: pd.DataFrame) -> pd.Series:
    return df.mean(axis=1, skipna=True)


# ───────────────────────── 수급 ─────────────────────────
def flow_scores_kr(c: pd.DataFrame) -> tuple[pd.Series, dict]:
    """외국인·기관 순매수 금액을 평균 거래대금으로 나눠 종목 크기 차이를 보정."""
    tv = c["trading_value_20d"].replace(0, np.nan)
    parts = pd.DataFrame({
        "f5": pct_rank(c["foreign_5d"] / tv),
        "f20": pct_rank(c["foreign_20d"] / tv),
        "i5": pct_rank(c["inst_5d"] / tv),
        "i20": pct_rank(c["inst_20d"] / tv),
        "fstreak": (c["foreign_streak"].clip(upper=5) / 5 * 100),
        "istreak": (c["inst_streak"].clip(upper=5) / 5 * 100),
    })
    w = {"f5": .25, "f20": .2, "i5": .2, "i20": .15, "fstreak": .1, "istreak": .1}
    score = sum(parts[k].fillna(50) * v for k, v in w.items())
    score[c["foreign_5d"].isna()] = np.nan
    return score, {}


def flow_scores_us(c: pd.DataFrame) -> tuple[pd.Series, dict]:
    parts = pd.DataFrame({
        "ud": pct_rank(c["updown_vol_ratio"]),
        "obv": pct_rank(c["obv_slope"]),
    })
    return parts["ud"].fillna(50) * .5 + parts["obv"].fillna(50) * .5, {}


def _v(row, k):
    """None/NaN → None, 그 외 float."""
    x = row.get(k)
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


def _b(row, k) -> bool:
    x = row.get(k)
    return bool(x) if isinstance(x, (bool, np.bool_)) else False


def flow_signals_kr(row) -> list[str]:
    out = []
    fs, ist = _v(row, "foreign_streak") or 0, _v(row, "inst_streak") or 0
    if fs >= 3:
        out.append(f"외국인 {int(fs)}일 연속 순매수")
    if ist >= 3:
        out.append(f"기관 {int(ist)}일 연속 순매수")
    f5, i5 = _v(row, "foreign_5d"), _v(row, "inst_5d")
    if f5 and i5 and f5 > 0 and i5 > 0:
        out.append("외국인·기관 5일 동반 순매수")
    chg = _v(row, "foreign_ratio_chg")
    if chg is not None and chg >= 0.5:
        out.append(f"외국인 지분율 +{chg:.2f}%p (20일)")
    return out


def flow_signals_us(row) -> list[str]:
    out = []
    if (_v(row, "updown_vol_ratio") or 0) >= 1.5:
        out.append(f"상승일 거래량 우위 ({row['updown_vol_ratio']:.1f}배)")
    if (_v(row, "obv_slope") or 0) >= 0.3:
        out.append("OBV 상승 (매집 흔적)")
    return out


# ───────────────────────── 재무 ─────────────────────────
def fundamental_scores(c: pd.DataFrame) -> pd.Series:
    """가치(PER·PBR) + 퀄리티(ROE) + 성장(최근 분기 매출·영업이익 YoY).

    CAN SLIM 의 C(분기 이익 급증)를 반영해 이익 성장 비중을 가장 크게 둔다.
    """
    per = c["per"].where(c["per"] > 0)       # 적자(음수 PER)는 제외 → 결측
    pbr = c["pbr"].where(c["pbr"] > 0)
    parts = pd.DataFrame({
        "per": pct_rank(per, higher_better=False),
        "pbr": pct_rank(pbr, higher_better=False),
        "roe": pct_rank(c["roe"]),
        "rev": pct_rank(c["revenue_growth"]),
        "op": pct_rank(c["op_income_growth"]),
    })
    parts.loc[c["per"] <= 0, "per"] = 0      # 적자 기업은 PER 0점
    if "op_turnaround" in c:
        parts.loc[c["op_turnaround"].fillna(False).astype(bool), "op"] = 90  # 흑자 전환은 상위권 대우
    if "op_loss" in c:
        parts.loc[c["op_loss"].fillna(False).astype(bool), "op"] = 0  # 최근 분기 영업적자
    w = pd.Series({"per": .20, "pbr": .10, "roe": .20, "rev": .20, "op": .30})
    avail = parts.notna()
    wsum = (avail * w).sum(axis=1).replace(0, np.nan)
    return (parts.fillna(0) * w).sum(axis=1) / wsum


def fundamental_signals(row) -> list[str]:
    out = []
    roe, per = _v(row, "roe"), _v(row, "per")
    period = row.get("earnings_period")
    period = f" ({period}, YoY)" if isinstance(period, str) else ""
    g = _v(row, "op_income_growth")
    rg = _v(row, "revenue_growth")
    if _b(row, "op_turnaround"):
        out.append(f"영업이익 흑자 전환{period}")
    elif g is not None and g >= 25:
        out.append(f"영업이익 +{g:.0f}%{period}")
    if rg is not None and rg >= 20:
        out.append(f"매출 +{rg:.0f}%{period}")
    if roe is not None and roe >= 15:
        out.append(f"고ROE ({roe:.1f}%)")
    if per is not None and 0 < per <= 10:
        out.append(f"저PER ({per:.1f}배)")
    if _b(row, "op_loss"):
        out.append(f"⚠ 영업적자{period.replace(', YoY', '')}")
    elif g is not None and g <= -30:
        out.append(f"⚠ 영업이익 {g:.0f}%{period}")
    elif per is not None and per <= 0:
        out.append("⚠ 적자 (PER 음수)")
    return out


# ───────────────────────── 최종 ─────────────────────────
def total_scores(c: pd.DataFrame, weights: dict) -> pd.Series:
    cols = {"technical": "score_technical", "flow": "score_flow",
            "fundamental": "score_fundamental", "news": "score_news"}
    num = pd.Series(0.0, index=c.index)
    den = pd.Series(0.0, index=c.index)
    for k, col in cols.items():
        w = weights.get(k, 0)
        if col not in c or w <= 0:
            continue
        v = c[col]
        num += v.fillna(0) * w
        den += v.notna() * w   # 값이 없는 요소는 가중치에서 빼서 불이익 없게
    return (num / den.replace(0, np.nan)).round(1)
