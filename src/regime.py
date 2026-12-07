"""시장 체제(Regime) 감지.

코스피·코스닥 지수의 추세와, 분석 종목 중 200일선 위에 있는 비율(시장 폭, breadth)을 합쳐
'상승장 / 중립 / 하락장' 을 판정한다. 판정 결과에 따라 추천 종목 수를 조절한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def index_state(name: str, df: pd.DataFrame | None) -> dict | None:
    if df is None or len(df) < 210:
        return None
    c = df["Close"].astype(float)
    last = c.iloc[-1]
    ma50, ma200 = c.rolling(50).mean(), c.rolling(200).mean()
    slope200 = (ma200.iloc[-1] / ma200.iloc[-21] - 1) * 100  # 200일선 20일 기울기(%)
    pts = 0
    pts += 1 if last > ma200.iloc[-1] else -1
    pts += 1 if ma50.iloc[-1] > ma200.iloc[-1] else -1
    pts += 1 if slope200 > 0 else -1
    return {
        "name": name,
        "close": round(float(last), 2),
        "change_pct": round(float((last / c.iloc[-2] - 1) * 100), 2),
        "ret_1m": round(float((last / c.iloc[-22] - 1) * 100), 2),
        "from_ma200_pct": round(float((last / ma200.iloc[-1] - 1) * 100), 2),
        "above_ma200": bool(last > ma200.iloc[-1]),
        "golden": bool(ma50.iloc[-1] > ma200.iloc[-1]),
        "ma200_slope": round(float(slope200), 2),
        "points": pts,  # -3 ~ +3
        "prices": [[d.strftime("%Y-%m-%d"), round(float(v), 2),
                    None if np.isnan(ma200[d]) else round(float(ma200[d]), 2)]
                   for d, v in c.iloc[-130:].items()],
    }


def detect(indices: dict[str, pd.DataFrame | None], breadth: float | None, cfg: dict) -> dict:
    """indices: {"코스피": df, "코스닥": df}, breadth: 0~100 (200일선 위 종목 비율)."""
    states = [s for s in (index_state(k, v) for k, v in indices.items()) if s]
    score = 0.0
    reasons = []
    if states:
        score += sum(s["points"] for s in states) / len(states)  # -3 ~ +3
        for s in states:
            pos = "위" if s["above_ma200"] else "아래"
            reasons.append(f"{s['name']} 200일선 {pos} ({s['from_ma200_pct']:+.1f}%)")
            if s["golden"]:
                reasons.append(f"{s['name']} 50일선 > 200일선")
    if breadth is not None:
        b = 1 if breadth >= 60 else -1 if breadth <= 40 else 0
        score += b
        reasons.append(f"200일선 위 종목 비율 {breadth:.0f}%")

    if score >= 2:
        state, label = "bull", "상승장"
        desc = "추세가 살아 있어 기술적 돌파 신호의 신뢰도가 높은 구간입니다."
    elif score <= -2:
        state, label = "bear", "하락장"
        desc = "지수가 장기 추세 아래에 있습니다. 추천 수를 줄였고, 신규 진입은 보수적으로 보세요."
    else:
        state, label = "neutral", "중립"
        desc = "방향성이 뚜렷하지 않은 구간입니다. 종목별 리스크를 함께 확인하세요."

    top_n = cfg.get("top_n", {}).get(state)
    return {
        "state": state, "label": label, "score": round(score, 2), "description": desc,
        "reasons": reasons, "breadth": None if breadth is None else round(breadth, 1),
        "top_n": top_n, "indices": states,
    }
