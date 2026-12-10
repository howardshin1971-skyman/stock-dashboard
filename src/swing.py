"""단기 스윙(며칠~2주 보유) 종목 선정.

중기 추천(추세추종)과 별도로, 1주~1개월 구간에서 관찰되는 '단기 반전'과 '변동성 수축 후 돌파'를 노린다.

셋업
  눌림목: 200일선 위(상승 추세) + 최근 며칠 하락으로 단기 과매도(RSI(2) 낮음)
  돌파  : 좁아진 박스권(변동성 수축) 끝에서 20일 신고가 + 거래량 증가
점수
  셋업 점수 55% + 추세 품질(상대강도) 20% + 단기 수급 25%
  과열(20일선 대비 +10% 초과, 5일 +15% 초과, RSI(14) 75 초과)은 감점
매매 계획 (종목별)
  손절 = 종가 − 1×ATR(14), 목표 = 종가 + 2×ATR(14), 기간 손절 = 10거래일
  목표 폭이 거래비용 대비 너무 작은 종목(기본 3% 미만)은 제외
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import indicators as ind

DEFAULTS = {
    "top_n": 10,            # 스윙 추천 수
    "candidates": 40,       # 수급까지 확인할 후보 수
    "stop_atr": 1.0,        # 손절 = 종가 - 1×ATR
    "target_atr": 2.0,      # 목표 = 종가 + 2×ATR
    "time_stop_days": 10,   # 기간 손절(거래일)
    "min_target_pct": 3.0,  # 목표 폭 최소(%) — 비용 대비 기대 움직임이 너무 작으면 제외
    "cost_pct": {"kr": 0.25, "us": 0.05},  # 왕복 비용 가정(%) — 국장: 거래세 0.20% + 수수료
}


def _cfg(cfg: dict) -> dict:
    c = {**DEFAULTS, **(cfg.get("swing") or {})}
    c["cost_pct"] = {**DEFAULTS["cost_pct"], **((cfg.get("swing") or {}).get("cost_pct") or {})}
    return c


def _clip(x, lo=0.0, hi=100.0):
    return float(max(lo, min(hi, x)))


def setup_metrics(df: pd.DataFrame) -> dict | None:
    """가격 데이터 → 단기 셋업 지표. 데이터가 부족하면 None."""
    if df is None or len(df) < 210:
        return None
    c, h, lo, v = df["Close"], df["High"], df["Low"], df["Volume"]
    last = float(c.iloc[-1])
    ma20, ma50, ma200 = (float(c.rolling(n).mean().iloc[-1]) for n in (20, 50, 200))
    atr = float(ind.atr(df).iloc[-1])
    rsi2 = float(ind.rsi(c, 2).iloc[-1])
    rsi14 = float(ind.rsi(c, 14).iloc[-1])
    ret5 = (last / float(c.iloc[-6]) - 1) * 100
    ret1 = (last / float(c.iloc[-2]) - 1) * 100
    down_days = 0
    for x in c.diff().iloc[::-1].iloc[:-1]:
        if x < 0:
            down_days += 1
        else:
            break
    prior_high20 = float(h.iloc[-21:-1].max())
    range20 = (float(h.iloc[-20:].max()) - float(lo.iloc[-20:].min())) / last
    range60 = (float(h.iloc[-60:].max()) - float(lo.iloc[-60:].min())) / last
    vol_ratio = float(v.iloc[-1] / v.iloc[-51:-1].mean()) if v.iloc[-51:-1].mean() > 0 else np.nan
    return {
        "close": last, "change_pct": ret1, "ret5": ret5, "atr": atr, "atr_pct": atr / last * 100,
        "ma20": ma20, "ma50": ma50, "ma200": ma200, "rsi2": rsi2, "rsi14": rsi14,
        "down_days": down_days, "from_ma20_pct": (last / ma20 - 1) * 100,
        "uptrend": bool(last > ma200 and ma50 > ma200),
        "breakout": bool(last > prior_high20), "squeeze": range20 / range60 if range60 > 0 else np.nan,
        "vol_ratio": vol_ratio,
    }


def setup_score(m: dict) -> tuple[float, list[str], list[str]]:
    """(셋업 점수 0~100, 셋업 종류, 근거 문장)."""
    setups, sig = [], []
    pull = 0.0
    if m["uptrend"] and m["rsi2"] <= 25:
        pull = 50 + (25 - m["rsi2"]) * 2          # RSI(2) 0 → 100점
        pull += min(m["down_days"], 4) * 2.5       # 연속 하락일 가점
        if m["close"] < m["ma20"]:
            pull += 5
        setups.append("눌림목")
        sig.append(f"상승 추세 속 눌림 (RSI(2) {m['rsi2']:.0f}, {m['down_days']}일 연속 하락)")
    brk = 0.0
    if m["uptrend"] and m["breakout"] and (m["vol_ratio"] or 0) >= 1.3:
        brk = 55 + min((m["vol_ratio"] - 1.3) * 20, 25)
        if m["squeeze"] is not None and not np.isnan(m["squeeze"]) and m["squeeze"] <= 0.6:
            brk += 20 * (0.6 - m["squeeze"]) / 0.6 + 10
            sig.append(f"변동성 수축 후 돌파 (20일 폭이 60일의 {m['squeeze'] * 100:.0f}%)")
        setups.append("돌파")
        sig.append(f"20일 신고가 돌파 + 거래량 {m['vol_ratio']:.1f}배")
    score = _clip(max(pull, brk))
    # 과열 감점
    if m["from_ma20_pct"] > 10:
        score -= 15
        sig.append(f"⚠ 20일선 대비 +{m['from_ma20_pct']:.0f}% (과열)")
    if m["ret5"] > 15:
        score -= 15
        sig.append(f"⚠ 5일간 +{m['ret5']:.0f}% 급등")
    if m["rsi14"] > 75:
        score -= 10
        sig.append(f"⚠ RSI(14) {m['rsi14']:.0f}")
    return _clip(score), setups, sig


def flow_score(f: dict | None, tv: float | None) -> tuple[float | None, list[str]]:
    """국장 단기 수급: 외국인·기관 5일 순매수(거래대금 대비) + 연속 매수일."""
    if not f or f.get("foreign_5d") is None or not tv:
        return None, []
    tot = (f.get("foreign_5d") or 0) + (f.get("inst_5d") or 0)
    rel = tot / (tv * 5)  # 5일 거래대금 대비 순매수 비중
    s = 50 + rel * 400    # ±12.5% → 0~100
    s += min(f.get("foreign_streak") or 0, 5) * 4 + min(f.get("inst_streak") or 0, 5) * 4
    sig = []
    if (f.get("foreign_5d") or 0) > 0 and (f.get("inst_5d") or 0) > 0:
        sig.append("외국인·기관 5일 동반 순매수")
    elif tot > 0:
        sig.append("최근 5일 순매수 우위")
    return _clip(s), sig


def us_flow_score(df: pd.DataFrame) -> tuple[float, list[str]]:
    """미장 단기 수급 대용: 최근 10일 상승일 거래량 / 하락일 거래량."""
    c, v = df["Close"].iloc[-11:], df["Volume"].iloc[-11:]
    up = c.diff().iloc[1:] > 0
    uv, dv = float(v.iloc[1:][up].sum()), float(v.iloc[1:][~up].sum())
    ratio = uv / dv if dv > 0 else 2.0
    sig = [f"최근 10일 상승일 거래량 우위 ({ratio:.1f}배)"] if ratio >= 1.3 else []
    return _clip(50 + (ratio - 1) * 50), sig


def business_days_ahead(day: pd.Timestamp, n: int) -> str:
    return (day + pd.offsets.BDay(n)).strftime("%Y-%m-%d")


def build(mkt: str, px: dict[str, pd.DataFrame], allc: pd.DataFrame, names: dict, boards: dict,
          sectors: dict, flows: dict, col, cfg: dict, day: str) -> dict:
    """스윙 후보 → 점수 → 상위 top_n + 매매 계획."""
    c = _cfg(cfg)
    rows = []
    for code in allc.index:
        m = setup_metrics(px.get(code))
        if m is None:
            continue
        s, setups, sig = setup_score(m)
        if not setups or s <= 0:
            continue
        target_pct = c["target_atr"] * m["atr_pct"]
        if target_pct < c["min_target_pct"]:
            continue
        m.update({"code": code, "setup_score": s, "setups": setups, "setup_signals": sig,
                  "rs_rank": float(allc.loc[code, "rs_rank"]) if "rs_rank" in allc else 50.0,
                  "tv": float(allc.loc[code, "trading_value_20d"] or 0)})
        rows.append(m)
    rows.sort(key=lambda r: r["setup_score"] * .7 + r["rs_rank"] * .3, reverse=True)
    rows = rows[:c["candidates"]]

    # 단기 수급: 국장은 이미 받은 값 재사용, 없으면 추가 조회
    for r in rows:
        if mkt == "kr":
            f = flows.get(r["code"])
            if f is None and hasattr(col, "flows"):
                try:
                    f = col.flows(r["code"])
                except Exception:
                    f = None
            fs, fsig = flow_score(f, r["tv"])
        else:
            fs, fsig = us_flow_score(px[r["code"]])
        r["flow_score"], r["flow_signals"] = fs, fsig
        parts = [(r["setup_score"], .55), (r["rs_rank"], .20)] + ([(fs, .25)] if fs is not None else [])
        r["score"] = round(sum(a * w for a, w in parts) / sum(w for _, w in parts), 1)

    rows.sort(key=lambda r: r["score"], reverse=True)
    today = pd.Timestamp(day)
    out = []
    for rank, r in enumerate(rows[:c["top_n"]], 1):
        close, atr = r["close"], r["atr"]
        stop, target = close - c["stop_atr"] * atr, close + c["target_atr"] * atr
        df = px[r["code"]]
        out.append({
            "rank": rank, "code": r["code"], "name": names.get(r["code"], r["code"]),
            "board": boards.get(r["code"]), "sector": sectors.get(r["code"]),
            "score": r["score"], "setups": r["setups"],
            "scores": {"setup": round(r["setup_score"], 1), "trend": round(r["rs_rank"], 1),
                       "flow": None if r["flow_score"] is None else round(r["flow_score"], 1)},
            "signals": r["setup_signals"] + r["flow_signals"],
            "metrics": {k: (None if (isinstance(r[k], float) and np.isnan(r[k])) else round(float(r[k]), 4))
                        for k in ("close", "change_pct", "ret5", "atr_pct", "rsi2", "rsi14",
                                  "from_ma20_pct", "vol_ratio")},
            "plan": {
                "entry_max": round(close + 0.5 * atr, 4),     # 이 가격 위로는 추격하지 않음
                "stop": round(stop, 4), "stop_pct": round((stop / close - 1) * 100, 2),
                "target": round(target, 4), "target_pct": round((target / close - 1) * 100, 2),
                "time_stop": business_days_ahead(today, c["time_stop_days"]),
                "rr": round(c["target_atr"] / c["stop_atr"], 2),
            },
            "prices": [[d.strftime("%Y-%m-%d"), round(float(x), 4)] for d, x in df["Close"].iloc[-60:].items()],
        })
    return {"rules": {k: c[k] for k in ("stop_atr", "target_atr", "time_stop_days", "min_target_pct")}
            | {"cost_pct": c["cost_pct"][mkt]},
            "screened": len(rows), "stocks": out}


# ───────────────────────── 스윙 성과 (매매 계획대로 했을 때) ─────────────────────────
def record(path: Path, mkt: str, day: str, swing: dict, keep: int = 400) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = f"{mkt}_swing"
    rows = [p for p in data.get(key, []) if p["date"] != day]
    for s in swing["stocks"]:
        rows.append({"date": day, "code": s["code"], "name": s["name"], "rank": s["rank"], "score": s["score"],
                     "setups": s["setups"], "price": s["metrics"]["close"],
                     "stop": s["plan"]["stop"], "target": s["plan"]["target"],
                     "entry_max": s["plan"]["entry_max"]})
    cutoff = (pd.Timestamp(day) - pd.Timedelta(days=keep)).strftime("%Y-%m-%d")
    rows = sorted([p for p in rows if p["date"] >= cutoff], key=lambda p: (p["date"], p["rank"]))
    data[key] = rows
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return rows


def simulate(p: dict, df: pd.DataFrame | None, max_days: int, cost: float) -> dict:
    """추천 다음 날 시가에 매수 → 손절/목표/기간 손절 중 먼저 오는 것으로 청산.
    다음 날 시가가 손절선 아래이거나 추격 상한(entry_max) 위면 매수하지 않은 것(미진입)으로 본다.
    같은 날 손절·목표가 모두 닿으면 보수적으로 손절로 본다. 비용(%)은 왕복으로 차감."""
    e = {"status": "대기", "ret": None, "days": 0, "exit": None}
    if df is None:
        return e
    after = df[df.index > pd.Timestamp(p["date"])]
    if len(after) == 0:
        return e
    entry = float(after["Open"].iloc[0]) or float(after["Close"].iloc[0])
    stop, target = p["stop"], p["target"]
    if entry <= stop or (p.get("entry_max") and entry > p["entry_max"]):
        return {**e, "status": "미진입", "entry": entry}
    e["entry"] = entry
    for i, (d, row) in enumerate(after.iterrows(), 1):
        lo, hi, op = float(row["Low"]), float(row["High"]), float(row["Open"])
        if i > 1 and op <= stop:           # 갭 하락으로 손절선 아래에서 시작
            return {**e, "status": "손절", "ret": (op / entry - 1) * 100 - cost, "days": i, "exit": d.strftime("%Y-%m-%d")}
        if lo <= stop:
            return {**e, "status": "손절", "ret": (stop / entry - 1) * 100 - cost, "days": i, "exit": d.strftime("%Y-%m-%d")}
        if hi >= target:
            px_ = max(target, op) if i > 1 else target
            return {**e, "status": "목표", "ret": (px_ / entry - 1) * 100 - cost, "days": i, "exit": d.strftime("%Y-%m-%d")}
        if i >= max_days:
            return {**e, "status": "기간", "ret": (float(row["Close"]) / entry - 1) * 100 - cost, "days": i,
                    "exit": d.strftime("%Y-%m-%d")}
    last = float(after["Close"].iloc[-1])
    return {**e, "status": "보유중", "ret": (last / entry - 1) * 100, "days": len(after)}


def evaluate(rows: list[dict], px: dict[str, pd.DataFrame], rules: dict, fetch=None) -> dict:
    missing = sorted({p["code"] for p in rows if p["code"] not in px})
    if missing and fetch:
        try:
            px = {**px, **fetch(missing)}
        except Exception:
            pass
    out = []
    for p in rows:
        res = simulate(p, px.get(p["code"]), rules["time_stop_days"], rules["cost_pct"])
        out.append({**p, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()}})
    closed = [e for e in out if e["status"] in ("손절", "목표", "기간")]
    summ = {"n_closed": len(closed), "n_open": sum(1 for e in out if e["status"] == "보유중"),
            "n_skipped": sum(1 for e in out if e["status"] == "미진입")}
    if closed:
        r = np.array([e["ret"] for e in closed])
        wins, losses = r[r > 0], r[r <= 0]
        summ.update({
            "avg": round(float(r.mean()), 2), "win_rate": round(float((r > 0).mean() * 100), 1),
            "avg_win": round(float(wins.mean()), 2) if len(wins) else None,
            "avg_loss": round(float(losses.mean()), 2) if len(losses) else None,
            "target_rate": round(sum(e["status"] == "목표" for e in closed) / len(closed) * 100, 1),
            "stop_rate": round(sum(e["status"] == "손절" for e in closed) / len(closed) * 100, 1),
            "avg_days": round(float(np.mean([e["days"] for e in closed])), 1),
        })
        for s in ("눌림목", "돌파"):
            g = [e["ret"] for e in closed if s in (e.get("setups") or [])]
            if g:
                summ[f"avg_{s}"] = round(float(np.mean(g)), 2)
                summ[f"n_{s}"] = len(g)
    recent_days = sorted({e["date"] for e in out})[-15:]
    return {"summary": summ, "trades": [e for e in out if e["date"] in recent_days][::-1],
            "first_date": out[0]["date"] if out else None, "total": len(out),
            "rules": rules}
