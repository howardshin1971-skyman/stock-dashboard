"""추천 성과 추적.

매 실행마다 그날의 추천 종목과 종가를 docs/data/picks.json 에 기록하고,
과거 추천 종목이 이후 5·20거래일 동안 얼마나 올랐는지(코스피 대비 포함) 집계해
docs/data/performance.json 으로 저장한다.

주의: 점수 규칙이 바뀐 날 이전의 기록도 함께 집계된다(규칙 변경일은 notes 로 남김).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = (5, 20)
KEEP_DAYS = 400  # 기록 보관 기간(일)


def _load(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


def record(path: Path, mkt: str, day: str, stocks: list[dict]) -> list[dict]:
    """오늘 추천 종목을 기록(같은 날 재실행 시 덮어씀). 전체 기록 반환."""
    data = _load(path)
    rows = [p for p in data.get(mkt, []) if p["date"] != day]
    for s in stocks:
        if s.get("recommended") and s["metrics"].get("close"):
            rows.append({"date": day, "code": s["code"], "name": s["name"], "rank": s["rank"],
                         "score": s["scores"].get("total"), "price": s["metrics"]["close"]})
    cutoff = (pd.Timestamp(day) - pd.Timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    rows = [p for p in rows if p["date"] >= cutoff]
    rows.sort(key=lambda p: (p["date"], p["rank"]))
    data[mkt] = rows
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return rows


def _fwd(series: pd.Series | None, day: str, price: float | None, n: int | None):
    """day 종가 대비 n거래일 뒤(None 이면 최신) 수익률(%)."""
    if series is None or len(series) == 0:
        return None
    s = series.dropna()
    pos = s.index.searchsorted(pd.Timestamp(day), side="right") - 1  # day 당일(또는 직전) 위치
    if pos < 0:
        return None
    base = price if price else float(s.iloc[pos])
    tgt = len(s) - 1 if n is None else pos + n
    if tgt >= len(s) or tgt <= pos:
        return None
    return (float(s.iloc[tgt]) / base - 1) * 100


def evaluate(rows: list[dict], px: dict[str, pd.DataFrame], bench: pd.Series | None, fetch=None) -> dict:
    """기록 → 종목별 수익률 + 요약 통계. fetch(codes) 로 px 에 없는 종목 가격 보충."""
    missing = sorted({p["code"] for p in rows if p["code"] not in px})
    if missing and fetch:
        try:
            px = {**px, **fetch(missing)}
        except Exception:
            pass
    out = []
    for p in rows:
        s = px.get(p["code"])
        close = s["Close"] if s is not None else None
        e = dict(p)
        e["ret_now"] = _fwd(close, p["date"], p["price"], None)
        e["bench_now"] = _fwd(bench, p["date"], None, None)
        for h in HORIZONS:
            e[f"ret_{h}"] = _fwd(close, p["date"], p["price"], h)
            e[f"bench_{h}"] = _fwd(bench, p["date"], None, h)
        out.append(e)

    summary = {}
    for h in HORIZONS:
        done = [e for e in out if e[f"ret_{h}"] is not None]
        if not done:
            summary[f"h{h}"] = {"n": 0}
            continue
        r = np.array([e[f"ret_{h}"] for e in done])
        b = np.array([e[f"bench_{h}"] if e[f"bench_{h}"] is not None else np.nan for e in done])
        ex = r - b
        summary[f"h{h}"] = {
            "n": len(done), "days": len({e["date"] for e in done}),
            "avg": round(float(r.mean()), 2), "median": round(float(np.median(r)), 2),
            "win_rate": round(float((r > 0).mean() * 100), 1),
            "bench_avg": None if np.isnan(b).all() else round(float(np.nanmean(b)), 2),
            "excess_avg": None if np.isnan(ex).all() else round(float(np.nanmean(ex)), 2),
            "beat_rate": None if np.isnan(ex).all() else round(float((ex[~np.isnan(ex)] > 0).mean() * 100), 1),
            "best": round(float(r.max()), 2), "worst": round(float(r.min()), 2),
        }

    by_date = []
    for d in sorted({e["date"] for e in out}):
        g = [e for e in out if e["date"] == d and e["ret_now"] is not None]
        if g:
            bn = g[0]["bench_now"]
            by_date.append({"date": d, "n": len(g),
                            "avg_now": round(float(np.mean([e["ret_now"] for e in g])), 2),
                            "bench_now": None if bn is None else round(bn, 2)})

    def rnd(e):
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e.items()}

    recent_days = sorted({e["date"] for e in out})[-15:]
    return {"summary": summary, "by_date": by_date[-60:],
            "picks": [rnd(e) for e in out if e["date"] in recent_days][::-1],
            "first_date": out[0]["date"] if out else None, "total_picks": len(out)}
