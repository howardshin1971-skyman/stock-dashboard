"""보유 종목 점검 (비공개).

보유 내역은 GitHub Secret 'HOLDINGS' 에만 저장한다. 저장소가 공개이므로 파일로 두지 않는다.
결과도 공개 사이트(docs/)에는 쓰지 않고 텔레그램으로만 보낸다.

HOLDINGS 형식 (한 줄에 한 종목, 쉼표 구분, # 으로 시작하면 주석):
    종목코드,매수가,수량,매수일(선택, YYYY-MM-DD),종목명(선택)
    011200,24650,60,2026-12-08
    003490,32200,37
    NVDA,182.5,3,2026-12-01        ← 미국 종목은 티커, 가격은 달러
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import indicators as ind


def market_of(code: str) -> str:
    """6자리 숫자면 국장, 그 외(영문 티커)는 미장."""
    return "kr" if code.isdigit() and len(code) == 6 else "us"


def _fmt(v: float) -> str:
    return f"{v:,.2f}" if v < 1000 else f"{v:,.0f}"


def parse(text: str | None) -> list[dict]:
    out = []
    for line in (text or "").replace(";", "\n").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = [x.strip() for x in line.split(",")]
        if len(p) < 2 or not p[0]:
            continue
        code = p[0].zfill(6) if p[0].isdigit() else p[0].upper().replace(".", "-")
        try:
            buy = float(p[1].replace("원", "").replace("$", ""))
        except ValueError:
            continue
        qty = None
        if len(p) > 2 and p[2]:
            try:
                qty = float(p[2])
            except ValueError:
                qty = None
        date = p[3] if len(p) > 3 and p[3] else None
        name = p[4] if len(p) > 4 and p[4] else None
        out.append({"code": code, "buy": buy, "qty": qty, "date": date, "name": name})
    return out


def check(holdings: list[dict], px: dict[str, pd.DataFrame], names: dict[str, str],
          disc: dict[str, dict], rec_codes: set[str], fetch=None,
          ranks: dict[str, int] | None = None, exit_rank: int | None = None) -> list[dict]:
    """종목별 손익·손절선·경고 목록."""
    need = [h["code"] for h in holdings if h["code"] not in px]
    if need and fetch:
        try:
            px = {**px, **fetch(need)}
        except Exception:
            pass
    out = []
    for h in holdings:
        df = px.get(h["code"])
        r = {"code": h["code"], "name": h.get("name") or names.get(h["code"], h["code"]), "buy": h["buy"], "qty": h["qty"],
             "alerts": [], "ok": df is not None and len(df) > 30}
        if not r["ok"]:
            r["alerts"].append("❓ 가격 데이터를 못 가져옴 (종목코드 확인)")
            out.append(r)
            continue
        c = df["Close"]
        last = float(c.iloc[-1])
        a = float(ind.atr(df).iloc[-1])
        since = df
        if h["date"]:
            try:
                since = df[df.index >= pd.Timestamp(h["date"])]
            except (ValueError, TypeError):
                since = df
        if len(since) == 0:
            since = df.iloc[-1:]
        high = float(since["Close"].max())
        trail = high - 2 * a                      # 보유 후 최고 종가 - 2×ATR (추적 손절선)
        ma20 = float(c.rolling(20).mean().iloc[-1])
        r.update({
            "close": last, "change_pct": (last / float(c.iloc[-2]) - 1) * 100,
            "pnl_pct": (last / h["buy"] - 1) * 100,
            "pnl": None if h["qty"] is None else (last - h["buy"]) * h["qty"],
            "stop": trail, "stop_gap_pct": (trail / last - 1) * 100,
            "high_since": high, "ma20": ma20,
        })
        if last <= trail:
            r["alerts"].append(f"🔴 손절선 이탈 (기준 {_fmt(trail)})")
        elif (last / trail - 1) * 100 < 2:
            r["alerts"].append(f"🟠 손절선 2% 이내 접근 (기준 {_fmt(trail)})")
        if not np.isnan(ma20) and last < ma20:
            r["alerts"].append("🟠 20일선 아래")
        if high > 0 and (last / high - 1) * 100 <= -10:
            r["alerts"].append(f"🟠 보유 중 고점 대비 {(last / high - 1) * 100:.0f}%")
        for sig in disc.get(h["code"], {}).get("signals", []):
            if sig.startswith(("⛔", "⚠")):
                r["alerts"].append(sig.replace("추천 제외: ", ""))
        if h["code"] in rec_codes:
            r["alerts"].append("🟢 오늘도 추천 목록")
        elif ranks is not None and exit_rank:
            rk = ranks.get(h["code"])
            if rk is not None and rk <= exit_rank:
                r["alerts"].append(f"🟡 추천 밖이지만 {rk}위 — 버퍼 구간({exit_rank}위 이내), 보유 유지")
            elif rk is not None:
                r["alerts"].append(f"🔴 청산 신호: {exit_rank}위 밖 ({rk}위)")
            else:
                r["alerts"].append("🔴 청산 신호: 상세 분석 후보 밖으로 밀림")
        out.append(r)
    return out


def from_env() -> list[dict]:
    return parse(os.environ.get("HOLDINGS"))
