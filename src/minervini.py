"""미너비니 모드: 트렌드 템플릿(필수 필터) → VCP·피벗 → 상태 판정 → 매수 수량.

기존 종합 점수와 독립적으로 동작한다. 점수를 합산하지 않고, 조건을 하나라도 어기면 탈락시킨다.

순서
  1) 트렌드 템플릿 8개 조건을 모두 통과한 종목만 남긴다.
  2) 실제 스윙 고점·저점을 이어 조정 폭을 재고, 폭이 줄어드는 VCP 와 피벗(마지막 수축의 고점)을 찾는다.
  3) 피벗과 현재가의 관계로 상태를 정한다: 매수 가능 / 돌파 대기 / 추격 금지 / 관찰
  4) 손절폭(최대 10%)과 거래당 위험으로 투자 비중을 거꾸로 계산한다.

수치 기준은 저서 해설 자료를 따르되, '수축 비율·추격 한도·돌파 거래량·시장별 위험 배수' 는
책에 하나의 정답이 있는 값이 아니라 이 구현의 선택이다. 모두 config.yaml 의 minervini 에서 바꿀 수 있다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULTS = {
    # 트렌드 템플릿
    "rs_min": 70,               # 상대강도 백분위 하한
    "low52_min_pct": 30,        # 52주 저점 대비 최소 상승률(%)
    "high52_max_pct": 25,       # 52주 고점 대비 최대 하락률(%)
    "ma200_up_days": 21,        # 200일선 상승 확인 기간(거래일)
    # VCP
    "base_max_days": 130,       # 베이스를 찾는 최대 기간
    "base_min_days": 15,        # 베이스 최소 길이
    "swing_min_pct": 3.0,       # 스윙으로 인정할 최소 되돌림(%)
    "shrink": 0.8,              # 다음 조정 폭 ≤ 직전 조정 폭 × shrink
    "contractions_min": 2,
    "contractions_max": 6,
    "first_depth_max": 35,      # 첫 조정 최대 깊이(%)
    "last_depth_max": 10,       # 마지막 수축 최대 깊이(%)
    # 매수
    "breakout_volume": 1.4,     # 돌파일 거래량 ÷ 직전 50일 평균
    "breakout_max_days": 5,     # 돌파 후 며칠까지 매수 구간으로 볼지
    "chase_max_pct": 5,         # 피벗 대비 이 이상 오르면 추격 금지
    # 위험관리
    "stop_max_pct": 10,         # 손절폭 상한
    "risk_per_trade_pct": 1.25, # 거래당 위험(자본 대비 %)
    "position_max_pct": 25,     # 한 종목 최대 비중
    "regime_risk": {"bull": 1.0, "neutral": 0.5, "bear": 0.25},  # 시장 체제별 위험 배수
    "watch_top": 20,            # '관찰' 종목 표시 수
}

BUY, WAIT, CHASE, WATCH = "매수 가능", "돌파 대기", "추격 금지", "관찰"
ORDER = {BUY: 0, WAIT: 1, CHASE: 2, WATCH: 3}

CONDITIONS = [
    ("ma_long", "주가 > 150일선·200일선"),
    ("ma150_200", "150일선 > 200일선"),
    ("ma200_up", "200일선 1개월 이상 상승"),
    ("ma50_top", "50일선 > 150일선·200일선"),
    ("above_ma50", "주가 > 50일선"),
    ("low52", "52주 저점 대비 충분히 상승"),
    ("high52", "52주 고점 근처"),
    ("rs", "상대강도 상위"),
]


def settings(cfg: dict | None) -> dict:
    user = (cfg or {}).get("minervini") or {}
    c = {**DEFAULTS, **user}
    c["regime_risk"] = {**DEFAULTS["regime_risk"], **(user.get("regime_risk") or {})}
    return c


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """종가 결측 제거. 거래정지일처럼 고가·저가가 0 이거나 비어 있으면 종가로 채운다."""
    d = df.dropna(subset=["Close"]).copy()
    for k in ("High", "Low"):
        d[k] = d[k].where(d[k] > 0, d["Close"])
    d["High"] = d[["High", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Close"]].min(axis=1)
    d["Volume"] = d["Volume"].fillna(0)
    return d


# ───────────────────────── 1) 트렌드 템플릿 ─────────────────────────
def rs_ranks(px: dict[str, pd.DataFrame]) -> pd.Series:
    """상대강도 백분위(0~100): 3·6·9·12개월 수익률을 2:1:1:1 로 가중해 분석 종목 안에서 순위를 매긴다.

    IBD RS 등급의 근사치다. 비교 대상이 지수 구성종목뿐이라 전 종목 기준보다 엄격한 편이다.
    """
    w = {63: .4, 126: .2, 189: .2, 252: .2}
    raw = {}
    for code, df in px.items():
        c = df["Close"].dropna()
        parts = [(c.iloc[-1] / c.iloc[-n - 1] - 1, k) for n, k in w.items() if len(c) > n]
        if parts:
            raw[code] = sum(a * k for a, k in parts) / sum(k for _, k in parts)
    return pd.Series(raw, dtype=float).rank(pct=True) * 100


def trend_template(df: pd.DataFrame, rs: float | None, c: dict) -> dict | None:
    """8개 조건의 통과 여부. 200일선 기울기를 잴 데이터가 없으면 None."""
    n = c["ma200_up_days"]
    if len(df) < 200 + n:
        return None
    close = df["Close"]
    last = float(close.iloc[-1])
    ma50, ma150 = (float(close.iloc[-k:].mean()) for k in (50, 150))
    s200 = close.rolling(200).mean()
    ma200, ma200_prev = float(s200.iloc[-1]), float(s200.iloc[-1 - n])
    hi, lo = float(df["High"].iloc[-252:].max()), float(df["Low"].iloc[-252:].min())
    from_hi, from_lo = (last / hi - 1) * 100, (last / lo - 1) * 100
    checks = {
        "ma_long": last > ma150 and last > ma200,
        "ma150_200": ma150 > ma200,
        "ma200_up": ma200 > ma200_prev,
        "ma50_top": ma50 > ma150 and ma50 > ma200,
        "above_ma50": last > ma50,
        "low52": from_lo >= c["low52_min_pct"],
        "high52": from_hi >= -c["high52_max_pct"],
        "rs": rs is not None and not np.isnan(rs) and rs >= c["rs_min"],
    }
    checks = {k: bool(v) for k, v in checks.items()}
    return {
        "checks": checks, "n_pass": sum(checks.values()), "passed": all(checks.values()),
        "close": last, "ma50": ma50, "ma150": ma150, "ma200": ma200,
        "ma200_slope_pct": (ma200 / ma200_prev - 1) * 100,
        "from_high52_pct": from_hi, "from_low52_pct": from_lo,
        "rs": None if rs is None or np.isnan(rs) else float(rs),
    }


# ───────────────────────── 2) VCP ─────────────────────────
def swings(high: np.ndarray, low: np.ndarray, th: float) -> list[tuple[str, int, float]]:
    """되돌림이 th 이상일 때만 방향을 바꾸는 지그재그. [("H"|"L", 위치, 가격)] — 마지막 점은 진행 중."""
    out: list[tuple[str, int, float]] = []
    hi_i = lo_i = 0
    d = 0  # 0=미정, 1=상승 중, -1=하락 중
    for i in range(1, len(high)):
        if d >= 0 and high[i] > high[hi_i]:
            hi_i = i
        elif d >= 0 and low[i] <= high[hi_i] * (1 - th):
            out.append(("H", hi_i, float(high[hi_i])))
            d, lo_i = -1, i
            continue
        if d <= 0 and low[i] < low[lo_i]:
            lo_i = i
        elif d <= 0 and high[i] >= low[lo_i] * (1 + th):
            out.append(("L", lo_i, float(low[lo_i])))
            d, hi_i = 1, i
    if d == 1:
        out.append(("H", hi_i, float(high[hi_i])))
    elif d == -1:
        out.append(("L", lo_i, float(low[lo_i])))
    return out


def _box(h_i, h, l_i, lo):
    return {"h_i": h_i, "h": h, "l_i": l_i, "l": lo, "depth": (1 - lo / h) * 100}


def find_vcp(df: pd.DataFrame, c: dict) -> dict:
    """가장 최근 조정에서 과거로 거슬러 올라가며 '점점 깊어지는' 조정을 이어 붙인다.

    폭이 비슷한 이웃 조정은 하나의 수축으로 합친다. 반환 dict 의 valid 가 True 면 VCP.
    """
    w = df.iloc[-c["base_max_days"]:]
    off = len(df) - len(w)
    h, lo = w["High"].to_numpy(float), w["Low"].to_numpy(float)
    close = w["Close"].to_numpy(float)
    sw = swings(h, lo, c["swing_min_pct"] / 100)
    legs = [_box(a[1], a[2], b[1], b[2]) for a, b in zip(sw, sw[1:]) if a[0] == "H" and b[0] == "L"]
    none = {"valid": False, "reason": "조정 구간이 없음", "depths": []}
    if not legs:
        return none

    seq = [legs[-1]]
    for p in reversed(legs[:-1]):
        f = seq[0]
        if p["h"] < seq[-1]["h"] * 0.9 or p["depth"] > c["first_depth_max"]:
            break  # 베이스 이전의 상승 구간이거나 지나치게 깊은 조정
        if p["depth"] * c["shrink"] >= f["depth"]:
            if len(seq) == c["contractions_max"]:
                break
            seq.insert(0, p)
        else:  # 폭이 비슷하거나 더 얕은 이웃 → 같은 수축으로 합침
            top = p if p["h"] >= f["h"] else f
            bot = p if p["l"] <= f["l"] else f
            if bot["l_i"] < top["h_i"]:
                break  # 저점이 고점보다 먼저 = 조정이 아니라 상승 구간 → 베이스는 그 뒤부터
            m = _box(top["h_i"], top["h"], bot["l_i"], bot["l"])
            m["start"] = p["h_i"]
            if m["depth"] > c["first_depth_max"]:
                break
            seq[0] = m
    last, first = seq[-1], seq[0]
    depths = [round(x["depth"], 1) for x in seq]
    pivot, base_low = last["h"], last["l"]
    start = first.get("start", first["h_i"])

    # 돌파일: 마지막 수축의 고점·저점 이후 종가가 처음 피벗을 넘은 날
    after = max(last["l_i"], last["h_i"]) + 1
    brk = next((i for i in range(after, len(close)) if close[i] > pivot), None)
    end = brk if brk is not None else len(close)
    vol = df["Volume"].to_numpy(float)
    g_end, g_h = off + end, off + last.get("start", last["h_i"])
    avg50 = vol[max(0, g_end - 50):g_end].mean() if g_end else 0
    dry = vol[g_h:g_end].mean() / avg50 if avg50 > 0 and g_end > g_h else np.nan

    reason = None
    if len(seq) < c["contractions_min"]:
        reason = "폭이 줄어드는 조정이 2회 미만"
    elif any(b["depth"] > a["depth"] * c["shrink"] + 1e-9 for a, b in zip(seq, seq[1:])):
        reason = "조정 폭이 줄지 않음"
    elif last["depth"] > c["last_depth_max"]:
        reason = f"마지막 조정이 {last['depth']:.0f}%로 아직 넓음"
    elif base_low <= first["l"]:
        reason = "저점이 높아지지 않음"
    elif pivot < max(x["h"] for x in seq) * 0.9:
        reason = "고점이 낮아짐"
    elif end - start < c["base_min_days"]:
        reason = "베이스 기간이 짧음"
    elif not dry < 1:
        reason = "거래량이 줄지 않음"
    dates = w.index
    return {
        "valid": reason is None, "reason": reason, "depths": depths,
        "pivot": pivot, "low": base_low, "base_days": int(end - start),
        "volume_dry": None if np.isnan(dry) else float(dry),
        "breakout_date": None if brk is None else dates[brk],
        "breakout_age": None if brk is None else len(close) - 1 - brk,
        "breakout_volume": None if brk is None or avg50 <= 0 else float(vol[off + brk] / avg50),
        "points": [[dates[x["h_i"]], x["h"], dates[x["l_i"]], x["l"]] for x in seq],
    }


# ───────────────────────── 3) 상태 · 4) 비중 ─────────────────────────
def plan(entry: float, stop: float, risk_pct: float, c: dict) -> dict:
    """투자 비중(%) = 거래당 위험 ÷ 손절폭, 단 종목당 최대 비중으로 제한."""
    width = (1 - stop / entry) * 100
    weight = min(risk_pct / width * 100, c["position_max_pct"])
    return {"entry": entry, "stop": stop, "stop_pct": -width, "weight_pct": weight,
            "account_risk_pct": weight * width / 100, "target_2r": entry + 2 * (entry - stop)}


def classify(close: float, v: dict, risk_pct: float, c: dict) -> tuple[str, str, dict | None]:
    """(상태, 이유, 매매 계획)."""
    if not v["valid"]:
        return WATCH, v["reason"], None
    pivot, stop = v["pivot"], v["low"] * 0.995   # 마지막 수축 저점 바로 아래
    ext = (close / pivot - 1) * 100
    if ext <= 0:
        p = plan(pivot, stop, risk_pct, c)
        if -p["stop_pct"] > c["stop_max_pct"]:
            return WATCH, f"손절폭이 {-p['stop_pct']:.1f}%로 상한 {c['stop_max_pct']}% 초과", None
        note = "돌파 후 피벗 아래로 되밀림" if v["breakout_date"] is not None else f"피벗까지 {-ext:.1f}% 남음"
        return WAIT, note, p
    p = plan(close, stop, risk_pct, c)
    if ext > c["chase_max_pct"]:
        return CHASE, f"피벗보다 {ext:.1f}% 높음", None
    if v["breakout_age"] is None or v["breakout_age"] > c["breakout_max_days"]:
        return CHASE, f"돌파 후 {v['breakout_age']}거래일이 지나 매수 구간이 끝남", None
    if -p["stop_pct"] > c["stop_max_pct"]:
        return CHASE, f"지금 사면 손절폭이 {-p['stop_pct']:.1f}%로 상한 {c['stop_max_pct']}% 초과", None
    bv = v["breakout_volume"] or 0
    if bv < c["breakout_volume"]:
        return WAIT, f"피벗은 넘었지만 거래량 부족 (평소의 {bv:.1f}배)", p
    return BUY, f"거래량 {bv:.1f}배로 피벗 돌파", p


def analyze(df: pd.DataFrame, rs: float | None, risk_pct: float, c: dict) -> dict | None:
    d = tidy(df)
    t = trend_template(d, rs, c)
    if t is None or not t["passed"]:
        return None if t is None else {"template": t}
    v = find_vcp(d, c)
    status, note, p = classify(t["close"], v, risk_pct, c)
    return {"template": t, "vcp": v, "status": status, "note": note, "plan": p, "df": d}


def _day(x) -> str | None:
    return None if x is None else x.strftime("%Y-%m-%d")


def build(px: dict[str, pd.DataFrame], codes, names: dict, boards: dict, sectors: dict,
          regime: dict | None, cfg: dict, fundamentals: dict | None = None, disclosures=None) -> dict:
    """px: 가격, codes: 유동성 필터를 통과한 종목. disclosures(codes) → {code: {"exclude", "signals"}}."""
    c = settings(cfg)
    state = (regime or {}).get("state") or "neutral"
    mult = float(c["regime_risk"].get(state, 1.0))
    risk_pct = c["risk_per_trade_pct"] * mult
    px = {k: px[k] for k in codes if k in px}
    rs = rs_ranks(px)

    fail = {k: 0 for k, _ in CONDITIONS}
    results, flags, short = {}, {}, 0
    for code, df in px.items():
        r = analyze(df, rs.get(code), risk_pct, c)
        if r is None:
            short += 1
            continue
        flags[code] = {"passed": r["template"]["passed"], "n_pass": r["template"]["n_pass"],
                       "failed": [lab for k, lab in CONDITIONS if not r["template"]["checks"][k]],
                       "status": r.get("status")}
        for k, ok in r["template"]["checks"].items():
            fail[k] += not ok
        if r["template"]["passed"]:
            results[code] = r

    rank = sorted(results, key=lambda k: (ORDER[results[k]["status"]], -results[k]["template"]["rs"]))
    shown = [k for k in rank if results[k]["status"] != WATCH]
    shown += [k for k in rank if results[k]["status"] == WATCH][:c["watch_top"]]

    disc = {}
    if disclosures and shown:
        disc = disclosures(shown) or {}
    out = []
    for code in shown:
        r = results[code]
        t, v, d = r["template"], r["vcp"], r["df"]
        status, note, p = r["status"], r["note"], r["plan"]
        dc = disc.get(code, {})
        if dc.get("exclude"):
            status, note, p = WATCH, "공시 위험으로 매수 대상에서 제외", None
            flags[code]["status"] = WATCH
        tail = d["Close"].iloc[-130:]
        ma50 = d["Close"].rolling(50).mean()
        out.append({
            "code": code, "name": names.get(code, code), "board": boards.get(code),
            "sector": sectors.get(code) if isinstance(sectors.get(code), str) else None,
            "status": status, "note": note, "excluded": bool(dc.get("exclude")),
            "disclosures": dc.get("signals", []),
            "close": t["close"], "change_pct": (d["Close"].iloc[-1] / d["Close"].iloc[-2] - 1) * 100,
            "rs": t["rs"], "from_high52_pct": t["from_high52_pct"], "from_low52_pct": t["from_low52_pct"],
            "ma50": t["ma50"], "ma150": t["ma150"], "ma200": t["ma200"], "ma200_slope_pct": t["ma200_slope_pct"],
            "vcp": {"valid": v["valid"], "depths": v["depths"], "base_days": v.get("base_days"),
                    "volume_dry": v.get("volume_dry"), "pivot": v.get("pivot") if v["valid"] else None,
                    "breakout_date": _day(v.get("breakout_date")) if v["valid"] else None,
                    "breakout_volume": v.get("breakout_volume") if v["valid"] else None,
                    "points": [[_day(a), b, _day(e), f] for a, b, e, f in v.get("points", [])] if v["valid"] else []},
            "plan": p, "fundamentals": (fundamentals or {}).get(code),
            "prices": [[i.strftime("%Y-%m-%d"), float(x), None if np.isnan(ma50[i]) else float(ma50[i])]
                       for i, x in tail.items()],
        })
    out.sort(key=lambda s: (ORDER[s["status"]], -s["rs"]))
    count = lambda s: sum(f["status"] == s for f in flags.values())  # noqa: E731
    return {
        "summary": {"analyzed": len(px), "short_history": short, "template": len(results),
                    "vcp": sum(r["vcp"]["valid"] for r in results.values()),
                    "buy": count(BUY), "wait": count(WAIT), "chase": count(CHASE), "watch": count(WATCH)},
        "conditions": [{"key": k, "label": lab, "failed": fail[k]} for k, lab in CONDITIONS],
        "regime": {k: (regime or {}).get(k) for k in ("state", "label")},
        "rules": {**{k: x for k, x in c.items() if k != "regime_risk"},
                  "regime_multiplier": mult, "risk_applied_pct": risk_pct},
        "stocks": out, "flags": flags,
    }
