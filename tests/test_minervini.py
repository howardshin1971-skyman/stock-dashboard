"""미너비니 모드 검증. 실행: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import minervini as mv  # noqa: E402

C = mv.settings({})
UP = [(0, 50), (200, 100)]                       # 200일 상승 후 고점 100
VCP = [(212, 75), (226, 98), (234, 86.2), (242, 97.5), (246, 91.7), (250, 96.5)]  # 25 → 12 → 6%


def make(points, last_vol=None, dry=True):
    n = points[-1][0] + 1
    c = np.interp(np.arange(n), *zip(*points))
    v = np.full(n, 1e6)
    if dry:
        v[200:] = np.linspace(1e6, 4e5, n - 200) if n > 200 else 1e6
    if last_vol:
        v[-1] = last_vol
    return pd.DataFrame({"Open": c, "High": c * 1.002, "Low": c * .998, "Close": c, "Volume": v},
                        index=pd.bdate_range("2025-01-01", periods=n))


def run(points, rs=90, **kw):
    return mv.analyze(make(points, **kw), rs, 1.25, C)


def test_textbook_vcp_waits_below_pivot():
    r = run(UP + VCP)
    assert r["vcp"]["valid"], r["vcp"]
    assert r["vcp"]["depths"] == pytest.approx([25.3, 12.4, 6.3], abs=.2)
    assert r["vcp"]["pivot"] == pytest.approx(97.5 * 1.002)
    assert r["status"] == mv.WAIT


def test_breakout_needs_volume():
    assert run(UP + VCP + [(251, 99)], last_vol=2e6)["status"] == mv.BUY
    r = run(UP + VCP + [(251, 99)], last_vol=5e5)
    assert r["status"] == mv.WAIT and "거래량 부족" in r["note"]


def test_extended_price_is_not_chased():
    r = run(UP + VCP + [(251, 106)], last_vol=3e6)
    assert r["status"] == mv.CHASE and r["plan"] is None


def test_old_breakout_is_not_buyable():
    r = run(UP + VCP + [(251, 98.5), (260, 99.5)])
    assert r["status"] == mv.CHASE and "매수 구간이 끝남" in r["note"]


@pytest.mark.parametrize("pts", [
    [(0, 150), (180, 100), (200, 72), (220, 62), (240, 58)],                # 속도만 줄며 계속 하락
    [(0, 50), (160, 60), (180, 85), (200, 100), (220, 108)],                # 조정 없는 상승
    UP + [(210, 92), (220, 99), (232, 80), (245, 95)],                      # 조정이 점점 깊어짐
    UP + [(212, 75), (226, 98), (240, 82), (250, 95)],                      # 마지막 조정이 넓음
])
def test_not_vcp(pts):
    assert not mv.find_vcp(make(pts), C)["valid"]


def test_advance_is_not_a_contraction():
    """저점이 고점보다 먼저 나온 상승 구간을 '깊은 조정'으로 합치면 안 된다."""
    v = mv.find_vcp(make(UP + [(206, 96), (222, 108), (228, 103.5), (240, 108.5), (244, 105.2), (248, 108)]), C)
    assert all(high_day < low_day for high_day, _, low_day, _ in v["points"]), v
    assert v["depths"][0] < 6, v   # 96 → 108 상승을 11% 조정으로 세지 않음


def test_volume_must_dry_up():
    df = make(UP + VCP, dry=False)
    df.iloc[242:, df.columns.get_loc("Volume")] = 3e6
    v = mv.find_vcp(df, C)
    assert not v["valid"] and "거래량" in v["reason"]


def test_template_is_a_gate():
    df = make(UP + VCP)
    assert mv.trend_template(df, 90, C)["passed"]
    t = mv.trend_template(df, 69, C)
    assert not t["passed"] and t["n_pass"] == 7
    assert "vcp" not in mv.analyze(df, 69, 1.25, C)          # 탈락하면 뒤 단계로 가지 않음
    assert mv.trend_template(df.iloc[-150:], 90, C) is None   # 데이터 부족
    far = make([(0, 50), (200, 100), (250, 70)])
    assert not mv.trend_template(far, 90, C)["checks"]["high52"]


def test_position_size():
    p = mv.plan(100, 93, 1.25, C)
    assert p["weight_pct"] == pytest.approx(17.857, abs=.01)
    assert p["account_risk_pct"] == pytest.approx(1.25)
    p = mv.plan(100, 97, 1.25, C)                             # 비중 상한 25%
    assert p["weight_pct"] == 25 and p["account_risk_pct"] == pytest.approx(.75)


def test_stop_never_exceeds_limit():
    v = {"valid": True, "reason": None, "pivot": 100, "low": 88, "breakout_date": None,
         "breakout_age": None, "breakout_volume": None}
    assert mv.classify(98, v, 1.25, C)[0] == mv.WATCH


def test_halted_day_zero_low():
    df = make(UP + VCP)
    df.iloc[245, [0, 1, 2]] = 0
    assert run(UP + VCP)["vcp"]["depths"] == mv.find_vcp(mv.tidy(df), C)["depths"]


def test_build_regime_and_disclosure():
    px = {f"X{i}": make([(0, 50), (250, 50 + i)]) for i in range(1, 10)}
    px["A"] = make(UP + VCP + [(251, 99)], last_vol=2e6)
    px["B"] = make(UP + VCP + [(251, 99)], last_vol=2e6)
    disc = lambda codes: {"B": {"exclude": True, "signals": ["⛔ 테스트"]}}  # noqa: E731
    r = mv.build(px, list(px), {}, {}, {}, {"state": "bear", "label": "하락장"}, {}, disclosures=disc)
    s = {x["code"]: x for x in r["stocks"]}
    assert s["A"]["status"] == mv.BUY and s["A"]["plan"]["account_risk_pct"] <= 1.25 * .25 + 1e-9
    assert s["B"]["status"] == mv.WATCH and s["B"]["plan"] is None
    assert r["summary"]["buy"] == 1
