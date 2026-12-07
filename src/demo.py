"""데모용 가짜 데이터 (인터넷 없이 대시보드 화면 확인용). 실제 종목·실제 수치가 아님."""
from __future__ import annotations

import numpy as np
import pandas as pd

KR_NAMES = ["데모전자", "가상바이오", "샘플화학", "테스트반도체", "모의자동차", "예시금융", "견본건설",
            "가짜에너지", "시험조선", "데모로직스", "가상게임즈", "샘플식품", "테스트방산", "모의전력",
            "예시제약", "견본소재", "가짜통신", "시험항공", "데모엔터", "가상화장품", "샘플철강",
            "테스트로봇", "모의배터리", "예시보험", "견본유통", "가짜해운", "시험기계", "데모2차전지",
            "가상AI", "샘플클라우드", "테스트원전", "모의증권", "예시리츠", "견본반도체장비", "가짜우주",
            "시험의료기기", "데모미디어", "가상플랫폼", "샘플전선", "테스트HBM"]
US_NAMES = ["Demo Systems", "Sample Robotics", "Mock Pharma", "Test Semis", "Example Bank",
            "Placeholder Energy", "Fake Cloud", "Dummy Retail", "Synthetic Motors", "Trial Biotech",
            "Pretend Networks", "Model Foods", "Proxy Insurance", "Stub Aerospace", "Mock Software",
            "Sample Payments", "Demo Utilities", "Test Media", "Example Chips", "Fake Logistics",
            "Dummy Devices", "Synthetic Health", "Trial Materials", "Pretend Games", "Model Rail",
            "Proxy Power", "Stub Data", "Mock Security", "Sample REIT", "Demo Lasers",
            "Test Quantum", "Example Batteries", "Fake Fintech", "Dummy Optics", "Synthetic AI",
            "Trial Devices", "Pretend Beverage", "Model Hotels", "Proxy Storage", "Stub Satellites"]
SECTORS_KR = ["반도체", "바이오", "화학", "자동차", "금융", "건설", "에너지", "조선", "IT", "소비재"]
SECTORS_US = ["Technology", "Health Care", "Financials", "Energy", "Industrials", "Consumer"]


class Collector:
    def __init__(self, mkt: str):
        self.mkt = mkt
        self.rng = np.random.default_rng(42 if mkt == "kr" else 7)
        names = KR_NAMES if mkt == "kr" else US_NAMES
        if mkt == "kr":
            self.codes = [f"9{i:05d}" for i in range(len(names))]
            boards = ["KOSPI" if i % 3 else "KOSDAQ" for i in range(len(names))]
            secs = [SECTORS_KR[i % len(SECTORS_KR)] for i in range(len(names))]
        else:
            self.codes = ["".join(w[0] for w in n.split()).upper() + "X" + str(i) for i, n in enumerate(names)]
            boards = ["S&P500"] * len(names)
            secs = [SECTORS_US[i % len(SECTORS_US)] for i in range(len(names))]
        self.uni = pd.DataFrame({"code": self.codes, "name": names, "market": boards, "sector": secs})
        if mkt == "kr":
            # 이 중 flows 메서드를 가진 것으로 국장 수급 점수 경로를 탄다
            self.flows = self._flows

    def universe(self):
        return self.uni

    def prices(self, codes, lookback_days):
        out = {}
        idx = pd.bdate_range(end=pd.Timestamp("2026-12-04"), periods=300)
        for i, c in enumerate(codes):
            drift = self.rng.normal(0.0006, 0.0012)
            vol = self.rng.uniform(0.012, 0.03)
            r = self.rng.normal(drift, vol, len(idx))
            # 일부 종목은 최근 변동성 수축(VCP)
            if i % 4 == 0:
                r[-60:] *= np.linspace(1.0, 0.3, 60)
                r[-60:] += 0.001
            base = 50000 if self.mkt == "kr" else 120
            close = base * np.exp(np.cumsum(r))
            high = close * (1 + np.abs(self.rng.normal(0, vol / 2, len(idx))))
            low = close * (1 - np.abs(self.rng.normal(0, vol / 2, len(idx))))
            v = self.rng.lognormal(13 if self.mkt == "kr" else 15, 0.4, len(idx))
            if i % 5 == 0:
                v[-5:] *= 2.2
            out[c] = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "Volume": v}, index=idx)
        return out

    def index_prices(self, lookback_days):
        idx = pd.bdate_range(end=pd.Timestamp("2026-12-04"), periods=300)
        out = {}
        for name, drift, base in (("코스피", 0.0007, 2600), ("코스닥", -0.0002, 800)):
            r = self.rng.normal(drift, 0.009, len(idx))
            c = base * np.exp(np.cumsum(r))
            out[name] = pd.DataFrame({"Open": c, "High": c * 1.004, "Low": c * 0.996, "Close": c,
                                      "Volume": np.full(len(idx), 1e8)}, index=idx)
        return out

    def fundamentals(self, code):
        g = self.rng
        return {
            "per": float(g.choice([g.uniform(4, 40), -g.uniform(5, 30)], p=[.88, .12])),
            "pbr": float(g.uniform(0.4, 6)), "roe": float(g.normal(12, 8)),
            "revenue_growth": float(g.normal(8, 15)), "op_income_growth": float(g.normal(12, 35)),
            "div_yield": float(g.uniform(0, 4)),
        }

    def earnings(self, codes, boards):
        g, out = self.rng, {}
        for c in codes:
            op_prev = float(g.normal(100, 60))
            op_cur = op_prev * (1 + g.normal(0.15, 0.5))
            rp = float(g.uniform(500, 2000))
            out[c] = {"revenue_growth": float(g.normal(8, 15)),
                      "op_income_growth": (op_cur / op_prev - 1) * 100 if op_prev > 0 else None,
                      "net_income_growth": float(g.normal(10, 40)),
                      "op_turnaround": bool(op_prev <= 0 < op_cur), "op_loss": bool(op_cur < 0),
                      "earnings_period": "2026 3Q", "earnings_source": "데모"}
        return out

    def _flows(self, code):
        g = self.rng
        f5 = g.normal(0, 5e9)
        return {
            "foreign_5d": f5, "foreign_20d": f5 * 3 + g.normal(0, 5e9),
            "inst_5d": g.normal(0, 4e9), "inst_20d": g.normal(0, 1e10),
            "foreign_streak": int(g.integers(0, 8)), "inst_streak": int(g.integers(0, 6)),
            "foreign_ratio": float(g.uniform(5, 55)), "foreign_ratio_chg": float(g.normal(0.2, 0.6)),
        }

    def headlines(self, code, name):
        return [{"title": f"[데모] {name}, 예시 뉴스 헤드라인 {k}", "link": "#", "date": "", "source": "데모"}
                for k in range(1, 4)]

    def analyze(self, payload):
        out = {}
        for p in payload:
            s = float(self.rng.uniform(-0.6, 0.9))
            out[p["code"]] = {
                "sentiment": s,
                "summary": f"[데모 AI 요약] {p['name']}은(는) {', '.join(p['signals'][:2]) or '지표 개선'} 등으로 "
                           f"상위권에 올랐습니다. 실제 실행 시 이 자리에 Claude가 뉴스를 읽고 쓴 요약이 들어갑니다.",
                "positives": ["예시 호재 1", "예시 호재 2"],
                "risks": ["예시 리스크 1"],
            }
        return out
