"""추천종목 파이프라인 실행.

사용법:
  python src/main.py              # 국장 + 미장 실제 데이터
  python src/main.py --market kr  # 국장만
  python src/main.py --demo       # 인터넷 없이 가짜 데이터로 화면 확인용
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))

import indicators as ind  # noqa: E402
import holdings  # noqa: E402
import minervini  # noqa: E402
import news_ai  # noqa: E402
import notify  # noqa: E402
import performance  # noqa: E402
import regime as rg  # noqa: E402
import scoring as sc  # noqa: E402
import swing  # noqa: E402
from common import log, now_kst  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data"

MARKET_LABEL = {"kr": "국내 (코스피200·코스닥150)", "us": "미국 (S&P500)"}


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def clean(v):
    """JSON 저장용: numpy/NaN 정리."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if (np.isnan(v) or np.isinf(v)) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def price_series(df: pd.DataFrame, n: int = 130) -> list:
    c = df["Close"]
    ma20, ma60 = c.rolling(20).mean(), c.rolling(60).mean()
    tail = df.iloc[-n:]
    return [[d.strftime("%Y-%m-%d"), round(float(c[d]), 4),
             None if np.isnan(ma20[d]) else round(float(ma20[d]), 4),
             None if np.isnan(ma60[d]) else round(float(ma60[d]), 4),
             int(tail["Volume"][d])] for d in tail.index]


def run_market(mkt: str, col, cfg: dict) -> dict:
    log(f"===== {MARKET_LABEL[mkt]} 시작 =====")
    uni = col.universe().set_index("code")
    px = col.prices(list(uni.index), cfg["lookback_days"])
    log(f"가격 확보: {len(px)}/{len(uni)}")

    # ── 1단계: 전 종목 기술적 분석 + 유동성 필터 ──
    rows = []
    min_tv = cfg["min_trading_value"][mkt]
    for code, df in px.items():
        m = ind.technical_metrics(df)
        if m is None or (m["trading_value_20d"] or 0) < min_tv:
            continue
        m["code"] = code
        m["tech_raw"] = ind.technical_raw_score(m)
        rows.append(m)
    if len(rows) < 30:
        raise RuntimeError(f"분석 가능한 종목이 {len(rows)}개뿐입니다 (가격 수집 문제)")
    allc = pd.DataFrame(rows).set_index("code")
    # 상대강도(RS): 3·6개월 수익률의 시장 내 백분위
    rs = sc.pct_rank(allc["ret_3m"].fillna(0) * .5 + allc["ret_6m"].fillna(0) * .5)
    allc["rs_rank"] = rs.round(0)
    allc["score_technical"] = (allc["tech_raw"] * .6 + rs * .4).round(1)
    log(f"유동성 통과: {len(allc)}개")

    # ── 시장 체제 감지 ──
    indices = col.index_prices(cfg["lookback_days"]) if hasattr(col, "index_prices") else {}
    breadth = float(allc["above_ma200"].mean() * 100) if len(allc) else None
    reg = rg.detect(indices, breadth, cfg.get("regime", {}))
    top_n = reg["top_n"] or cfg["top_n"]
    log(f"시장 체제: {reg['label']} (점수 {reg['score']}) → 추천 {top_n}개")
    bench = next((d["Close"] for d in indices.values() if d is not None), None)

    cand = allc.sort_values("score_technical", ascending=False).head(cfg["candidates_per_market"]).copy()

    # ── 리스크 지표 (후보 종목) ──
    risk = pd.DataFrame.from_dict({c: ind.risk_metrics(px[c], bench) for c in cand.index}, orient="index")
    cand = cand.join(risk, how="left")
    cand["risk_rank"] = sc.pct_rank(cand["atr_pct"])
    cand["risk_level"] = cand["risk_rank"].map(ind.risk_level)

    # ── 2단계: 후보 종목 재무·수급 ──
    funda, flow = {}, {}
    for i, code in enumerate(cand.index, 1):
        funda[code] = col.fundamentals(code)
        if hasattr(col, "flows"):
            flow[code] = col.flows(code) or {}
        if i % 20 == 0:
            log(f"  상세 분석 {i}/{len(cand)}")
    fdf = pd.DataFrame.from_dict(funda, orient="index")
    for k in ("per", "pbr", "roe", "revenue_growth", "op_income_growth"):
        if k not in fdf:
            fdf[k] = np.nan
    cand = cand.join(fdf, how="left")
    if hasattr(col, "flows"):
        fl = pd.DataFrame.from_dict({k: v for k, v in flow.items() if v}, orient="index")
        for k in ("foreign_5d", "foreign_20d", "inst_5d", "inst_20d", "foreign_streak",
                  "inst_streak", "foreign_ratio", "foreign_ratio_chg"):
            if k not in fl:
                fl[k] = np.nan
        cand = cand.join(fl.apply(pd.to_numeric, errors="coerce"), how="left")
        log(f"수급 데이터 확보: {int(cand['foreign_5d'].notna().sum())}/{len(cand)}")
        cand["score_flow"], _ = sc.flow_scores_kr(cand)
    else:
        cand["score_flow"], _ = sc.flow_scores_us(cand)
    # ── 실적 성장 (최근 분기 YoY) ──
    if hasattr(col, "earnings"):
        boards = {c: uni.loc[c, "market"] for c in cand.index}
        er = pd.DataFrame.from_dict(col.earnings(list(cand.index), boards), orient="index")
        if len(er):
            for k in er.columns:
                if k in cand:
                    cand = cand.drop(columns=k)
            cand = cand.join(er, how="left")
        log(f"실적 데이터 확보: {len(er)}/{len(cand)}")
    for k in ("net_income_growth", "op_turnaround", "op_loss", "earnings_period"):
        if k not in cand:
            cand[k] = np.nan
    for k in ("per", "pbr", "roe", "revenue_growth", "op_income_growth", "net_income_growth"):
        cand[k] = pd.to_numeric(cand[k], errors="coerce")
    cand["score_fundamental"] = sc.fundamental_scores(cand).round(1)
    log(f"재무 데이터 확보: {int(cand['per'].notna().sum())}/{len(cand)}")
    cand["score_flow"] = cand["score_flow"].round(1)
    cand["score_news"] = np.nan
    cand["score_total"] = sc.total_scores(cand, cfg["weights"])

    # ── 3단계: 상위 종목 뉴스 + AI ──
    top_ai = cand.sort_values("score_total", ascending=False).head(cfg["ai_summary_top"])
    news, payload = {}, []
    for code in top_ai.index:
        r = cand.loc[code]
        name = uni.loc[code, "name"]
        if hasattr(col, "headlines"):
            news[code] = col.headlines(code, name)
        elif mkt == "kr":
            news[code] = news_ai.headlines(name, "ko", cfg["ai"]["max_headlines"])
        else:
            news[code] = news_ai.headlines(f'"{name}" stock', "en", cfg["ai"]["max_headlines"])
        sig = signals_for(mkt, r)
        payload.append({
            "code": code, "name": name, "market": MARKET_LABEL[mkt],
            "metrics": clean({k: r.get(k) for k in (
                "close", "change_pct", "ret_1m", "ret_3m", "ret_6m", "from_high52_pct",
                "rsi14", "per", "pbr", "roe", "revenue_growth", "op_income_growth",
                "foreign_5d", "inst_5d", "score_technical", "score_flow", "score_fundamental")}),
            "signals": sig, "news": news[code],
        })
    ai = col.analyze(payload) if hasattr(col, "analyze") else news_ai.analyze(payload, cfg["ai"]["model"])
    for code, res in ai.items():
        cand.loc[code, "score_news"] = round((res["sentiment"] + 1) * 50, 1)
    cand["score_total"] = sc.total_scores(cand, cfg["weights"])

    # ── 공시 위험 필터 (DART) ──
    disc = col.disclosures(list(cand.index), cfg.get("disclosure", {})) if hasattr(col, "disclosures") else {}
    cand["excluded"] = False
    for code, d in disc.items():
        cand.loc[code, "score_total"] = round(float(np.clip(cand.loc[code, "score_total"] + d["adj"], 0, 100)), 1)
        cand.loc[code, "excluded"] = d["exclude"]

    # ── 결과 정리 ──
    final = cand.sort_values("score_total", ascending=False)
    stocks, n_rec = [], 0
    for rank, (code, r) in enumerate(final.iterrows(), 1):
        is_rec = (not bool(r["excluded"])) and n_rec < top_n
        n_rec += is_rec
        meta = uni.loc[code]
        sector = r.get("sector") if isinstance(r.get("sector"), str) else meta.get("sector")
        stocks.append(clean({
            "rank": rank, "code": code, "name": meta["name"], "board": meta["market"],
            "sector": sector if isinstance(sector, str) else None,
            "recommended": is_rec,
            "excluded": bool(r["excluded"]),
            "scores": {k: r.get(f"score_{k}") for k in ("total", "technical", "flow", "fundamental", "news")},
            "signals": disc.get(code, {}).get("signals", []) + signals_for(mkt, r),
            "disclosures": disc.get(code, {}).get("items", []),
            "metrics": {k: r.get(k) for k in (
                "close", "change_pct", "ret_1m", "ret_3m", "ret_6m", "high52", "from_high52_pct",
                "rsi14", "vol_ratio", "trading_value_20d", "rs_rank", "vcp", "vcp_contractions",
                "per", "forward_per", "pbr", "roe", "revenue_growth", "op_income_growth", "div_yield",
                "net_income_growth", "op_turnaround", "op_loss", "earnings_period", "earnings_source",
                "market_cap", "target_price", "analyst_rating",
                "foreign_5d", "foreign_20d", "inst_5d", "inst_20d", "foreign_streak", "inst_streak",
                "foreign_ratio", "foreign_ratio_chg", "updown_vol_ratio", "obv_slope") if k in r.index},
            "risk": {k: r.get(k) for k in (
                "risk_level", "atr14", "atr_pct", "volatility_60d", "mdd_1y", "drawdown_now",
                "stop_atr", "stop_atr_pct", "stop_low20", "stop_low20_pct", "beta")},
            "ai": ai.get(code),
            "news": news.get(code, [])[:5],
            "prices": price_series(px[code]),
        }))
    log(f"===== {MARKET_LABEL[mkt]} 완료: 후보 {len(stocks)}개 / 추천 {top_n}개 =====")

    # ── 단기 스윙 (며칠~2주, 국내만) ── 실패해도 중기 추천에는 영향 없음
    sw = run_swing(mkt, px, allc, uni, stocks, flow, col, cfg) if mkt == "kr" else None
    return {
        "market": mkt, "label": MARKET_LABEL[mkt],
        "updated_at": now_kst().isoformat(timespec="minutes"),
        "universe_size": len(uni), "analyzed": len(allc),
        "ai_enabled": bool(ai), "weights": cfg["weights"], "top_n": top_n,
        "regime": reg,
        "disclosure_enabled": bool(disc) or bool(os.environ.get("DART_API_KEY")),
        "stocks": stocks,
        "swing": sw,
        "_ctx": {"px": px, "indices": indices, "col": col, "names": uni["name"].to_dict(),
                 "codes": list(allc.index), "boards": uni["market"].to_dict(),
                 "sectors": uni["sector"].to_dict() if "sector" in uni else {}},
    }


def run_swing(mkt, px, allc, uni, stocks, flow, col, cfg):
    try:
        sectors = {s["code"]: s["sector"] for s in stocks}
        if "sector" in uni:
            sectors = {**uni["sector"].dropna().to_dict(), **{k: v for k, v in sectors.items() if v}}
        sw = swing.build(mkt, px, allc, uni["name"].to_dict(), uni["market"].to_dict(), sectors,
                         flow, col, cfg, now_kst().strftime("%Y-%m-%d"))
        log(f"단기 스윙: 셋업 해당 {sw['screened']}개 → 추천 {len(sw['stocks'])}개")
        return sw
    except Exception:
        import traceback
        traceback.print_exc()
        log("!!! 단기 스윙 계산 오류 — 중기 추천은 정상")
        return None


def run_minervini(mkt: str, result: dict, ctx: dict, cfg: dict):
    """미너비니 모드 (별도 파일로 저장). 종합 점수·추천에는 영향을 주지 않는다."""
    if (cfg.get("minervini") or {}).get("enabled", True) is False:
        return
    try:
        col, stocks = ctx["col"], result["stocks"]
        keys = ("revenue_growth", "op_income_growth", "net_income_growth", "op_turnaround", "op_loss", "earnings_period")
        funda = {s["code"]: {k: s["metrics"].get(k) for k in keys} for s in stocks}
        sectors = {**ctx["sectors"], **{s["code"]: s["sector"] for s in stocks if s.get("sector")}}
        disc = (lambda codes: col.disclosures(codes, cfg.get("disclosure", {}))) if hasattr(col, "disclosures") else None
        mv = minervini.build(ctx["px"], ctx["codes"], ctx["names"], ctx["boards"], sectors,
                             result["regime"], cfg, funda, disc)
        flags = mv.pop("flags")
        for s in stocks:
            s["minervini"] = flags.get(s["code"])
        mv.update({"market": mkt, "label": result["label"], "updated_at": result["updated_at"], "demo": result["demo"]})
        (OUT / f"minervini_{mkt}.json").write_text(json.dumps(clean(mv), ensure_ascii=False), encoding="utf-8")
        m = mv["summary"]
        log(f"미너비니 모드: 템플릿 통과 {m['template']}/{m['analyzed']}개, VCP {m['vcp']}개, 매수 가능 {m['buy']}개")
    except Exception:
        import traceback
        traceback.print_exc()
        log("!!! 미너비니 모드 계산 오류 — 기존 추천은 정상")


def signals_for(mkt: str, r) -> list[str]:
    r = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in dict(r).items()}
    s = ind.technical_signals(r)
    s += sc.flow_signals_kr(r) if mkt == "kr" else sc.flow_signals_us(r)
    s += sc.fundamental_signals(r)
    if r.get("risk_level") == "높음":
        s.append(f"⚠ 고변동성 (일평균 변동 {r.get('atr_pct') or 0:.1f}%)")
    return s


def update_history(mkt: str, result: dict):
    """날짜별 추천 종목 기록 → '연속 추천 일수' 계산용."""
    path = OUT / "history.json"
    hist = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    day = result["updated_at"][:10]
    picks = [s["code"] for s in result["stocks"] if s["recommended"]]
    hist.setdefault(mkt, {})[day] = picks
    hist[mkt] = dict(sorted(hist[mkt].items())[-60:])  # 최근 60일만 보관
    days = sorted(hist[mkt])
    for s in result["stocks"]:
        k = 0
        for d in reversed(days):
            if s["code"] in hist[mkt][d]:
                k += 1
            else:
                break
        s["streak"] = k
    path.write_text(json.dumps(hist, ensure_ascii=False), encoding="utf-8")


def trade_rules(cfg: dict, top_n: int) -> dict:
    r = cfg.get("trade_rules") or {}
    streak_min = int(r.get("entry_streak_min", 2))
    exit_rank = int(round(top_n * float(r.get("exit_rank_multiplier", 2))))
    return {"entry_streak_min": streak_min, "exit_rank": exit_rank, "top_n": top_n}


def assign_actions(result: dict, cfg: dict, prev_codes: set[str], names: dict[str, str]):
    """① 버퍼 구간 ② 연속 추천 규칙으로 종목별 행동을 붙인다.

    buy  : 추천 + 연속 추천 일수 >= entry_streak_min  → 매수 가능
    new  : 추천이지만 첫날                            → 신규 · 내일 확인
    hold : 추천 밖이지만 exit_rank 이내               → 보유 중이면 유지 (버퍼)
    exit : exit_rank 밖 또는 공시 제외                → 보유 중이면 청산 신호
    """
    rules = trade_rules(cfg, result["top_n"])
    smin, exit_rank = rules["entry_streak_min"], rules["exit_rank"]
    for s in result["stocks"]:
        if s.get("excluded"):
            s["action"] = "exit"
        elif s["recommended"]:
            s["action"] = "buy" if (s.get("streak") or 0) >= smin else "new"
        elif s["rank"] <= exit_rank:
            s["action"] = "hold"
        else:
            s["action"] = "exit"
    ranks = {s["code"]: s for s in result["stocks"]}
    try:  # 후보에서 빠진 종목은 이름을 지난 추천 기록에서 찾는다
        past = json.loads((OUT / "picks.json").read_text(encoding="utf-8")).get(result["market"], [])
        names = {**{p["code"]: p["name"] for p in past}, **names}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    dropped = []
    for code in sorted(prev_codes):
        s = ranks.get(code)
        if s is None:
            dropped.append({"code": code, "name": names.get(code, code), "rank": None,
                            "reason": "상세 분석 후보(기술점수 상위) 밖으로 밀림"})
        elif s["action"] == "exit":
            dropped.append({"code": code, "name": s["name"], "rank": s["rank"],
                            "reason": "공시 제외" if s.get("excluded") else f"{exit_rank}위 밖 ({s['rank']}위)"})
    result["rules"] = rules
    result["dropped"] = dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["kr", "us", "all"], default="kr")
    ap.add_argument("--demo", action="store_true", help="가짜 데이터로 실행 (인터넷 불필요)")
    args = ap.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)

    markets = ["kr", "us"] if args.market == "all" else [args.market]
    failed = []
    for mkt in markets:
        if args.demo:
            import demo
            col = demo.Collector(mkt)
        elif mkt == "kr":
            import collect_kr as col
        else:
            import collect_us as col
        try:
            result = run_market(mkt, col, cfg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            log(f"!!! {mkt} 실패: {e!r} — 기존 데이터 유지")
            failed.append(mkt)
            continue
        ctx = result.pop("_ctx")
        result["demo"] = args.demo
        prev_codes = previous_picks(mkt, result["updated_at"][:10])
        update_history(mkt, result)
        assign_actions(result, cfg, prev_codes, ctx["names"])
        run_minervini(mkt, result, ctx, cfg)
        (OUT / f"{mkt}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        log(f"저장: docs/data/{mkt}.json")
        if args.demo:
            continue
        try:
            post_process(mkt, result, ctx, cfg, prev_codes)
        except Exception:
            import traceback
            traceback.print_exc()
            log("!!! 후처리(성과·보유·알림) 중 오류 — 추천 데이터는 정상 저장됨")
    if failed:
        if notify.enabled():
            notify.send(f"⚠️ <b>추천종목 수집 실패</b> ({', '.join(failed)})\nGitHub Actions 로그를 확인하세요.")
        sys.exit(f"수집 실패: {failed} — 위 로그를 확인하세요")


def previous_picks(mkt: str, today: str) -> set[str]:
    path = OUT / "history.json"
    if not path.exists():
        return set()
    hist = json.loads(path.read_text(encoding="utf-8")).get(mkt, {})
    days = [d for d in sorted(hist) if d < today]
    return set(hist[days[-1]]) if days else set()


def post_process(mkt: str, result: dict, ctx: dict, cfg: dict, prev_codes: set[str]):
    """추천 성과 기록·집계 → 보유 종목 점검 → 텔레그램 알림."""
    col, px = ctx["col"], ctx["px"]
    fetch = lambda codes: col.prices(codes, cfg["lookback_days"])  # noqa: E731
    idx = ctx["indices"] or {}
    bench_name = next((k for k, v in idx.items() if v is not None), None)
    bench = idx[bench_name]["Close"] if bench_name else None

    # 1) 추천 성과 (시장별 파일)
    rows = performance.record(OUT / "picks.json", mkt, result["updated_at"][:10], result["stocks"])
    perf = performance.evaluate(rows, px, bench, fetch)
    perf.update({"market": mkt, "updated_at": result["updated_at"], "bench_name": bench_name})
    (OUT / f"performance_{mkt}.json").write_text(json.dumps(clean(perf), ensure_ascii=False), encoding="utf-8")
    s5 = perf["summary"].get("h5", {})
    log(f"추천 성과: 기록 {perf['total_picks']}건, 5거래일 집계 {s5.get('n', 0)}건 (기준 지수: {bench_name})")

    # 1-2) 단기 스윙 성과 (매매 계획대로 했을 때)
    sw_perf = None
    if result.get("swing"):
        sw_rows = swing.record(OUT / "picks.json", mkt, result["updated_at"][:10], result["swing"])
        sw_perf = swing.evaluate(sw_rows, px, result["swing"]["rules"], fetch)
        sw_perf.update({"market": mkt, "updated_at": result["updated_at"]})
        (OUT / f"swing_perf_{mkt}.json").write_text(json.dumps(clean(sw_perf), ensure_ascii=False), encoding="utf-8")
        log(f"스윙 성과: 기록 {sw_perf['total']}건, 청산 {sw_perf['summary']['n_closed']}건")

    # 2) 보유 종목 (Secret HOLDINGS, 공개 파일에 쓰지 않음) — 이 시장 종목만
    hs = [h for h in holdings.from_env() if holdings.market_of(h["code"]) == mkt]
    checked = []
    if hs:
        codes = [h["code"] for h in hs]
        disc = col.disclosures(codes, cfg.get("disclosure", {})) if hasattr(col, "disclosures") else {}
        rec = {s["code"] for s in result["stocks"] if s["recommended"]}
        ranks = {s["code"]: s["rank"] for s in result["stocks"] if not s.get("excluded")}
        exit_rank = (result.get("rules") or {}).get("exit_rank")
        checked = holdings.check(hs, px, ctx["names"], disc, rec, fetch, ranks=ranks, exit_rank=exit_rank)
        log(f"보유 종목 점검: {len(checked)}개, 경고 {sum(1 for h in checked if any(a[0] in '🔴🟠⛔⚠❓' for a in h['alerts']))}개")

    # 3) 텔레그램
    if notify.enabled():
        text = notify.compose(result, checked, perf, prev_codes, cfg.get("dashboard_url", ""),
                              cfg.get("telegram_top", 10), mkt, bench_name or "지수",
                              swing=result.get("swing"), swing_perf=sw_perf)
        notify.send(text)
    else:
        log("텔레그램 설정 없음 → 알림 생략")


if __name__ == "__main__":
    main()
