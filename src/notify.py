"""텔레그램 알림.

GitHub Secret: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 가 있을 때만 보낸다.
"""
from __future__ import annotations

import html
import os

from common import log, session


def enabled() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))


def send(text: str) -> bool:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return False
    ok = True
    # 텔레그램 메시지 한 개는 4096자 제한 → 줄 단위로 나눠 보냄
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > 3800:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    for c in chunks:
        try:
            r = session().post(f"https://api.telegram.org/bot{token}/sendMessage",
                               data={"chat_id": chat, "text": c, "parse_mode": "HTML",
                                     "disable_web_page_preview": "true"}, timeout=15)
            if r.status_code != 200:
                log(f"텔레그램 전송 실패: {r.status_code} {r.text[:200]}")
                ok = False
        except Exception as e:
            log(f"텔레그램 전송 오류: {e!r}")
            ok = False
    if ok:
        log(f"텔레그램 전송 완료 ({len(chunks)}개 메시지)")
    return ok


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""))


def _won(v) -> str:
    return "–" if v is None else f"{v:,.0f}"


def _pct(v, d=1) -> str:
    return "–" if v is None else f"{v:+.{d}f}%"


def compose(result: dict, holdings: list[dict], perf: dict | None, prev_codes: set[str],
            dashboard: str, top: int = 10, mkt: str = "kr", bench: str = "코스피",
            swing: dict | None = None, swing_perf: dict | None = None) -> str:
    kr = mkt == "kr"

    def money(v):
        if v is None:
            return "–"
        return f"{v:,.0f}원" if kr else f"${v:,.2f}"

    day = result["updated_at"][:10]
    reg = result.get("regime") or {}
    icon = {"bull": "▲", "bear": "▼"}.get(reg.get("state"), "■")
    rec = [s for s in result["stocks"] if s["recommended"]]
    L = [f"{'🇰🇷' if kr else '🇺🇸'} <b>{'국장' if kr else '미장'} 추천종목 {day[5:].replace('-', '/')}</b>",
         f"시장: {icon} <b>{_e(reg.get('label', '–'))}</b> · 추천 {len(rec)}개"]
    if reg.get("reasons"):
        L.append(f"<i>{_e(' / '.join(reg['reasons'][:3]))}</i>")
    L.append("")
    for s in rec[:top]:
        m, k = s["metrics"], s.get("risk") or {}
        act = s.get("action")
        new = " ✅매수 가능" if act == "buy" else " 🆕신규·내일 확인" if act == "new" else (" 🆕" if s["code"] not in prev_codes else "")
        sig = next((x for x in s["signals"] if not x.startswith("⚠")), s["signals"][0] if s["signals"] else "")
        tot = s["scores"].get("total")
        L.append(f"{s['rank']}. <b>{_e(s['name'])}</b> {'–' if tot is None else f'{tot:.1f}'}점{new}")
        L.append(f"   {money(m.get('close'))} ({_pct(m.get('change_pct'))}) · 손절 {money(k.get('stop_atr'))}"
                 f"{' · ' + _e(sig) if sig else ''}")
    if "dropped" in result:
        buffer = [s for s in result["stocks"] if s["code"] in prev_codes and s.get("action") == "hold"]
        if buffer or result["dropped"]:
            L.append("")
        if buffer:
            L.append("🟡 버퍼 구간(보유 유지): " + ", ".join(f"{_e(s['name'])}({s['rank']}위)" for s in buffer[:8]))
        if result["dropped"]:
            L.append("🔴 청산 신호: " + ", ".join(
                f"{_e(d['name'])}({d['rank']}위)" if d.get("rank") else f"{_e(d['name'])}(후보 밖)"
                for d in result["dropped"][:8]))
    else:
        dropped = [s for s in result["stocks"] if s["code"] in prev_codes and not s["recommended"]]
        if dropped:
            L.append("")
            L.append("↘️ 추천 제외: " + ", ".join(_e(s["name"]) for s in dropped[:8]))
    excl = [s for s in result["stocks"] if s.get("excluded")]
    if excl:
        L.append("⛔ 공시로 제외: " + ", ".join(f"{_e(s['name'])}({_e(s['signals'][0].split(': ')[-1])})" for s in excl[:5]))

    if holdings:
        L.append("")
        L.append("💼 <b>보유 종목</b>")
        for h in holdings:
            if not h.get("ok"):
                L.append(f"• {_e(h['name'])}: {_e(h['alerts'][0])}")
                continue
            pnl = f" ({money(h['pnl'])})" if h.get("pnl") is not None else ""
            L.append(f"• <b>{_e(h['name'])}</b> {money(h['close'])} · 수익 {_pct(h['pnl_pct'])}{pnl}")
            L.append(f"   손절선 {money(h['stop'])} ({_pct(h['stop_gap_pct'])})")
            for a in h["alerts"]:
                L.append(f"   {_e(a)}")

    if swing and swing.get("stocks"):
        L.append("")
        L.append(f"🔁 <b>단기 스윙</b> (며칠~2주, 기간 손절 {swing['rules']['time_stop_days']}거래일)")
        for s in swing["stocks"][:5]:
            pl, m = s["plan"], s["metrics"]
            L.append(f"{s['rank']}. <b>{_e(s['name'])}</b> {s['score']:.0f}점 · {_e('/'.join(s['setups']))}")
            L.append(f"   {money(m.get('close'))} · 손절 {money(pl['stop'])} ({_pct(pl['stop_pct'])}) · "
                     f"목표 {money(pl['target'])} ({_pct(pl['target_pct'])}) · ~{pl['time_stop'][5:].replace('-', '/')}")
        sp = (swing_perf or {}).get("summary") or {}
        if sp.get("n_closed"):
            L.append(f"   스윙 성과 ({sp['n_closed']}건 청산): 평균 {_pct(sp['avg'])}, 승률 {sp['win_rate']:.0f}%, "
                     f"목표 도달 {sp['target_rate']:.0f}% (비용 차감)")

    if perf:
        s5 = perf.get("summary", {}).get("h5", {})
        s20 = perf.get("summary", {}).get("h20", {})
        L.append("")
        if s5.get("n"):
            L.append(f"📈 <b>추천 성과</b> (5거래일, {s5['n']}건): 평균 {_pct(s5['avg'])}, "
                     f"{_e(bench)} 대비 {_pct(s5.get('excess_avg'))}, 승률 {s5['win_rate']:.0f}%")
            if s20.get("n"):
                L.append(f"   20거래일 ({s20['n']}건): 평균 {_pct(s20['avg'])}, {_e(bench)} 대비 {_pct(s20.get('excess_avg'))}")
        else:
            L.append(f"📈 추천 성과: 기록 쌓는 중 ({perf.get('total_picks', 0)}건, 5거래일 뒤부터 집계)")

    L.append("")
    L.append(f"🔗 {_e(dashboard)}")
    L.append("<i>참고용 정리이며 투자 권유가 아닙니다.</i>")
    return "\n".join(L)
