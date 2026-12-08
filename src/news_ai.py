"""뉴스 수집(Google News RSS) + AI 요약·감성 점수.

ANTHROPIC_API_KEY 환경변수가 없으면 뉴스 헤드라인만 모으고 AI 단계는 건너뛴다.
AI 는 '숫자를 계산'하지 않는다 — 코드가 확정한 지표와 헤드라인을 받아 해설만 쓴다.
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote

from common import get, log


def headlines(query: str, lang: str = "ko", limit: int = 8) -> list[dict]:
    if lang == "ko":
        url = f"https://news.google.com/rss/search?q={quote(query)}+when:7d&hl=ko&gl=KR&ceid=KR:ko"
    else:
        url = f"https://news.google.com/rss/search?q={quote(query)}+when:7d&hl=en-US&gl=US&ceid=US:en"
    r = get(url, sleep=0.3)
    if r is None:
        return []
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return []
    out = []
    for item in root.iter("item"):
        title = item.findtext("title") or ""
        src = item.find("source")
        out.append({
            "title": title,
            "link": item.findtext("link"),
            "date": item.findtext("pubDate"),
            "source": src.text if src is not None else "",
        })
        if len(out) >= limit:
            break
    return out


PROMPT = """당신은 주식 리서치 보조 애널리스트입니다. 아래는 코드가 계산한 확정 지표와 최근 7일 뉴스 헤드라인입니다.
숫자를 새로 만들거나 추측하지 말고, 주어진 정보만으로 판단하세요. 헤드라인이 종목과 무관하면 무시하세요.

[종목] {name} ({code}, {market})
[지표] {metrics}
[선정 근거] {signals}
[뉴스 헤드라인]
{news}

다음 JSON 만 출력하세요 (설명 문장 금지):
{{"sentiment": -1.0~1.0 사이 숫자 (뉴스 전반의 호재/악재 정도, 관련 뉴스 없으면 0),
 "summary": "한국어 2~3문장. 이 종목이 왜 지표상 눈에 띄는지와 뉴스 흐름 요약",
 "positives": ["호재 요인 최대 3개, 짧게"],
 "risks": ["리스크 요인 최대 3개, 짧게"]}}"""


def _client():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        return anthropic.Anthropic(api_key=key)
    except Exception as e:
        log(f"anthropic SDK 로드 실패: {e}")
        return None


def analyze(stocks: list[dict], model: str) -> dict[str, dict]:
    """stocks: [{code,name,market,metrics(dict),signals(list),news(list)}] → {code: result}"""
    client = _client()
    if client is None:
        log("ANTHROPIC_API_KEY 없음 → AI 뉴스 요약 생략")
        return {}
    out, fails = {}, 0
    for s in stocks:
        news_txt = "\n".join(f"- {n['title']}" for n in s["news"]) or "(최근 뉴스 없음)"
        prompt = PROMPT.format(
            name=s["name"], code=s["code"], market=s["market"],
            metrics=json.dumps(s["metrics"], ensure_ascii=False),
            signals=", ".join(s["signals"]) or "-", news=news_txt,
        )
        try:
            msg = client.messages.create(
                model=model, max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
            m = re.search(r"\{.*\}", text, re.S)
            res = json.loads(m.group(0)) if m else None
            if not res or not res.get("summary"):
                fails += 1
                if fails <= 3:  # 원인 파악용으로 처음 몇 건만 로그
                    kinds = [getattr(b, "type", "?") for b in msg.content]
                    log(f"  AI 응답 해석 실패 {s['code']}: stop={msg.stop_reason}, blocks={kinds}, "
                        f"text={text[:150]!r}")
                continue
            sent = float(res.get("sentiment", 0) or 0)
            res["sentiment"] = max(-1.0, min(1.0, sent))
            out[s["code"]] = res
        except Exception as e:
            fails += 1
            if fails <= 3:
                log(f"  AI 분석 실패 {s['code']}: {e!r}")
    log(f"AI 요약 완료: {len(out)}/{len(stocks)}")
    return out
