# 추천종목 대시보드 (국장/미장)

코스피200·코스닥150·S&P500 종목을 매일 자동으로 분석해 **기술·수급·재무·AI 뉴스** 점수로 추천종목을 뽑고, 웹 대시보드(GitHub Pages)로 보여줍니다. 매매 기능은 없습니다.

```
GitHub Actions (매일 자동)
  ├─ 국장 16:40 KST   collect_kr.py  ── pykrx/FinanceDataReader(시세) + 네이버 금융(수급·재무)
  ├─ 미장 07:10 KST   collect_us.py  ── yfinance(시세·재무)
  ├─ indicators.py   이평 정배열 · 52주 신고가 · VCP · 거래량 · RSI · 상대강도
  ├─ scoring.py      0~100 점수화 → 가중합
  ├─ news_ai.py      Google 뉴스 헤드라인 → Claude 요약·감성 점수 (선택)
  └─ docs/data/*.json  →  docs/index.html (대시보드)  →  GitHub Pages
```

## 1. 설치 (10분)

1. GitHub에서 **새 저장소**를 만들고 이 폴더 전체를 올립니다 (`.github` 폴더 포함).
2. 저장소 **Settings → Pages → Build and deployment → Source** 를 **GitHub Actions** 로 바꿉니다.
3. (선택) AI 뉴스 요약을 쓰려면 **Settings → Secrets and variables → Actions → New repository secret**
   - Name: `ANTHROPIC_API_KEY`, Value: Claude API 키 (console.anthropic.com 에서 발급)
   - 없으면 AI 단계만 건너뛰고 나머지 점수로 추천합니다.
4. **Actions 탭 → 추천종목 업데이트 → Run workflow** 로 첫 실행 (market: `all`, 약 15~30분).
5. 완료되면 `https://<내아이디>.github.io/<저장소명>/` 에서 대시보드 확인.

이후엔 평일 국장 마감 후·미장 마감 후 자동으로 갱신됩니다.

## 2. 내 PC에서 실행해 보기 (선택)

```bash
pip install -r requirements.txt
python src/main.py --demo          # 인터넷 없이 가짜 데이터로 화면 확인
python src/main.py --market kr     # 실제 국장 데이터
cd docs && python -m http.server 8000   # 브라우저에서 http://localhost:8000
```

> `docs/index.html` 을 더블클릭으로 열면 브라우저 보안 정책 때문에 데이터가 안 보입니다. 위처럼 간단한 서버로 여세요.

## 3. 점수 산정 방식

| 단계 | 내용 |
|---|---|
| 유동성 필터 | 20일 평균 거래대금 국장 50억 원 / 미장 2천만 달러 미만 제외 |
| **기술 (35%)** | 규칙 점수 60% + 3·6개월 상대강도 백분위 40%. 규칙: 정배열(20>60>120일) 20 · 200일선 위 10 · 52주 고점 -5% 이내 20 · VCP 수축 20 · 거래량 급증 15 · RSI 50~70 15 (85 초과 감점) |
| → 후보 선정 | 기술 점수 상위 60개만 다음 단계 (속도·서버 부담 절감) |
| **수급 (25%)** | 국장: 외국인·기관 5/20일 순매수 금액 ÷ 평균 거래대금 백분위 + 연속 순매수 일수. 미장: 상승일 거래량 비율·OBV 기울기 (투자자별 일별 매매가 공개되지 않음) |
| **재무 (30%)** | PER·PBR(낮을수록) 25%·15%, ROE 25%, 매출 성장 15%, 이익 성장 20% (후보 내 백분위, 적자는 PER 0점) |
| **뉴스 (10%)** | 상위 20개만: 최근 7일 헤드라인을 Claude가 읽고 감성(-1~1) → 0~100 |
| 종합 | 가중합. 데이터가 없는 요소는 가중치에서 빠짐 |

가중치·후보 수·추천 수·유동성 기준은 모두 `config.yaml` 에서 바꿀 수 있습니다.

### 미너비니 모드 (`docs/minervini.html`)

종합 점수와 **별개로** 계산합니다. 점수를 합산하지 않고 조건을 하나라도 어기면 탈락시킵니다.

1. **트렌드 템플릿 8개 조건**을 모두 통과한 종목만 남깁니다. (유동성 필터를 통과한 전 종목 대상)
2. 실제 스윙 고점·저점으로 조정 폭을 재서 **VCP**와 **피벗**을 찾습니다.
3. 상태를 나눕니다.
   - **매수 가능**: 거래량 1.4배 이상으로 피벗 돌파, 5거래일 이내, 피벗 +5% 이내
   - **돌파 대기**: VCP는 완성됐지만 아직 돌파 전이거나 거래량이 부족
   - **추격 금지**: 이미 많이 올랐거나 돌파한 지 오래됨
   - **관찰**: 템플릿만 통과
4. 손절은 마지막 수축 저점 바로 아래(최대 10%), **투자 비중 = 거래당 위험 ÷ 손절폭**(종목당 최대 25%)으로 계산합니다.
   거래당 위험은 기본 1.25%이고 중립장은 절반, 하락장은 1/4로 줄입니다.

투자금은 화면에서 입력하며 브라우저에만 저장됩니다. 기준값은 `config.yaml` 의 `minervini` 에서 바꿉니다.
수축 비율, 추격 한도, 돌파 거래량, 시장별 위험 배수는 책의 고정 규칙이 아니라 이 구현에서 정한 값입니다.
검증: `pip install pytest && python -m pytest tests`

## 4. 파일 구조

```
config.yaml               설정 (가중치, 추천 수, 필터, AI 모델)
src/main.py               전체 실행
src/collect_kr.py         국장 수집
src/collect_us.py         미장 수집
src/indicators.py         기술적 지표·시그널
src/scoring.py            점수화
src/minervini.py          미너비니 모드 (트렌드 템플릿·VCP·매수 수량)
src/news_ai.py            뉴스 + Claude 요약
src/demo.py               데모용 가짜 데이터
docs/index.html           대시보드
docs/minervini.html       미너비니 모드 화면
docs/data/kr.json, us.json, history.json   결과 데이터 (Actions가 자동 커밋)
.github/workflows/daily.yml  자동 실행·배포
```

## 5. 자주 생기는 문제

- **국장 구성종목을 못 가져온다는 로그**: KRX 사이트 정책 변경으로 pykrx 지수 조회가 막히면 자동으로 *시가총액 상위 200(코스피)/150(코스닥)* 으로 대체합니다. 실제 지수 구성과 일부 다를 수 있습니다.
- **네이버 수급·재무가 비어 있음**: 네이버 페이지 구조가 바뀌면 `collect_kr.py` 의 `flows()`·`fundamentals()` 선택자를 고쳐야 합니다. 비어 있어도 해당 점수만 빠지고 나머지는 동작합니다.
- **yfinance 오류/속도 제한**: 일시적인 경우가 많습니다. Actions 탭에서 다시 실행하세요.
- **AI 비용**: 기본 모델(claude-haiku-5-5)로 하루 40종목(국장 20 + 미장 20) 요약 시 비용은 매우 적습니다. `ai_summary_top` 으로 조절.

## 6. 주의

공개 데이터를 규칙에 따라 정리한 참고 자료이며 투자 권유가 아닙니다. 네이버 금융 등 외부 사이트 데이터는 개인 학습·참고 용도로만 쓰고, 이용약관을 확인하세요.
