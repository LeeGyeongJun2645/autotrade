# Third-Party Licenses

이 프로젝트가 의존하는 주요 외부 라이브러리 및 데이터 소스의 라이선스 목록.

---

## Python 패키지

| 패키지 | 버전 | 라이선스 | 용도 |
|--------|------|---------|------|
| fastapi | ≥0.110 | MIT | HTTP API 프레임워크 |
| uvicorn | ≥0.29 | BSD-3-Clause | ASGI 서버 |
| httpx | ≥0.27 | BSD-3-Clause | 비동기 HTTP 클라이언트 |
| apscheduler | ≥3.10 | MIT | 작업 스케줄러 |
| backtrader | ≥1.9 | GPL-3.0 | 백테스트 엔진 |
| pandas | ≥2.0 | BSD-3-Clause | 데이터 처리 |
| pyjwt | ≥2.8 | MIT | 업비트 JWT 인증 |
| python-dotenv | ≥1.0 | BSD-3-Clause | .env 파일 로드 |
| aiosqlite | ≥0.20 | MIT | 비동기 SQLite |
| pydantic | ≥2.0 | MIT | 데이터 모델 검증 |
| pydantic-settings | ≥2.0 | MIT | 환경변수 설정 |

### backtrader GPL 주의사항
backtrader는 **GPL-3.0** 라이선스다.
GPL 코드는 직접 복사하거나 수정·배포 시 소스 공개 의무가 발생한다.
이 프로젝트는 backtrader를 **라이브러리로만 호출**하며 소스를 복사하지 않는다.
백테스트 엔진을 외부에 배포할 경우 GPL 조건을 재검토해야 한다.

---

## 학술 논문 (아이디어 참고, 코드 복사 아님)

| 논문 | 저자 | 출처 | 참고 내용 |
|------|------|------|---------|
| "Catching Crypto Trends" | Zarattini · Pagani · Barbon | SSRN 5209907 | Donchian 채널 9개 기간, 목표 변동성 25%, 중간선 트레일링 스탑 |

논문 아이디어는 직접 구현했으며 논문 코드(존재하는 경우)를 복사하지 않았다.

---

## 외부 API / 데이터 서비스

| 서비스 | 용도 | 약관 |
|--------|------|------|
| 업비트 REST API | 코인 시세·주문 | Upbit 이용약관 |
| KIS(한국투자증권) Open API | 주식 시세·주문 | KIS API 이용약관 |
| Telegram Bot API | 알림 발송 | Telegram ToS |

API 키는 `.env`에만 저장하며 소스코드에 하드코딩하지 않는다.
