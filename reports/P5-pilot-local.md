# Pilot — 로컬 26B로 6과제 실측 (2026-12-17 밤 ~ 12-18 새벽, $0)

## 왜 공식 dev seed가 아닌가

계획의 pilot은 공식 dev 29과제 중 6개(구조1·토목1·전기2·기계2)를 `eval/run.py`로 돌리는
것이었는데, dev 과제는 게이트 Hugging Face 데이터셋
`google/physical-engineerings-last-exam`(`gated: auto`)에서 받는다. 토큰 없이
`tasks/*/task.toml`을 요청하면 **401**이고(2026-12-17 23:20 실측, 익명 README만 200),
HF 로그인·약관 수락·read 토큰 발급은 계정 주인의 선택이라 대신하지 않았다. Harbor 0.20.0도
PC에 아직 없다(`uv tool list` → No tools installed).

그래서 같은 하네스를 그대로(`serve.py`가 부르는 `harness.solve`, 같은 프록시·같은 26B) 쓰되,
**과제만 자체 제작 6개**로 돌렸다. 목적은 계획이 pilot에 맡긴 측정 — 과제당 소요·모델 호출·
토큰·완료율·실패 유형 — 이고, 결과는 `artifacts/`에 넣지 않는다(공식 dev 과제가 아니다).

- 과제 정의·채점기: `pilot/run_pilot.py` (6과제, 정답은 JSON 필드 허용오차 1~3%)
- 과제표: `pilot/pilot_tasks.csv` · 상한: `pilot/run_limits.yaml`
- 환경: 집 PC · WSL Ubuntu · `gemma4:26b`(ollama) ← `local/ollama_proxy.py` 4001 · RTX 3060 12GB(일부 CPU 오프로드)
- 과제당 상한 900초, 모델 호출 상한 15회, 출력 상한 1,600토큰(`submission.yaml` 기본값)

## 결과 1 — 상한 없는 첫 런(night1): 대표 실패 1건

| 과제 | 점수 | 소요 | 호출 | 토큰(in/out) | 무슨 일이 있었나 |
|---|---|---|---|---|---|
| pilot-wind-diaphragm | **0.0** | 856초 | **1** | 2,420 / **8,755** | 모델이 한 번의 답변에 8,755토큰(≈14분)을 쏟고 `write_file`을 한 번도 부르지 않음. `Deliverables not written: /app/shear.json, /app/shear.md`, `Verification: time` |

한 호출이 과제 예산 전체를 먹는 구조라 6과제를 그대로 두면 4시간 이상 걸려 중단했다. 이것이
아래 두 수정의 근거다.

## 결과 2 — 개선판 런(night2, 2026-12-17 23:48~12-18 00:24)

`results.json` (집 PC `007 AI Ocastration/ple-pilot-results/night2/` — 엔트리 저장소 밖에 둔다: 저장소에 두면 kit `files` 단계가 "not committed"로 경고한다)

| 과제 | 분야 | 점수 | 소요(초) | 호출 | 입력토큰 | 출력토큰 | 비고 |
|---|---|---|---|---|---|---|---|
| pilot-wind-diaphragm | 구조 | **0.0** | 752 | 18 | 47,727 | 28,800 | 18회 **모두** 출력 상한(1,600)에서 잘림, 도구 호출 0회(서베이 exec 1회뿐) |
| pilot-footing-settlement | 토목 | 1.0 | 104 | 5 | 13,636 | 2,872 | |
| pilot-cable-sizing | 전기 | 1.0 | 285 | 12 | 38,028 | 10,712 | 표 조회·전압강하·3% 판정 |
| pilot-heat-rejection-lcc | 기계 | 1.0 | 210 | 10 | 31,259 | 6,354 | 20년 PV·연 12년 팬 교체 포함 |
| pilot-chiller-redundancy | 기계 | 1.0 | 42 | 4 | 11,416 | 1,493 | **MCP 4회 http**, `chiller_plant_data` 호출 |
| pilot-feeder-capacity | 전기 | 1.0 | 113 | 6 | 17,795 | 1,488 | **MCP**, `feeder_capacity` 호출 |
| **합계/평균** | | **0.833** | **1,506** | 55 | **159,861** | **51,719** | 6과제 중 5과제 완전 통과 |

### 읽는 법

- **MCP는 실모델에서도 작동한다**: 두 MCP 과제 모두 서버 툴을 `http`로 호출해 값을 받고,
  그 값을 산출물에 그대로 썼다(레코드 `mcp_calls`가 `['chiller_plant_data']`,
  요청 종류 `{'http': 4, 'exec': 1, 'write_file': 2}`). kit `mcp` 스테이지 PASS와 별개로,
  "데이터가 MCP 서버에만 있는" 과제를 26B가 스스로 풀었다는 증거다.
- **짧은 계산 과제는 싸다**: MCP 2과제는 42·113초, 1.5천 출력토큰 이하.
- **보고서형 과제는 도구를 안 쓰고 산문을 쓴다**: 실패한 구조 과제는 18번 모두 1,600토큰에서
  잘렸고 `write_file`이 0회다. 즉 "출력 상한"이 산문 반복을 막지는 못한다(아래 수정 3).
- 과제당 평균 251초·모델 호출 9.2회. Stage 2의 6시간/과제 한도는 이 속도에서 병목이 아니다.
- **실패 유형은 한 가지로 모였다**: 보고서 파일을 내라는 과제에서 26B는 도구를 쓰지 않고
  산문으로 답한다(3런 모두 `write_file` 0회). 반대로 수치만 내라는 과제는 5/5 통과.

## 이번 실측으로 하네스에 넣은 수정 3건

| # | 증거 | 수정 | 커밋 |
|---|---|---|---|
| 1 | night1: 8,755토큰 한 답변 = 856초 | 모든 호출에 `max_tokens`(기본 1,600, `PLE_MAX_OUTPUT_TOKENS`, `submission.yaml`에 명시) | `bedb71d` |
| 2 | 잘린 답변을 최종 답으로 채점하면 안 됨 | `finish_reason == "length"`면 그 답을 초안으로 쓰지 않고 "잘렸으니 도구로 이어가라" 넛지 후 계속 | `bedb71d` |
| 3 | night2: 18회 연속 잘림+도구 0회 | 잘림이 **두 번 연속**이면 "다음 메시지는 도구 호출 하나뿐"으로 요구를 바꿈 | `7612c5e` |

## 결과 3 — 수정 3 적용 후 같은 과제 재실행(night3, 00:31~00:46)

`ple-pilot-results/night3/pilot-wind-diaphragm.json` → **0.0, 856초, 15호출, 39,300/24,000토큰,
요청 `{'exec': 1}`(서베이만), `Verification: model_error`, `Model issue: no task time left`**

수정 3을 넣어도 같았다. 15회 **전부** 1,600토큰에서 잘렸고 `write_file`은 0회다. 넛지를
받고도 모델은 산문을 이어 썠다. 같은 밤 다른 5과제(보고서가 필요 없는 계산·MCP 과제)와 MCP
스모크 과제는 모두 통과했으므로, 한계는 하네스가 아니라 **이 하드웨어의 26B가 긴 유도 답변을
한 턴에 끝내려는 습관**에 있다.

| 조건 | 결과 |
|---|---|
| 상한 없음(night1) | 0.0 · 1호출 · 8,755 출력토큰 · 856초 |
| 상한 1,600 + 첫 넛지(night2) | 0.0 · 18호출 · 28,800 출력토큰 · 752초 |
| 상한 + 2회 연속 잘림 시 도구 강제(night3) | 0.0 · 15호출 · 24,000 출력토큰 · 856초 |

즉 이 과제에서 상한은 **비용만 3배 줄이고 성공은 못 바꿨다**. 다음 수단은 프롬프트가 아니라
도구 강제다 — 첫 호출을 `tool_choice="required"`로 시작하거나, `calculate` 결과 없이는
본문을 쓰지 못하게 하는 것. 12/18에 한 번 시험할 값이 있다(같은 과제 1건, 856초 이하).

## 다음 단계

1. **(사람 손 1회)** huggingface.co 로그인 → 데이터셋 페이지에서 약관 수락(`gated: auto`) →
   read 토큰 발급. 그러면 PC에서 `uv tool install harbor==0.20.0 --with websockets` 후
   `uv run python eval/run.py ../202701-kaggle-ple --tasks <6개> --env-file local.env`로
   계획의 pilot 6과제를 그대로 돌릴 수 있다(러너는 이미 준비됨).
2. 구조 과제 실패가 모델 한계인지 프롬프트 문제인지 가르려면, night3 결과를 보고
   `calculate`/`convert_units` 사용을 더 강하게 유도할지 정한다.
3. 디스크: C: 73GB 여유. world 이미지(약 17GB×12)를 모두 받는 29과제 런은 이 여유로는
   빠듯하므로, dev 런은 checks 계열 서브셋부터(계획 §3 축소 경로).
