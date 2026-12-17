# `kit check` 재실행 — MCP 스테이지 PASS (2026-12-17 23:12~23:20 KST)

- 커밋: `b51a2a9` (MCP 클라이언트 `64e77c2` + pilot 러너). PC는 `git pull` 후 같은 커밋.
- 환경: 집 PC · WSL Ubuntu · Docker Desktop · 모델 `gemma4:26b`(ollama) ← `local/ollama_proxy.py` 4001 ← kit egress 프록시. 비용 **$0**.
- 명령(브리지 `@wsl --bg`, kit 체크아웃 `google-research/ple` @ `5cf736f`):

```
cd ple
uv run python -m kit check ../202701-kaggle-ple --env-file ../proxy.cfg --cancel-test
```

## 단계표 (로그 원문)

| 단계 | 결과 | 원문 |
|---|---|---|
| submission.yaml | **PASS** | `ple-verified-harness: google-cloud/gemma-4-26b, egress none` |
| files | **PASS** | `41 files` |
| build | **PASS** | `bundle 115 MiB, built in 40 s; image plebench-serve:2cd00528425db264` |
| model | **PASS** | `Gemma 4 26B A4B answered in 22.3 s through the egress proxy` |
| listen | **PASS** | `websocket accepted 2 s after start` |
| smoke | **PASS** | `hello.txt written, done in 10 s with 2 request(s), 3888 in / 97 out tokens` |
| **mcp** | **PASS** | `mcp.txt written, done in 10 s with 6 request(s), 7246 in / 184 out tokens` |
| cancel | **PASS** | `done within 10 s of the cancel` |
| artifacts | WARN | `no artifacts/ yet` (dev-set 런 전이므로 정상) |

마지막 요약문: "the stages that ran pass, but a submission also holds the harness's
dev-set artifacts".

## 이 PASS가 증명하는 것

`kit/check.py:_task`가 `mcp`를 PASS로 올리려면 세 조건이 모두 참이어야 한다.

1. 과제가 `done`으로 끝났다 → `done after 6 request(s)`.
2. `/app/mcp.txt`가 서버가 고른 단어와 **정확히** 같다 → `mcp.txt written`.
3. 요청 종류에 `http`가 있다 → 없다면 같은 줄이 `/app/mcp.txt is right, but no request was
   an http request: the harness found it another way`라는 **WARN**이 된다.

즉 26b가 (a) `initialize`·`notifications/initialized`·`tools/list`를 지나 (b) MCP 스텁의
`secret_word`를 `tools/call`로 호출해 단어를 받고 (c) 그 단어를 `/app/mcp.txt`에 그대로 쓴
것이 실제 컨테이너에서 확인됐다. 스텁은 단어를 파일·인자·환경변수 어디에도 두지 않으므로
(단어를 스스로 뽑아 stdout에만 찍는다) 다른 경로로는 얻을 수 없다.

## 로컬 테스트 (같은 커밋)

- `python -m unittest discover -s tests -t .` → **104건 통과** (`reports/P3-local-tests.log`).
  - `tests/test_mcp.py` 15건: initialize/세션·프로토콜 헤더, SSE·JSON·배치 응답, JSON-RPC 오류,
    HTTP 오류, 페이지네이션, 네이티브 이름 규칙, 대형 카탈로그, ToolRunner 디스패치.
  - `tests/test_mcp_e2e.py` 3건: `serve.py`를 평가자처럼 띄워 kit의 MCP 문장 그대로 수행 —
    단어가 서버에서 오고 `/app/mcp.txt`에 그대로 쓰이며 요청에 `http`가 포함된다. 서버가 죽어도
    과제는 `done`으로 끝난다.

## 최종 코드 재실행 (2026-12-18 00:59, 커밋 `673f3d9`) — 같은 결과

출력 상한·잘림 넛지를 넣은 뒤 같은 명령으로 한 번 더 돌렸다(회귀 확인).

| 단계 | 결과 | 원문 |
|---|---|---|
| submission.yaml | **PASS** | `ple-verified-harness: google-cloud/gemma-4-26b, egress none` |
| files | **PASS** | `46 files` |
| build | **PASS** | `bundle 115 MiB, built in 26 s; image plebench-serve:50f56fa23718b7b2` |
| model | **PASS** | `Gemma 4 26B A4B answered in 1.8 s through the egress proxy` |
| listen | **PASS** | `websocket accepted 1 s after start` |
| smoke | **PASS** | `done in 8 s with 2 request(s), 3992 in / 186 out tokens` |
| **mcp** | **PASS** | `mcp.txt written, done in 9 s with 6 request(s), 7399 in / 168 out tokens` |
| cancel | **PASS** | `done within 10 s of the cancel` |
| artifacts | WARN | `no artifacts/ yet` |

중간에 한 번 `files: not committed` WARN이 났는데, 원인은 pilot 결과물을 엔트리 저장소 안
`pilot/results/`에 두었기 때문이다. 결과 폴더를 저장소 밖(`007 AI Ocastration/ple-pilot-results/`)으로
옮기자 `files`가 다시 PASS가 됐다. **엔트리 저장소에는 실행 산출물을 두지 않는다.**

## 남은 것

- `artifacts` WARN은 dev 29과제 런(`eval/run.py`)이 있어야 사라진다. 그 런은 HF 게이트
  데이터셋 접근(사람 손 1회)과 Harbor 0.20.0 설치가 선행돼야 한다(계획 §5 참조).
