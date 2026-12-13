# bodyscan
시작할 때 읽을 것: `STATUS.md`(지금 상태와 다음 할 일), `drape/HARNESS.md`(명령).
필요할 때만: `drape/LOG.md`(날짜별 기록과 원인), `trust-ledger.md`(교정 기록).

## 규칙과 강제수단
아래는 기억할 필요가 없다. 어기면 커밋(`.githooks/pre-commit`)이나 공개(`inventory.json` status)가 막히고, 막힌 이유가 다음에 쓸 스킬·명령을 알려 준다.

| 규칙 | 강제수단 |
|---|---|
| 새 동작은 속성 테스트부터, 일부러 망가뜨린 코드가 잡히는 것까지 본다 | 스킬 `/property-check`; `gates.py tests` (pre-commit) |
| 만든 사람이 검수하지 않는다. 코드는 처음 보는 에이전트 2명이 실행으로 증명한 지적만 낸다 | pstack `interrogate`; `gates.py review` (pre-commit) |
| 옷은 이 프로젝트를 모르는 에이전트가 이름 없는 그림만 보고 판정한다. 브리프는 `gates.py pack`이 찍는 문장 그대로, 설명을 덧붙이지 않는다 | `gates.py pack/verdict/release` (product_build 끝) |
| 원단 값은 실측표에서만. 결과가 이상하면 원단 값이 아니라 계산기나 패턴을 고친다 | `quality_gate.py`의 fabric 항목 |
| 계산기는 옷이 아니라 교과서 공식과 공개 원단으로 검증한다 | `gpu/ppf_tests.py` → `gates.py gpu` |
| 주름을 펴거나 만드는 힘을 넣지 않는다. 주름 수치는 탈락 사유가 아니다 | `quality_gate.py`의 LOOK 항목, 블라인드 판정 |
| 같은 교정을 두 번 받으면 강제수단으로 바꾼다 | pstack `correct`, `trust-ledger.md` |

새 클론에서는 `git config core.hooksPath .githooks`를 한 번 실행한다.
