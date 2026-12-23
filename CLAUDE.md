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
| 옷본은 계산하기 전에 상품 평면 사진과 대조한다(소매폭, 소매 고무단 윗폭, 어깨 길이, 어깨 봉제선이 소매와 이루는 각). 사진에 안 보이는 것은 대조하지 않는다. 자리가 아니라 천을 따라 잰 길이로 | `pattern_outline.py` (product_build 1단계) |
| 심사에서 심각한 지적이 두 번 나오면 원인을 숫자로 잰 다음에 계산하고 심사받는다. "해결"은 다음 심사 두 번에서 안 나와야 붙는다 | `remarks.py` (GPU 파일 만들기 전, `gates.py pack`) |
| GPU 결과는 파일 이름이나 시간이 아니라 작업 파일의 도장으로 확인해 받는다. 실패로 끝나면 바로 GPU 화면을 본다 | `gpu/fetch_result.py` (exit 0일 때만 `--result`), `import_result.py` |
| 소매는 봉제하기 전에 팔이 열린 솔기보다 위에 있어야 한다 | `gpu/wrap_sleeve.py` (GPU 파일 만들기 전) |
| 같은 교정을 사용자에게 두 번 받으면 강제수단으로 바꾼다 | pstack `correct`, `trust-ledger.md` |

## 일하는 순서
강제수단이 아직 없는 것만 적는다.

- **시도 하나에 원인 하나, 커밋 하나.** 여러 수정을 한 커밋에 모으지 않는다(1만 줄짜리 커밋은 리뷰가 여러 번 돌았다). 브랜치를 쓸 때는 `try/<옷>-<무엇>` 하나를 짧게 쓰고, 이기면 master에 합치고 지면 이유를 LOG.md에 적고 지운다. develop·release 브랜치(git-flow)는 쓰지 않는다: 여러 버전을 동시에 지원하는 제품용이다. 합격한 옷에는 태그를 단다.
- **원인은 잰 숫자로 말한다**(pstack `principle-attack-the-premise`). 지적이 되풀이되면 `remarks.py`가 막지만, 무엇을 잴지는 사람이 정한다: 전제를 적고 그것부터 잰다. 니트 소매는 원단·손·입히는 동작을 고쳐도 부풀었는데, "팔을 내린 자세"라는 전제가 틀렸다(팔꿈치가 42도 굽어 있었다).
- **검수는 바뀐 만큼만 한다(사용자 지시, 2026-12-15).** 전체 시험은 4분, 외부 코드 리뷰는 한 번에 약 20분이라 고칠 때마다 전체를 돌리면 검수가 작업보다 길어진다.

  | 단계 | 언제 | 시험 | 외부 검수 |
  |---|---|---|---|
  | 1 부분 | 고치는 중(기본) | 바꾼 파일의 `test_*.py`만, 새 동작이면 심은 결함까지 | 없음 |
  | 2 연관 | 수정이 끝났을 때, GPU에 올리기 전, 리뷰 지적을 고친 뒤 | 바꾼 파일을 불러 쓰는 파일의 시험까지(`Select-String -Path drape/*.py,drape/gpu/*.py -Pattern <이름>`) | 지적한 그 에이전트에게 고친 곳의 diff만 다시 보인다(SendMessage). 새 에이전트를 부르지 않는다 |
  | 3 전체 | 커밋 직전 한 번 | `gates.py tests` | 처음 보는 에이전트 2명이 그 커밋의 변경 전체를 한 번 |

  여러 곳이 함께 쓰는 것(`gates.py`, `garment_steps.py`, `fabrics.json`, 계산기)을 바꾸면 처음부터 2단계로 본다. 글만 바꾸면 검수하지 않는다. 옷도 같다: 먼저 1명이 새것과 예전 것을 비교하고, 이겼을 때만 2명이 점수를 매긴다. 검사가 멈추면 그 검사가 말한 것만 고치고 그 검사부터 잇는다. 앞에서 통과한 시험, 계산, 심사를 처음부터 다시 하지 않는다. 어느 단계로 봤는지 보고에 한 줄 적는다. 단계를 낮췄다고 커밋 검사의 기준을 낮추지는 않는다.
- **GPU가 계산하는 동안 다른 일을 한다**: 시험 쓰기, 리뷰 맡기기, 기록.
- **에이전트를 나란히 쓰는 곳**: 판정, 코드 리뷰, 조사, 상품마다 사진 읽기. **나누지 않는 곳**: 같은 파일을 고치는 일, 원인 찾기(같은 맥락이 필요하다), 천 계산(한 번에 하나). 메모리가 16 GB라 무거운 시험과 리뷰는 겹치지 않는다.
- worktree에는 git이 무시하는 `runs/ products/ models/ drape/out_*`가 없어 옷을 만들 수 없다. 글과 코드만 고칠 때 쓴다.
- pstack 스킬은 사용자만 부를 수 있다. 위에 적힌 것은 `SKILL.md`를 읽고 그대로 따른다.

## 코드는 기둥별로 나눈다 (사용자 지시, 2026-12-15)

| 기둥 | 맡는 일 | 지금 있는 곳 |
|---|---|---|
| 상품 읽기 | 사진 고르기, 윤곽, 기준점, 치수표 | `flat_photos.py`(사진 고르기), `landmarks.py`(기준점), `photo_sizes.py`(사진에서 치수), `flat_auto.py`, `vision.py`, `cloth_mask.py`, `sleeve_shape.py`, `armhole_seam.py` |
| 몸 | 체형, 자세, 매끈하게 | `make_proxy_body.py`, `pose_body.py`, `pose_legs.py`, `smooth_body.py` |
| 옷본 | 치수를 판으로, 판을 몸 둘레에 배치 | `make_tee.py`, `make_pants.py`, `prep_*.py`, `rib_shape.py`, `gpu/wrap_sleeve.py` |
| 천 계산 | 봉제, 입히기, 결과 받기, 원단 값 | `gpu/`(`fetch_result.py` 포함), `fabrics.json` |
| 겉모습 | 사진에서 텍스처, 라벨, 솔기 | `flat_texture.py`, `cloth_pieces.py`, `prints.py`(프린트), `worn_colour.py`(빛에 따른 색) |
| 화면 | 3D 뷰어 | `export_viewer.py` |
| 판정 | 품질 검사, 비교, 심사, 커밋 검사 | `quality_gate.py`, `pattern_outline.py`, `pair.py`, `remarks.py`, `gates.py` |
| 진행 | 위 기둥을 순서대로 부르기만 한다 | `product_build.py`의 `main`, `finish` |

- **파일 하나는 기둥 하나, 그 안에서 할 일 하나.** 새 기능은 맞는 기둥의 파일에 넣고, 맞는 파일이 없으면 새로 만든다. 찾기 쉽다는 이유로 `product_build.py`에 더하지 않는다.
- **기둥끼리는 파일(npz, json)이나 함수 인자로만 주고받는다.** 위에서 아래로만 부르고 서로 부르지 않는다. 진행만 모두를 부를 수 있다.
- **몰린 파일을 고쳐야 하면 먼저 그 부분을 떼어 낸다.** 떼는 커밋은 동작을 바꾸지 않고(같은 입력에 같은 출력을 확인), 고치는 커밋은 따로 한다. 관계없는 부분까지 한꺼번에 나누지 않는다.
- 새 코드는 한 파일 300줄, 한 줄 160자, 한 함수 40줄을 넘기기 전에 나눈다. 여러 문장을 `;`로 한 줄에 잇지 않는다. 옛 코드는 손댈 때 그 부분만 맞춘다.
- 시험은 기둥 파일마다 `test_<파일>.py` 하나. 그래야 부분 검수(위 1단계)가 짧다.
- 지금 몰린 곳: `product_build.py`(치수표와 진행), `flat_texture.py`, `cloth_pieces.py`, `export_viewer.py`(함수 밖에 이어 쓴 코드), 서로 부르는 `gpu/garment_steps.py`와 `quality_gate.py`.

새 클론에서는 `git config core.hooksPath .githooks`를 한 번 실행한다.
