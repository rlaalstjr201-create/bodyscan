# 피팅 하네스

옷을 입혀 볼 때는 손으로 단계를 치지 말고 여기 있는 명령을 쓴다. 같은 손작업을 두 번 하게 되면 그 작업을 이 하네스에 옮기고 이 파일을 고친다.
명령은 모두 저장소의 맨 위 폴더에서 친다. 지금 상태는 `STATUS.md`, 기록은 `drape/LOG.md`.

## 옷 하나를 만드는 세 단계 (2026-12-14)

| 단계 | 명령 | 끝나면 나오는 것 |
|---|---|---|
| 1 만들기 | `python drape/product_build.py products/m<id> "<size>" [--hybrid]` | 사진 → 점 → 사이즈 → 옷본 → 몸 둘레에 세운 메쉬. GPU에 올리기 전에 치수(1 cm), 평면 사진과의 대조(소매폭과 어깨 봉제선 자리 1.5 cm, 어깨 길이 3 cm), 옷본의 파인 V, 원단 값을 품질 검사의 한도 그대로 본다. 통과하면 올릴 파일 하나(`drape/gpu/_up/m<id>.zip`)와 거기서 칠 줄을 찍는다 |
| 2 계산 | 찍힌 줄을 Colab에서, Colab 한도가 끝났으면 Kaggle에서 | `m<id>_worn.npz` |
| 받기 | `python drape/gpu/fetch_result.py m<id> [분]` (계산을 켠 바로 뒤에) | 이번에 보낸 작업의 결과만 받아 경로를 찍는다. 1로 끝나면 결과가 아니다: GPU 화면을 본다 |
| 3 판정 | 1의 명령에 `--result <받기가 찍은 경로>` | 텍스처, 뷰어, 품질 검사, 옛 옷과 새 옷의 짝 그림. 마지막 줄 `ANSWER`가 답이다 |

`ANSWER`는 셋 중 하나다.

- **broken at pattern / upload / cloth / texture**: 어느 단계가 왜 망가졌고 무엇부터 다시 돌리는지. 망가진 단계와 그 뒤만 다시 한다.
- **same or worse**: 간직한 옷이 제자리로 돌아온다. 진 옷은 `drape/out_<이름>/refused`에 남는다. 다른 방법을 찾는다.
- **better**: 새 옷이 간직하는 옷이 된다(`drape/out_<이름>/kept`). 첫 옷은 비교할 것이 없으니 그대로 간직한다.

검사를 통과한 옷은 `next:` 뒤의 브리프를 글자 그대로 아무것도 모르는 **opus** 에이전트 하나에게 주고, 답을 `python drape/pair.py answer m<id> <답.json>`에 넣어야 `ANSWER`가 나온다. 그림이 한 점도 다르지 않으면 묻지 않고 same이다.
점수 심사(`gates.py pack`, 두 명)는 내보내기 직전에 한 번만 한다. 합격선(둘 다 7점 이상, 심각 0)은 그대로다.

**심사에서 되풀이된 지적**(`drape/remarks.py`, 2026-12-16). 심각한 지적만 센다.

| 하려는 일 | 명령 |
|---|---|
| 남은 지적과 몇 번째인지 보기 | `python drape/remarks.py list m<id>` |
| 원인을 잰 숫자로 적기 | `python drape/remarks.py cause m<id> "<지적>" "<잰 것>" <사진> <고치기 전> <고친 뒤>` |

- 두 번 이상 나온 지적이 있으면: GPU에 올리기 전에는 그중 **하나**(이번에 고친 것)의 원인을 마지막 심사 뒤에 쟀어야 하고, 두 명 심사 전에는 **모두** 있어야 한다.
- 막혀도 다시 할 것은 없다. 숫자를 적고 막힌 명령만 다시 친다(GPU 앞에서 막히면 1단계, 2분).
- 고친 값이 사진에 더 가까워지지 않았거나, 전에 고쳤는데도 지적이 남은 바로 그 값이면 받지 않는다.
- "해결"은 손으로 적지 못한다. 두 명이 답한 심사 두 번에서 그 지적이 없으면 저절로 풀린다. 심사위원에게 따로 묻지 않는다: 물으면 무엇을 볼지 알려 주는 셈이다.
제자리로 돌아오는 것은 옷의 파일뿐이다. 코드는 git으로 되돌린다.
티로 잰 시간(2026-12-14): 1단계 2분, 2단계 6분 10초(Kaggle, 계산기 준비와 올리기 빼고), 3단계 1분 38초(심판 답 빼고).

## 명령

| 하려는 일 | 명령 | 시간 |
|---|---|---|
| **상품 → 인벤토리 (자동, 상의)** | ① 사용자 크롬에서 상품 페이지 열고 `drape/musinsa_read.js`를 실행해 `products/m<id>/page.json` 저장(DOM만; 무신사 API·curl 금지) ② `python drape/product_build.py products/m<id> <size>` → 이미지 받기 → 평면 앞·뒤 고르기 → 기준점(비전, 두 크기로 물어 0.5 cm 안 일치만) → 차트 → 암홀 2단계 → `drape/gpu/jobs/m<id>.npz`까지 만들고 멈춘다. 천은 GPU에서 계산하고(아래) `--result`로 이어 간다 → 텍스처 → `viewer/m<id>.html` → `inventory.json` → 옛 옷과 비교. 결과 `report.json`: 검사 하나라도 실패면 status review. 비전 없이 시험: `--front --back --points <정답 점>` | 1~2분 + GPU 6~7분 + 1분 |
| 상품 → 인벤토리 (하이브리드, 비전 API 없이) | `python drape/product_build.py products/m<id> "<size>" --hybrid` (통과한 비전 모델이 없으면 자동). 1회차: `claude/pick.png`·`claude/*.png` 타일과 `claude/todo.json`을 쓰고 review로 멈춤 → 세션의 Claude가 넓은 그림부터 보고 `pick_claude.json`·`points_claude.json`(`_image` 필수)을 씀 → 2회차가 GPU 작업까지. DeepFashion2(`models/deepfashion2`, 비상업) 윤곽 점 + 립 결(rib_detect) + Claude 판독. | 1회차 1분, 2회차 1~2분 |
| 여러 벌을 1단계까지 한 번에, 사람 손 없이 | `python drape/batch.py <묶음 이름> <id...>`: 사진 고르기와 기준점은 `claude_read.py`가 새 `claude -p`(opus)에게 묻는다(명령줄 claude 로그인 필요). 한 벌이 멈춰도 다음으로 가고, 벌마다 멈춘 이유를 남긴다 | 한 벌 몇 분 |
| 배경 지우기 모델 | `cutout.py`(BiRefNet, `models/birefnet`): 색이 옷과 배경을 못 가를 때만 `cloth_mask.py`가 부른다. 답은 `models/birefnet/kept`에 남는다 | 사진 한 장 30초 |
| 립·윤곽 도우미 성질 검사 | `SEED=n python drape/test_rib_edge.py` | 1분 |
| 정답 점 검사 (벤치·시험 전에) | `python drape/test_truth_points.py`: 윤곽 점은 그림자 뺀 옷 가장자리 0.3 cm 안, 모서리는 윤곽 꺾임 0.3 cm 안. 새 정답 파일을 만들면 반드시 | 5초 |
| 비전 모델 자격 시험 | `python drape/vision_bench.py <제공자>:<모델>` (제공자·키: `drape/FREE_VISION_KEYS.md`, OpenRouter는 `:free`만). 정답 `products/*/landmarks_truth.json` 모든 점 0.5 cm 안이면 `drape/vision_models.json` 허용 목록에. 혼잡(503)·한도(429)는 판정 안 함. 키: `~/.config/bodyscan/keys.env`(GEMINI_API_KEY), OpenRouter는 `~/agentjrny/.env` | 모델당 2~5분 |
| 사이즈표로 옷본을 만들어 몸 둘레에 세우기 (상의; product_build가 부른다) | `bash drape/fit.sh <chart.json> <size> <name> [옵션]` → `drape/out_<name>/box_mesh.npz` | 10초 |
| **상품 모델의 몸 만들기** (키·몸무게·성별: 가게가 적어 둔 값) | `python drape/model_body.py runs/model<키><글자> <키 cm> <몸무게 kg> man\|woman`, 이어서 `python drape/pose_set.py runs/model<…> runs/model<…>_p`(어깨는 앞으로 6도 `ROLL`, 팔꿈치 아래는 바깥 1도 앞 22도 `FOREARM`) → 팔 벌림·중간·내림 세 자세. 끝으로 `smooth_body.py`(아래 절차 1) | 1분 |
| 새 체형 만들기 | `python drape/make_proxy_body.py runs/proxy167 runs/proxy_<이름> <키 cm> <가슴 cm> man\|woman` 뒤에 `pose_body.py <몸> <새 몸> <팔 각도>`를 세 번: `runs/<새 몸>`(0), `_am30`(-30), `_down`(30). **`ELBOW=15`를 꼭 준다**: 안 주면 팔꿈치가 42도 굽어 손을 앞으로 내밀고, 긴 소매가 소맷부리 위에 쌓인다. 끝으로 `smooth_body.py`(아래 절차 1) | 1분 |
| 3D 뷰어(돌려 보기, 여유 색) | `python drape/export_viewer.py viewer/<이름>.html <몸 fitted.npz> "<draped>:<이름>:tex=<png>;<uv.npz>"` 또는 `:r,g,b` (미리보기 서버 viewer, 8765). 천과 살이 서로 주고받는 빛은 `bounce.py`가 점마다 계산하고(시험 `test_bounce.py`), 조명 값과 셰이더 글은 `viewer_light.py` 한 곳에 있다. 메모리 3 GB가 필요하니 다른 무거운 일과 같이 돌리지 않는다 | 2~4분 |
| 천의 밝기를 상품 사진과 같게 | `python drape/exposure.py viewer/<이름>.html` (3단계와 비교가 부른다, 서버 8765). 아주 흰 옷은 주름이 남는 243에서 멈춘다 |
| 겉모습(상품 사진에서) | 기준점 `products/<옷>/flat_points.json` → `python drape/flat_texture.py <draped> <pattern.json> products/<옷> <out>/flat/<이름>` → 위의 뷰어. 생성 AI로 덧그리지 않는다 | 45초 |

옵션 설명은 각 스크립트 머리말에 있다. 단계마다 재료가 바뀌었을 때만 다시 한다("reused"로 표시). `FORCE=1`은 전부 다시.
`pose_body.py`는 `ARM_AXES='{"upperarm01.L":[1,1],"upperarm01.R":[1,-1]}'`와 `PYTHONPATH=.pylib`가 필요하다.
지금 만드는 것은 상의뿐이다. 바지는 옷본(`make_pants.py`)까지만 남아 있다. Blender로 입히던 코드와 신발·청바지는 git 태그 `before-cleanup`에 있다.

### 마무리·검사 명령 (2026-12-12)

| 하려는 일 | 명령 | 시간 |
|---|---|---|
| 품질 검사 (보여 주기 전) | `python drape/quality_gate.py <name> <draped.npz> <body fitted.npz> [tex_uv.npz] [--json out.json]` → 항목별 ok/FAIL과 가장 나쁜 곳의 좌표·판 이름. product_build가 자동으로 돌리고 `evidence/quality_<name>.json`에 남긴다 | 20초 |
| 프린트 크기와 자리 | `python drape/print_check.py <name> [--json out]` → 면마다 프린트별 폭·높이·가운데선·목·밑단 차이와 한도. `gates.py quality`가 품질 검사 뒤에 부르고, 불합격이면 공개가 막힌다. 사진 축척이 치수표와 5 % 넘게 다르면 재지 않는다(긴 소매가 몸통 옆에 붙은 사진은 판매자 소매길이와 사진의 어깨점–소매 끝 길이로 대조: 니트); 소매가 붙었는지는 `laid_sleeves.py`, 부풀려 찍은 옷은 어깨가 표와 5 % 안일 때 길이의 축척으로: `in_round.py`). 색 차이 25와 20에서 모두 읽는다. 옷 색에 가까운 프린트가 사진에만 있으면 못 잡는다(알려진 한계, LOG 2026-12-20) |
| 6방향 한 화면 | 뷰어 서버에서 `viewer/sheet.html?m=<뷰어 이름>` (앞·양옆·뒤·목어깨 위 2장) | - |
| 한 번에 (사진 → 3D) | `python drape/make_garment.py products/m<id>:<사이즈> [products/m<id>:<사이즈> ...]`: 옷마다 1단계, 통과한 옷을 Kaggle 한 번에 묶어 천 계산, 도장 확인을 통과한 결과로 3단계. 옷마다 결과 한 줄. 1단계에서 멈춘 옷은 report.json을 본다. Kaggle 할당이 모자라면 계산 없이 멈추고 Colab용 파일만 남는다 | 한 벌 약 15분(GPU 7분, 기계 기다림 1~10분) |
| 천 계산 (Kaggle, 자동) | `python drape/gpu/kaggle_run.py m<id>:<원단> [m<id>:<원단> ...]`: 올리기, T4에서 차례로 계산(상한은 벌 수에 맞춘다: 한 벌 24분, 세 벌 68분), 받기, 도장 확인까지. exit 0이면 줄 끝의 경로를 `--result`로. exit 3이면 오늘 Kaggle 할당이 모자라니 Colab(아래)으로. 할당은 `python drape/gpu/gpu_budget.py`(주 시간을 남은 날로 나눔, 안 쓴 시간은 뒤로 넘어감). 두 벌을 동시에는 못 돌린다: 계산기가 한 기계에 하나만 허락한다 | 한 벌 약 7분 + 기계 기다림 1~10분, 묶어 보내면 준비는 한 번 |
| 천 계산 (Colab T4, Kaggle 할당이 모자랄 때) | 1단계가 찍은 파일과 줄. 손으로 할 때는 아래 "Colab에서 천 계산" | 티·니트 한 벌 15분쯤(구김까지) |
| GPU 결과로 이어서 만들기 | `python drape/product_build.py products/m<id> "<size>" --result ~/Downloads/m<id>_worn.npz` | 한 벌 55초, 두 벌 함께 2분(단계마다 초가 찍힌다) |
| **고친 것이 나아졌나 (점수보다 먼저)** | 옷을 고쳤으면 3단계가 부른다: `python drape/pair.py compare <이름>` → 브리프를 **opus**에게 → `pair.py answer <이름> <답.json>`. 이긴 뷰가 진 뷰보다 많을 때만 새 옷이 남는다. 파일을 옮기지 않는 실험은 `pair.py make <이름> <옛 view_1..6.png 폴더> <새 뷰어 이름>`. 묻지 않고 간직하려면 `pair.py keep <이름>`(품질 검사를 통과한 옷만). 새 옷을 포기하고 옛 옷으로 돌아가려면 `pair.py back <이름>`. sonnet은 자리(왼쪽)만 보고 답해서 안 쓴다. 빛·색을 조금 바꾼 것은 opus도 못 가른다(6장 모두 같음) | 그림 40초 |
| 속성 테스트 | `python gates.py tests`. 무엇을 돌리는지는 `gates.py`의 TESTS, 시험마다 무엇을 보는지는 그 파일 첫머리에 있다 | 각 1분 안 |

새 결함이 보이면 quality_gate에 항목을 먼저 넣고, 겹침은 "모서리와 삼각형이 그래프에서 몇 칸 떨어져 있나"부터 센다(1~2칸이면 접힘, 멀면 층 통과, 시작과 같은 모서리면 시작 엉킴).

### Colab에서 천 계산 (이 PC에는 GPU가 없다)

계산기: ppf-contact-solver(ZOZO, Apache-2.0, 릴리스 2026-12-11-12-23). 모든 스텝이 뚫림 없음을 보장한다(CCD + 배리어). T4로 충분(드라이버 580 이상, CUDA 13).

1. Colab 노트북(T4). 처음 한 번: 리눅스 릴리스 tgz를 `/content/ppf/`에 풀고 sha256 `5aa25047…e760b09a` 확인. 계산기의 `python/bin/python3`로 돌리고, 결과는 그 폴더 안에만 쓸 수 있다(밖에 쓰면 PermissionError) → 끝나면 `/content`로 복사. 이어서 `python3 build_solver.py /content/ppf/<푼 폴더>`(약 10분, 세션마다 한 번): 공개판은 단계마다 천의 원래 크기를 시작 자세로 새로 잡는다. 우리 판은 패턴(UV)으로 잡는다. 안 하면 시험과 옷 계산이 멈춘다. 만들어 둔 것은 이 PC의 `drape/gpu/results/solver_rest_from_uv.tgz`(실행 파일 + `rest_from_uv.txt`, git 제외)에 있다. 다음 세션에 이걸 올려 `target/cuda/release/`에 풀면 10분을 아낄 수 있을 것이다(라이브러리 경로가 빌드 폴더를 가리켜 `LD_LIBRARY_PATH`가 필요할 수 있음, 아직 해 보지 않음).
2. `/content`에 올린다: `drape/gpu/*.py`, `drape/quality_gate.py`, `drape/fabrics.json`, `drape/gpu/seddi_other_jerseys.json`, `drape/gpu/jobs/m<id>.npz`. 올라가는 표시가 끝난 뒤에 실행한다(먼저 실행하면 옛 파일로 돈다).
   아래 3, 4는 늘 `host.sh`로 돌린다(`bash host.sh tests`, `bash host.sh garment m<id> <원단>`). 구김의 몫을 계산기에 잇는 것이 그 안에 있고, 없으면 `ppf_crumple.py`가 멈춘다. 한 번에 한 벌.
3. 시험: `ppf_tests.py test 0`, `test 1`, `FAULT=bend … test 0`, `FAULT=stretch … test 0`, `FAULT=rest`, `memory`, `hem … test 0` → 출력의 EVIDENCE 줄까지 저장해 `python gates.py gpu <파일>`.
4. 옷: `ppf_garment.py m<id>.npz <원단> m<id>_worn.npz` (봉제 → 솔기 붙이기 → 입고 팔 내리기 → 고운 메쉬로 가라앉히기). 이어서 `ppf_crumple.py`(같은 인자): 공으로 뭉쳤다가 다시 입는다. 접힌 자국을 얼마나 남길지는 상품의 `worn.json`에 적은 `"creases"`(0~1, 착용 사진과 우리 그림의 잔주름을 `exp/foldmap.py`로 재서 정한다. 다린 옷은 작고 구겨진 옷은 크다), 사진이 없으면 `MEMORY`. `ppf_view.py <job> <결과> <그림>`으로 Colab에서 바로 본다.
   한 번에 계산 하나만 돈다("Another solver is running"): 시험과 옷을 동시에 시작하지 않는다. 셀이 도는 동안 진행은 왼쪽 아래 "터미널"에서 `log_m<id>_worn.txt`로 본다.
5. 결과를 받아(`files.download`; 크롬이 두 번째 파일부터 "여러 파일 다운로드" 허용을 묻는다, 사용자가 누른다) `--result`로 이어서 만든다.

**Colab 한도가 끝나면 Kaggle** (T4 x2, 드라이버 580·CUDA 13.0 확인, 주 30시간, 화면 오른쪽 "Session options → Accelerator → GPU T4 x2"). Colab이 다시 GPU를 주면 Colab으로 돌아간다.

1. 올리기: 1단계가 만든 `drape/gpu/_up/m<id>.zip` 하나를 `Upload → New Dataset`에, Private(이름은 찍힌 줄과 같게 `m<id>`, 노트북에는 Add Input에서 더한다). `/kaggle/input/datasets/<계정>/<이름>/`에 풀려 있다.
2. **코드 칸**(왼쪽에 `[ ]`가 보이는 칸) 하나에 한 줄: `!cp -r /kaggle/input/datasets/<계정>/<이름> /content/j && cd /content/j && bash host.sh setup && bash host.sh garment m7779210 WOOL-MILANO && bash host.sh tests` (한 벌 15분, 시험 7개 6분). Colab에서도 같은 스크립트를 쓴다.
   `host.sh`가 대신 챙기는 것: 릴리스 해시 확인, 우리 빌드 덮기, `LD_LIBRARY_PATH`에 bin을 **더하기**(바꾸면 nvidia-smi가 죽는다), T4가 두 장이라 `CUDA_VISIBLE_DEVICES`를 UUID로 하나 고르기. 이게 빠지면 계산기가 말없이 우리 수정이 없는 CPU판으로 돌아간다(ppf_cloth.usable이 막는다).
   같은 옷을 다시 돌리면 앞 결과가 지워진다(실패해도). 좋은 결과는 먼저 내려받는다. 멈추면 그때까지의 프레임 `_worn_sew_film.npz`(봉제), `_worn_film.npz`(입히기)가 남아 어느 봉제선이 열렸는지 볼 수 있다.
3. 결과(`*_worn.npz`, `*_worn_film.npz` 입히는 장면, `gpu_evidence.txt`)는 `/kaggle/working`에 나온다. 오른쪽 Output에서 파일의 ⋮ → Download. 끝나면 전원 단추로 세션을 끈다(켜 둔 시간도 한도에서 빠진다).

무료 한도 (2026-12-12~13에 겪은 것)

- Colab: 5시간 반쯤 쓰고 소진됐고, 22시간 뒤에 다시 되는 것을 확인했다(언제부터 됐는지는 모름).
- Kaggle: 주 30시간. 옷은 한 벌씩 차례로 돌린다. 계산기의 파이썬 껍데기가 동시에 도는 두 번째 계산을 거절한다(`Utils.busy`, `Session.other_solvers`).
- 둘 다 막히면 Lightning AI, 그다음 Paperspace. 무료 기계만 쓰고 끝나면 끈다. 2026-12-13에는 둘 다 못 썼다: Lightning은 무료 크레딧이 0, Paperspace는 무료 GPU가 만석이었다.

| 배운 것 (2026-12-12) | |
|---|---|
| 봉제선이 톱니처럼 선다 | 앞판과 뒤판 삼각형의 앞면이 반대면 평평한 솔기가 "180도 접힘"으로 계산되어 굽힘 힘이 접는다. `garment_steps.Cloth`가 맞추고 확인한다 |
| 겨드랑이가 뭉친다 | 시작할 때 소매 앞뒤 판 사이에 몸통 천이 있으면 겨드랑이 솔기가 닫히지 못한다. `pack_job.py`가 소매를 몸통 옆에서 시작한다 |
| 소매 위 봉제선이 안 닫힌다(seams open) | 위 봉제선이 닫히기 전에 암홀 봉제선이 소매를 끌어내려 팔 밑으로 들어간 것. `gpu/wrap_sleeve.py`가 소매를 팔에 둘러 위 봉제선을 거의 닫고 시작한다. 어디가 열렸는지는 같이 내려오는 `<이름>_worn_sew_film.npz`로 본다 |
| 소맷부리 솔기가 안 닫히거나 몸을 문다 | 봉제할 때 손이나 팔이 열린 솔기보다 낮은 것. `wrap_sleeve.py`가 GPU 파일을 만들기 전에 재고(0 cm 아래면 멈춤), `garment_steps.caught`가 봉제 직후에 본다 |
| 어깨 끝이 모나게 솟는다 | 소매산을 본다(긴 소매 드롭숄더는 5~9 cm, 반팔 티는 사진에서 12~14 cm). 사진에서 소매가 접힌 자리를 겨드랑이로 읽으면 세 배로 커진다 |
| 긴 소매가 부풀고 겨드랑이 뒤에 천이 늘어진다 | 소매폭을 본다. `armhole_seam.py`가 뒷면 사진에서 소매가 넓어지는 선과 어깨 봉제선을 읽고, 둘이 만나는 점을 겨드랑이로 보아 `chart.json`의 `소매폭`과 `소매산`에 넣는다. 둘 중 하나가 안 보이면 읽지 않고 평소 비율로 자른다(report에 이유가 남는다) |
| 고운 메쉬로 바로 봉제하면 6분에 한 땀이 걸려 안 닫힘 | 거친 메쉬로 봉제·착용, 고운 메쉬는 그 모양을 패턴 좌표로 이어받아 가라앉힌다 |
| SEDDI 굽힘 계수 → 교과서 굽힘 | ×4.5 (다른 저지 13종으로 골랐고, 우리가 쓰는 5종으로 확인: 평균 오차 4점) |

## 절차 (결함은 사용자가 보기 전에 우리가 먼저 잡는다)

맨 위의 세 단계를 돈다. 앞 단계가 통과하지 않으면 다음으로 가지 않고, 3단계가 통과하기 전에는 보여 주지 않는다.

1. 만들기. 새 몸은 `python drape/smooth_body.py runs/<몸> runs/<몸>_am30 runs/<몸>_down`으로 먼저 매끈하게 한다(원래 몸은 면이 2 cm라 천이 그 모서리를 그대로 탄다). 옷은 `runs/model160a_s*`에 입힌다(팔을 늘어뜨린 160 cm, 2026-12-15부터. `model160h_s*`는 아래팔이 8 mm 짧은 첫 판이며 지금 보이는 니트만 입고 있다). GPU로 올라가는 것은 만들어 낸 몸(`runs/model*`, `runs/proxy*`)뿐이고, 사람에게서 잰 몸이면 파일을 만들지 않는다.
2. 계산. 원단은 fabrics.json의 실측값 그대로. 주름을 펴거나 만드는 단계는 없다.
3. 판정. 결함 검사 → 옛 옷과 나란히 비교. 겉모습 단계(텍스처)는 모양을 바꾸지 않는다. `viewer/sheet.html?m=<이름>`의 6방향은 우리도 본다.
4. 내보내기 직전에만: `gates.py pack`의 그림을 이 프로젝트를 모르는 심사위원 둘(opus 1, sonnet 1)이 판정한다.
   - 착용 사진: `products/<이름>/worn.json`에 고른 사진(`{"worn": ["src/..."], "_by": "누가 언제"}`)을 적는다. 페이지에 없으면 `{"worn": [], "_none": "왜 없는지"}`(20자 이상). 손으로 넘긴 사진은 받지 않는다.
   - 묶음은 저장소 밖 `~/bodyscan_judge/<이름>/<심사위원>/`에 생긴다. 심사위원마다 폴더가 따로 있고 그림은 같다(한 폴더를 같이 쓰면 한 심사위원이 그 폴더에 남긴 메모가 다른 심사위원에게 간다). 저장소 안에 두면 그림을 여는 순간 이 저장소의 CLAUDE.md가 따라 들어간다.
   - 심사위원은 작업 폴더가 자기 묶음 폴더인 **새 세션**이어야 한다. 이 세션이 부른 서브에이전트는 언제나 메모(MEMORY.md)를 받는다(지난 심사위원 기록 34개 모두).
   - 부르는 법(2026-12-20): 그 폴더에서 `claude -p "<브리프 그대로>" --model opus --allowedTools Read`(sonnet 자리는 `--model sonnet`). 기록은 `~/.claude/projects/<폴더를 - 로 바꾼 이름>/*.jsonl`에 생긴다. 명령줄 claude는 사용자가 로그인해 두어야 한다.
   - 답은 심사위원의 대화 기록(.jsonl)으로만 넣는다: `python gates.py verdict <이름> <기록.jsonl>`. 첫 메시지가 그 심사위원의 브리프 그대로인지(앞에 아무것도 없어야 한다. 다른 세션에서 시작한 세션은 앱이 "Linked sessions now" 알림을 앞에 붙이므로 심사위원이 될 수 없다. 사용자가 새로 연 세션이어야 한다), 브리프 뒤에 누가 말을 덧붙이지 않았는지, 메모 줄이 어디에도 없는지, 모델이 하나인지(opus/sonnet 자리대로) 검사하고 모델 이름을 남긴다(`drape/judge_record.py`). 어긴 기록의 "보여 주지 않겠다"는 거절로 세고, "보여 주겠다"는 받지 않는다. 묶음 폴더의 그림이 바뀌면 답을 받지 않는다.
   - 합격에 세는 답은 지금 옷·페이지·착용 사진에 대한 opus 1, sonnet 1의 답뿐이다. 거절은 누가 했든 센다.

규칙
- 사람이 새 종류의 결함을 찾으면: 먼저 `quality_gate.py`에 그 결함을 잡는 검사를 넣고(기존 결과에서 FAIL이 나오는지 확인), 그다음에 고친다. 한도는 조이기만 한다.
- 증상을 덧대기 전에 묻는다: 이 종류 전체를 없애는 더 쉬운 길(도구·단계 교체)이 있는가. 예: 겹침을 막는 장치를 하나씩 더하던 자체 계산기 → 뚫림이 없다고 보장하는 공개 계산기.
- 실험은 거친 메쉬(`SP_CM=1.5`, 1회 3~5분)로 방향을 정하고, 정한 설정만 고운 메쉬(`SP_CM=0.5`)로 돌린다.
- 숫자가 원인을 못 가르면 바로 6방향 화면을 본다(숫자만 보고 1시간을 쓴 적 있음).

| 검사 | 무엇 | 한도 |
|---|---|---|
| stretch | 천 길이가 패턴과 다른 정도(99번째 백분위) | 10 % |
| crossing | 천이 천을 뚫은 모서리 수 | 0 |
| in_body | 몸 안으로 들어간 점 | 0 |
| crease | 75도 넘게 꺾인 모서리 비율 | 0.5 % |
| seam_fold | 솔기에서 꺾인 각(90번째 백분위) | 40도 |
| spike | 밑단·소매끝·목선이 패턴보다 45도 넘게 꺾인 점 | 0 |
| notch | 패턴 자체에 파인 V(두 판이 만나는 열린 가장자리) | 0 |
| tex_stain | 원단 색에서 벗어난(CIEDE2000 4 초과, 5 mm 평균) 면적. 사진의 그늘이 무늬로 칠해진 것을 잡는다. 무지 옷 기준, 프린트 옷은 한도를 따로 정한다 | 1 % |
| tex_shade | 텍스처 색이 몸통의 가운데 색에서 벗어난 정도(2 cm 평균, 95번째 백분위). 사진의 그늘이 줄무늬로 칠해진 것을 잡는다 | 6 |
| tex_stretch | 텍스처가 한쪽으로 1.6배 넘게 늘어난 면적(1.6배 아래는 못 잡는다) | 3 % |
| seam_open | 벌어진 솔기 | 0.1 cm |
| off_body | 천이 몸에서 떨어진 거리 | 15 cm |
| turned_up | 밑단이나 소매끝이 1~10 cm 뒤집혀 접힌 비율 | 5 % |
| fabric | 원단 값이 실측표 그대로인가 | 아니면 탈락 |
| body | 이 옷을 입힌 그 몸으로 검사하는가 | 아니면 탈락 |
| size | 계산에 쓴 메쉬의 치수와 사이즈표의 차이. 왼쪽과 오른쪽을 따로, 소매통·목도 | 1 cm |

crease, seam_fold, spike와 shear(실이 비틀린 각. 5도 아래면 종이처럼 뻣뻣하다)는 주름에 관한 것이라 적기만 하고 막지 않는다(`quality_gate.py`의 LOOK).
옷과 같은 색이고 밝기만 조금 다른 프린트는 어떤 검사도 못 잡는다. 사진과 나란히 보는 심사위원이 마지막 확인이다.

### 겉모습을 고칠 때 (2026-12-13)

- 기준은 진짜 착용 사진이다. 상품 페이지에 그 옷을 입은 사진이 있으면 밝기 분포·알갱이·같은 밝기에서의 색을 숫자로 맞춘다.
- 고친 것이 정말 나은지는 점수가 아니라 나란히 비교로 정한다: 3단계가 그렇게 한다. 이기지 못하면 옛 옷이 돌아온다. 숫자가 맞아도 진 적이 있다(천의 얼룩, 0승 6패).
- 천 계산은 Colab T4에서 한 벌에 6~7분(바느질 1 + 입히기 2.3 + 내려앉기 3.3분), 2026-12-22부터 구김과 다시 입기까지 15분쯤. 전에는 11분.
- 이 PC는 메모리가 16 GB라 리뷰 에이전트와 전체 시험을 함께 돌리지 않는다.

## 다른 파일

- `STATUS.md`: 지금 상태, 알려진 문제, 다음 할 일. 한 화면을 넘기지 않고, 상태가 바뀔 때마다 고친다.
- `drape/LOG.md`: 날짜 순서의 기록. 새 발견은 맨 아래에 붙인다.
- `trust-ledger.md`: 무엇을 믿어도 되나.
