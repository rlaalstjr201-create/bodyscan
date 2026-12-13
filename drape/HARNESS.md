# 피팅 하네스

옷을 입혀 볼 때는 손으로 단계를 치지 말고 여기 있는 명령을 쓴다. 같은 손작업을 두 번 하게 되면 그 작업을 이 하네스에 옮기고 이 파일을 고친다.
작업 폴더는 `bodyscan/`. 기록은 `reports/Fable 연구 계획 검토.md`.

## 명령

| 하려는 일 | 명령 | 시간 |
|---|---|---|
| **상품 → 인벤토리 (자동, 상의)** | ① 사용자 크롬에서 상품 페이지 열고 `drape/musinsa_read.js`를 실행해 `products/m<id>/page.json` 저장(DOM만; 무신사 API·curl 금지) ② `python drape/product_build.py products/m<id> <size>` → 이미지 받기 → 평면 앞·뒤 고르기 → 기준점(비전, 두 크기로 물어 0.5 cm 안 일치만) → 차트 → 암홀 2단계 → 시뮬 → 텍스처 → `viewer/m<id>.html` → `products/inventory.json`. 결과 `report.json`: 검사 하나라도 실패면 status review. 비전 없이 시험: `--front --back --points <정답 점>` | 5~10분 |
| 상품 → 인벤토리 (하이브리드, 비전 API 없이) | `python drape/product_build.py products/m<id> "<size>" --hybrid` (통과한 비전 모델이 없으면 자동). 1회차: `claude/pick.png`·`claude/*.png` 타일과 `claude/todo.json`을 쓰고 review로 멈춤 → 세션의 Claude가 넓은 그림부터 보고 `pick_claude.json`·`points_claude.json`(`_image` 필수)을 씀 → 2회차가 끝까지. DeepFashion2(`models/deepfashion2`, 비상업) 윤곽 점 + 립 결(rib_detect) + Claude 판독. 성공 기준: `drape/SUCCESS.md` | 1회차 1분, 2회차 5~10분 |
| 패턴을 평면 사진에 겹쳐 보기 | `python drape/flat_compare_top.py drape/m<id>.json products/m<id>/chart.json <size키> <앞 사진> <out.png>` (원형 목은 직선으로 그려짐) | 2초 |
| 립·윤곽 도우미 성질 검사 | `SEED=n python drape/test_rib_edge.py` | 1분 |
| 정답 점 검사 (벤치·시험 전에) | `python drape/test_truth_points.py`: 윤곽 점은 그림자 뺀 옷 가장자리 0.3 cm 안, 모서리는 윤곽 꺾임 0.3 cm 안. 새 정답 파일을 만들면 반드시 | 5초 |
| 비전 모델 자격 시험 | `python drape/vision_bench.py <제공자>:<모델>` (제공자·키: `drape/FREE_VISION_KEYS.md`, OpenRouter는 `:free`만). 정답 `products/*/landmarks_truth.json` 모든 점 0.5 cm 안이면 `drape/vision_models.json` 허용 목록에. 혼잡(503)·한도(429)는 판정 안 함. 키: `~/.config/bodyscan/keys.env`(GEMINI_API_KEY), OpenRouter는 `~/agentjrny/.env` | 모델당 2~5분 |
| 치수표 한 벌을 처음부터 입혀 사진과 대조 (상의·바지) | `bash drape/fit.sh <chart.json> <size> <name> [옵션]` | 40~60초 (+렌더 20초) |
| 한 옷을 여러 체형에 (3개 동시) | `bash drape/fit_bodies.sh <chart.json> <size> <name> runs/proxy167 runs/proxy_short155 ... -- [옵션]` | 4체형 110~160초 |
| 이미 입힌 옷을 다른 체형으로 훑어보기 | `bash drape/refit_body.sh <name> <입힌 결과 폴더> <원래 몸(팔 내림)> <새 몸(팔 내림)> <새 결과 폴더>` | 16초 |
| 새 체형 만들기 | `python drape/make_proxy_body.py runs/proxy167 runs/proxy_<이름> <키 cm> <가슴 cm>` 뒤에 `pose_body.py`로 `_am30`(-30), `_down`(30) | 1분 |
| 바지 위에 상의 입히기 | `python drape/dress_body.py <바지 draped.npz> <몸_down> <새_down> <몸> <새> <몸_am30> <새_am30>` 뒤에 `fit.sh <상의 chart> <size> <name> BODY=<새_am30> BODY_MID=<새> BODY_DOWN=<새_down>` | 10초 + 1분 |
| 3D 뷰어(돌려 보기, 여유 색) | `python drape/export_viewer.py viewer/<이름>.html <몸 fitted.npz> [신발.npz] "<draped>:<이름>:denim\|r,g,b[:<box_mesh>]" ...` (미리보기 서버 viewer, 8765) | 30초 |
| 그림 나란히 놓기 | `python drape/side_by_side.py <out.png> <그림::캡션> ...` (캡션에 공백 금지) | 1초 |
| 입히기가 깨질 때 중간 프레임 보기 | `fit_tee.sh ... SNAP=2,10,22` 뒤에 `python drape/snap_view.py <결과 폴더> <BODY> <name>` | |
| 상의 패턴을 평면 사진에 겹치기 | `python drape/flat_compare_top.py <패턴 json> <chart.json> <size> <평면 앞 사진> <out.png>` | 2초 |
| 겉모습(Gemini) 모양 판정 | 흰 모양 렌더 + 마스크 렌더(`render_cycles.py`, 출력은 절대경로) → Gemini 큰 보기 캡처 → `[AI_TOP=yellow\|burgundy] python drape/ai_fit_check_outfit.py <out> <캡처.jpg> <label> [<옷 맨위 cm> <맨아래 cm>]` (높이별 폭 차, 중앙값 뺀 뒤 1 cm) | 3초 |
| 결과 육안 검수(판정만) | 서브에이전트 `fit-inspector` (`.claude/agents/fit-inspector.md`, sonnet): 결과 그림·상품 사진·치수표·출력 수치를 주면 항목별 PASS/FAIL | 30초 |
| 겉모습을 3D에 (기본, 상품 사진에서) | 사진 위 기준점을 `products/<옷>/flat_points.json`에 적고 `python drape/flat_texture.py <draped> <pattern.json> products/<옷> <out>/flat/<이름>` → `export_viewer.py ... "<draped>:<이름>:tex=<png>;<_uv.npz>"`. AI 투영(아래 줄)은 그늘·안 보인 곳 번짐 때문에 3D엔 쓰지 않음 | 2초 |
| 겉모습(Gemini)을 3D 뷰어에 입히기 | ① `VIEWS=front,back,az90,az270` 흰 렌더 + 마젠타 마스크 렌더(절대경로) ② 뷰마다 Gemini(앞은 상품 평면 사진, 뒤·옆은 앞·뒤 결과도 같이 줌, "고른 조명") → `VIEW=<뷰> ai_fit_check_outfit.py`로 모양 확인(`<label>.png`가 그 뷰 그림) ③ `python drape/bake_views.py <draped> <몸 fitted> <out>/bake/<이름> <그림>@<az>@170,290,730,1250@<마스크 렌더> ...` ④ `export_viewer.py ... "<draped>:<이름>:tex=<png>;<_uv.npz>"` | 렌더 2분, Gemini 뷰당 1분, 굽기 9초 |
| 라벨·로고 자리 표시 | `python drape/label_guide.py <draped> <pattern.json> <패널> <가운데에서 cm> <목옆점 아래 cm> <폭> <높이> <흰 렌더 crop> <out.png> [az] [crop]` → 회색 상자를 그린 그림을 Gemini에 "상자를 라벨로" | 1초 |
| 겉모습 판정 기준 | `ai_fit_check_outfit.py`의 keep = 윤곽 거리 p95(양방향 각각) ≤ 1.0 cm. 줄 폭은 참고용. 상의만이면 4·5번째 인자(맨 위·맨 아래 cm) 필수. 시험 `python drape/test_outline.py` | 1초 |

옵션 설명은 각 스크립트 머리말에 있다. `fit_tee.sh`는 `fit.sh`의 옛 이름이다(그대로 동작).

- 옷 종류는 치수표의 `"category"`로 정한다. `"bottom"`이면 바지(`make_pants.py std` → `prep_panels.py`로 몸에 감기 → 허리 밴드를 몸에 고정), 그 밖은 티·맨투맨. 바지 허리는 `"waist"`로: `"elastic"`(밴딩, 윗단 고정), `"fixed"`(청바지: 아무것도 안 잡고 허리 고리로 몸에 걸림). 키가 없으면 예전 방식(밴드를 몸에 고정).
- 단계마다 재료가 바뀌었을 때만 다시 한다("reused"로 표시). 패턴은 치수표와 `make_*.py`, 감기 전 삼각망은 패턴, 몸에 세운 메시(`out_<이름>/box_mesh.npz`)는 몸·시보리 설정·`prep_*.py`가 바뀌면. `FORCE=1`은 전부 다시.
- `RENDER=0`: Cycles 렌더 없이 시뮬이 내는 앞·옆 그림으로 대조(체형 비교는 기본이 이것).
- 결과 폴더마다 메시가 따로 있어 여러 체형을 동시에 돌릴 수 있다. `pose_body.py`는 `ARM_AXES='{"upperarm01.L":[1,1],"upperarm01.R":[1,-1]}'`와 `PYTHONPATH=.pylib`가 필요하다.

### 마무리·검사 명령 (2026-12-12)

| 하려는 일 | 명령 | 시간 |
|---|---|---|
| 품질 검사 (보여 주기 전) | `python drape/quality_gate.py <name> <draped.npz> <body fitted.npz> [tex_uv.npz] [--json out.json]` → 항목별 ok/FAIL과 가장 나쁜 곳의 좌표·판 이름. product_build가 자동으로 돌리고 `evidence/quality_<name>.json`에 남긴다 | 20초 |
| 6방향 한 화면 | 뷰어 서버에서 `viewer/sheet.html?m=<뷰어 이름>` (앞·양옆·뒤·목어깨 위 2장) | - |
| 천 계산 (Colab T4) | 아래 "Colab에서 천 계산" | 티·니트 한 벌 6~7분 |
| GPU 결과로 이어서 만들기 | `python drape/product_build.py products/m<id> "<size>" --result ~/Downloads/m<id>_worn.npz` | 한 벌 55초, 두 벌 함께 2분(단계마다 초가 찍힌다) |
| **고친 것이 나아졌나 (점수보다 먼저)** | `python drape/pair.py make <이름> <옛 view_1..6.png 폴더> <새 뷰어 이름>` → 나온 브리프를 **opus** 에이전트에게 그대로 → `python drape/pair.py answer <이름> <답.json>`. 이긴 뷰가 진 뷰보다 많을 때만 남긴다. sonnet은 자리(왼쪽)만 보고 답해서 안 쓴다. 빛·색을 조금 바꾼 것은 opus도 못 가른다(6장 모두 같음) | 그림 40초 |
| 속성 테스트 | `python gates.py tests` 가 전부 돌린다: `gpu/test_garment_steps.py`, `test_gates.py`(차단 장치 자체), `test_quality_gate.py`, `test_garment_box.py`, `test_sample_edge.py`, `test_rib_edge.py`, `test_inside_triangles.py`, `test_product_build.py`, `test_truth_points.py`. 겉모습: `test_flat_texture.py`(음영과 무늬 가르기), `test_cloth_pieces.py`(시보리·봉제선·라벨 조각), `test_open_sky.py`, `test_turned_edge.py`. 옷본: `test_make_tee.py`. 몸: `test_smooth_body.py`. 사이즈와 중간 단계의 실패: `test_size_chain.py`. 목록은 `gates.py`의 TESTS가 정본 | 각 1분 안 |

새 결함이 보이면 quality_gate에 항목을 먼저 넣고, 겹침은 "모서리와 삼각형이 그래프에서 몇 칸 떨어져 있나"부터 센다(1~2칸이면 접힘, 멀면 층 통과, 시작과 같은 모서리면 시작 엉킴).

### Colab에서 천 계산 (이 PC에는 GPU가 없다)

계산기: ppf-contact-solver(ZOZO, Apache-2.0, 릴리스 2026-12-11-12-23). 모든 스텝이 뚫림 없음을 보장한다(CCD + 배리어). T4로 충분(드라이버 580 이상, CUDA 13).

1. Colab 노트북(T4). 처음 한 번: 리눅스 릴리스 tgz를 `/content/ppf/`에 풀고 sha256 `5aa25047…e760b09a` 확인. 계산기의 `python/bin/python3`로 돌리고, 결과는 그 폴더 안에만 쓸 수 있다(밖에 쓰면 PermissionError) → 끝나면 `/content`로 복사. 이어서 `python3 build_solver.py /content/ppf/<푼 폴더>`(약 10분, 세션마다 한 번): 공개판은 단계마다 천의 원래 크기를 시작 자세로 새로 잡는다. 우리 판은 패턴(UV)으로 잡는다. 안 하면 시험과 옷 계산이 멈춘다. 만들어 둔 것은 이 PC의 `drape/gpu/results/solver_rest_from_uv.tgz`(실행 파일 + `rest_from_uv.txt`, git 제외)에 있다. 다음 세션에 이걸 올려 `target/cuda/release/`에 풀면 10분을 아낄 수 있을 것이다(라이브러리 경로가 빌드 폴더를 가리켜 `LD_LIBRARY_PATH`가 필요할 수 있음, 아직 해 보지 않음).
2. `/content`에 올린다: `drape/gpu/*.py`, `drape/quality_gate.py`, `drape/fabrics.json`, `drape/gpu/seddi_other_jerseys.json`, `drape/gpu/jobs/m<id>.npz`. 올라가는 표시가 끝난 뒤에 실행한다(먼저 실행하면 옛 파일로 돈다).
3. 시험: `ppf_tests.py test 0`, `test 1`, `FAULT=bend … test 0`, `FAULT=stretch … test 0`, `FAULT=rest … test 0` → 출력의 EVIDENCE 줄까지 저장해 `python gates.py gpu <파일>`.
4. 옷: `ppf_garment.py m<id>.npz <원단> m<id>_worn.npz` (봉제 → 솔기 붙이기 → 입고 팔 내리기 → 고운 메쉬로 가라앉히기). `ppf_view.py <job> <결과> <그림>`으로 Colab에서 바로 본다.
   한 번에 계산 하나만 돈다("Another solver is running"): 시험과 옷을 동시에 시작하지 않는다. 셀이 도는 동안 진행은 왼쪽 아래 "터미널"에서 `log_m<id>_worn.txt`로 본다.
5. 결과를 받아(`files.download`; 크롬이 두 번째 파일부터 "여러 파일 다운로드" 허용을 묻는다, 사용자가 누른다) `--result`로 이어서 만든다.

**Colab 한도가 끝나면 Kaggle** (T4 x2, 드라이버 580·CUDA 13.0 확인, 주 30시간, 화면 오른쪽 "Session options → Accelerator → GPU T4 x2"). Colab이 다시 GPU를 주면 Colab으로 돌아간다.

1. 올리기(`gpu/host.sh` 포함, zip은 git에서 빠지는 `drape/gpu/_up/`에 만든다; 이름은 `ppfjob one, two …`, 노트북에는 Add Input → Your Work + Datasets): `Upload → New Dataset`에 zip 하나(위 2번 파일들 + `results/solver_rest_from_uv.tgz`), Private. `/kaggle/input/datasets/<계정>/<이름>/`에 풀려 있다.
2. 칸 하나에 한 줄: `!cp -r /kaggle/input/datasets/<계정>/<이름> /content/j && cd /content/j && bash host.sh setup && bash host.sh garment m7779210 WOOL-MILANO && bash host.sh tests` (한 벌 3분, 시험 5개 4분). Colab에서도 같은 스크립트를 쓴다.
   `host.sh`가 대신 챙기는 것: 릴리스 해시 확인, 우리 빌드 덮기, `LD_LIBRARY_PATH`에 bin을 **더하기**(바꾸면 nvidia-smi가 죽는다), T4가 두 장이라 `CUDA_VISIBLE_DEVICES`를 UUID로 하나 고르기. 이게 빠지면 계산기가 말없이 우리 수정이 없는 CPU판으로 돌아간다(ppf_cloth.usable이 막는다).
3. 결과(`*_worn.npz`, `*_worn_film.npz` 입히는 장면, `gpu_evidence.txt`)는 `/kaggle/working`에 나온다. 오른쪽 Output에서 파일의 ⋮ → Download. 끝나면 전원 단추로 세션을 끈다(켜 둔 시간도 한도에서 빠진다).

| 한도 기록 | |
|---|---|
| 2026-12-12 18:41 | Colab 무료 GPU 소진("현재 Colab의 사용량 제한으로 인해 GPU에 연결할 수 없습니다"). 같은 날 13시쯤부터 썼다. 다시 주는 시각: 아직 못 쟀다 |
| 2026-12-12 22:07 | Colab 아직 GPU 없음(소진 3시간 26분 뒤). Kaggle로 돌림: 22시대 12분, 23시대 1회 |
| 2026-12-13 | Kaggle 00시대 1회(두 벌, 19분). Lightning·Paperspace 확인만 함: 아래 |
| 2026-12-13 02:41 | Colab 아직 GPU 없음(소진 8시간 뒤). Kaggle로 02~04시대 4회, 약 50분. 두 벌 동시 실행은 한 번 해서 티가 "sew: no result"로 실패(원인 확인 못 함). 차례로 돌린다 |
| 2026-12-13 14~16시 | Kaggle 약 8회(2시간 세션 하나). 두 벌을 동시에 돌리면 한쪽이 바로 멈추는 까닭을 찾음: 계산기의 파이썬 껍데기가 "다른 계산기가 돈다"며 두 번째를 거절한다(`Utils.busy`, `Session.other_solvers`). GPU마다 하나씩 돌리려면 이 둘을 비켜야 한다(아직 안 함) |
| 2026-12-13 16:40 | **Colab이 다시 T4를 준다**(소진 22시간 뒤에 확인; 언제부터인지는 모름). 17:45에 두 벌 계산 |

**그다음 Lightning AI, Paperspace** (사용자가 로그인해 둠. 순서: Colab → Kaggle → Lightning → Paperspace. 무료 기계만, 카드 없음, 끝나면 끈다)

| 곳 | 주소 | 2026-12-13에 본 것 |
|---|---|---|
| Lightning AI | platform.lightning.ai → My studios | 무료 요금제 "up to 30 credits"인데 잔액이 0.00. 크레딧이 들어와야 GPU를 켤 수 있다. 어떻게 들어오는지(전화 인증 등)는 확인 못 함 |
| Paperspace | console.paperspace.com → Notebooks | 무료 회원이 쓸 수 있는 것은 `Free-GPU`(8 GB, 최대 6시간) 하나인데 "temporarily at max capacity". `Free-P5000`·`RTX4000`·`RTX5000`·`A4000`은 이름만 Free이고 PRO(유료) 회원용. 우리 계산기가 이 기계(드라이버)에서 도는지는 안 해 봄 |

| 배운 것 (2026-12-12) | |
|---|---|
| 봉제선이 톱니처럼 선다 | 앞판과 뒤판 삼각형의 앞면이 반대면 평평한 솔기가 "180도 접힘"으로 계산되어 굽힘 힘이 접는다. `garment_steps.Cloth`가 맞추고 확인한다 |
| 겨드랑이가 뭉친다 | 시작할 때 소매 앞뒤 판 사이에 몸통 천이 있으면 겨드랑이 솔기가 닫히지 못한다. `pack_job.py`가 소매를 팔을 따라 밖으로 옮긴다 |
| 고운 메쉬로 바로 봉제하면 6분에 한 땀이 걸려 안 닫힘 | 거친 메쉬로 봉제·착용, 고운 메쉬는 그 모양을 패턴 좌표로 이어받아 가라앉힌다 |
| SEDDI 굽힘 계수 → 교과서 굽힘 | ×4.5 (다른 저지 13종으로 골랐고, 우리가 쓰는 5종으로 확인: 평균 오차 4점) |

## 절차 (2026-12-12 정립: 결함은 사용자가 보기 전에 우리가 먼저 잡는다)

옷 하나를 만드는 순서. 앞 단계가 통과하지 않으면 다음으로 가지 않고, 4번이 통과하기 전에는 보여 주지 않는다.

1. 패턴·치수: `product_build.py` (사이즈표 + 평면 사진). 통과: report.json의 checks.
2. 판 세우기(몸은 `runs/model160t_s*`: 원래 몸은 면이 2 cm라 천이 그 모서리를 그대로 탄다. 새 몸은 `python drape/smooth_body.py runs/<몸> runs/<몸>_am30 runs/<몸>_down`으로 먼저 매끈하게): product_build가 거친 것과 고운 것 두 메쉬를 몸 둘레에 세우고 `drape/gpu/jobs/m<id>.npz`로 묶는다.
3. 입히기: Colab에서 `ppf_garment.py`(위). 원단은 fabrics.json의 실측값 그대로. 주름을 펴거나 만드는 단계는 없다.
4. 품질 검사: `gates.py quality <name> <body>`(product_build가 부른다) 결함 항목 통과 → `viewer/sheet.html?m=<name>`의 6방향을 본다 → `gates.py pack`의 그림을 이 프로젝트를 모르는 에이전트가 판정한다.
5. 겉모습(텍스처, 나중에 생성 AI): 모양·사이즈는 3번까지에서 끝낸다. 겉모습 단계는 모양을 바꾸지 않는다.

규칙
- 사람이 새 종류의 결함을 찾으면: 먼저 `quality_gate.py`에 그 결함을 잡는 검사를 넣고(기존 결과에서 FAIL이 나오는지 확인), 그다음에 고친다. 한도는 조이기만 한다.
- 증상을 덧대기 전에 묻는다: 이 종류 전체를 없애는 더 쉬운 길(도구·단계 교체)이 있는가. 예: 겹침을 막는 장치를 하나씩 더하던 자체 계산기 → 뚫림이 없다고 보장하는 공개 계산기.
- 실험은 거친 메쉬(`SP_CM=1.5`, 1회 3~5분)로 방향을 정하고, 정한 설정만 고운 메쉬(`SP_CM=0.75`)로 돌린다.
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
| tex_stretch | 텍스처가 한쪽으로 1.6배 넘게 늘어난 면적(1.6배 아래는 못 잡는다) | 3 % |
| seam_open | 벌어진 솔기 | 0.1 cm |
| off_body | 천이 몸에서 떨어진 거리 | 15 cm |
| size | 계산에 쓴 메쉬의 치수와 사이즈표의 차이. 왼쪽과 오른쪽을 따로, 소매통·목도 | 1 cm |

crease, seam_fold, spike는 주름에 관한 것이라 적기만 하고 막지 않는다(`quality_gate.py`의 LOOK).
옷과 같은 색이고 밝기만 조금 다른 프린트는 어떤 검사도 못 잡는다. 사진과 나란히 보는 심사위원이 마지막 확인이다.

### 겉모습을 고칠 때 (2026-12-13)

- 기준은 진짜 착용 사진이다. 상품 페이지에 그 옷을 입은 사진이 있으면 밝기 분포·알갱이·같은 밝기에서의 색을 숫자로 맞춘다.
- 고친 것이 정말 나은지는 점수가 아니라 나란히 비교로 정한다: `python drape/pair.py make <이름> <옛 그림 폴더> <뷰어 이름>` → 답을 `pair.py answer`로 넣는다. 이기지 못하면 되돌린다. 숫자가 맞아도 진 적이 있다(천의 얼룩, 0승 6패).
- 천 계산은 Colab T4에서 한 벌에 6~7분(바느질 1 + 입히기 2.3 + 내려앉기 3.3분). 전에는 11분.
- 이 PC는 메모리가 16 GB라 리뷰 에이전트와 전체 시험을 함께 돌리지 않는다.

## 다른 파일

- `drape/BASELINES.md`: 지금 기준값(천 강직도 등)과 회귀 확인 표. 입히기 코드나 기준값을 바꾸면 이 표의 옷을 다시 돌린다.
- `drape/LOG.md`: 알려진 문제와 진행 기록(옷마다 무엇이 막혔고 어떻게 풀었나). 새 발견은 여기 아래에 붙인다.

## 다음에 줄일 것 (시간 큰 순)

1. 시뮬과 렌더를 Blender 한 번 실행으로 합치기(시작 6초 + 장면 준비를 아낌).
2. 동시 실행 개수(`JOBS`)를 2·4로 재서 고르기.
3. `refit_body.sh`를 `fit_bodies.sh`의 빠른 모드로 넣기(체형 훑어보기 16초).

끝난 것: 결과 폴더별 메시와 동시 실행, 체형만 바뀔 때 패턴 재사용, 체형 비교는 미리보기 그림만(2026-12-09).
