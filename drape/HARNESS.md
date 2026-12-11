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
| 품질 검사 (보여 주기 전) | `python drape/quality_gate.py <name> <draped.npz> <body fitted.npz> [tex_uv.npz] [--json out.json]` → 항목별 ok/FAIL과 가장 나쁜 곳의 좌표·판 이름. product_build가 자동으로 돌리고 `products/<id>/gate.json`에 남긴다 | 20초 |
| 6방향 한 화면 | 뷰어 서버에서 `viewer/sheet.html?m=<뷰어 이름>` (앞·양옆·뒤·목어깨 위 2장) | - |
| 솔기 붙여 마무리 | `MOVE=80 STEPS=150 BEND_CM=4 python drape/finish_weld.py <out>/snap_058.npy "<am30 몸>;<끝 자세 몸>" <out>/draped.npz` (product_build가 자동). 방향은 `SP_CM=1.5` 거친 메쉬로 1분에 먼저 본다 | 0.75 cm 메쉬 6~8분 |
| 속성 테스트 | `python drape/test_finish_weld.py`, `test_sample_edge.py`, `test_relax_seams.py`, `test_rib_edge.py`, `test_inside_triangles.py`, `test_product_build.py`, `test_truth_points.py` | 각 1분 안 |

마무리 단계가 막는 것과 손잡이(`finish_weld.finish`): 이웃 칸 위로 접힘 `fold_deg`(70°), 접힌 능선끼리 통과 `edge_edge`, 시작부터 엉킨 곳 `untangle`, 천 간격 `SELF_MM`(2), 굽힘 `BEND_CM`, 무게 `RHO`, 솔기 뻣뻣함 `SEAM_STIFF`. 새 결함이 보이면 quality_gate에 항목을 먼저 넣고, 겹침은 "모서리와 삼각형이 그래프에서 몇 칸 떨어져 있나"부터 센다(1~2칸이면 접힘, 멀면 층 통과, 시작과 같은 모서리면 시작 엉킴).

## 절차 (2026-12-12 정립: 결함은 사용자가 보기 전에 우리가 먼저 잡는다)

옷 하나를 만드는 순서. 앞 단계가 통과하지 않으면 다음으로 가지 않고, 4번이 통과하기 전에는 보여 주지 않는다.

1. 패턴·치수: `product_build.py` (사이즈표 + 평면 사진). 통과: report.json의 checks.
2. 입히기: `fit.sh` (Blender, 솔기를 닫는 데까지만. `SNAP=58`로 팔 내리기 전 상태를 남긴다).
3. 마무리: `finish_weld.py` (솔기를 한 점으로 붙인 한 장의 천으로 팔을 내리고 가라앉힌다. 길이는 패턴 그대로, 굽힘은 원단의 굽힘 길이 BEND_CM, 솔기는 SEAM_STIFF배 뻣뻣).
4. 품질 검사: `quality_gate.py <name> <draped.npz> <body> [tex_uv.npz]` 전 항목 통과 → `viewer/sheet.html?m=<name>`의 6방향을 내가 직접 본다.
5. 겉모습(텍스처, 나중에 생성 AI): 모양·사이즈는 3번까지에서 끝낸다. 겉모습 단계는 모양을 바꾸지 않는다.

규칙
- 사람이 새 종류의 결함을 찾으면: 먼저 `quality_gate.py`에 그 결함을 잡는 검사를 넣고(기존 결과에서 FAIL이 나오는지 확인), 그다음에 고친다. 한도는 조이기만 한다.
- 증상을 덧대기 전에 묻는다: 이 종류 전체를 없애는 더 쉬운 길(도구·단계 교체)이 있는가. 예: 솔기 꺾임을 뷰어에서 문지르던 것(relax_seams) → 솔기를 붙여서 푸는 3번 단계.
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
| tex_stretch | 텍스처가 한쪽으로 1.6배 넘게 늘어난 면적 | 3 % |

## 다른 파일

- `drape/BASELINES.md`: 지금 기준값(천 강직도 등)과 회귀 확인 표. 입히기 코드나 기준값을 바꾸면 이 표의 옷을 다시 돌린다.
- `drape/LOG.md`: 알려진 문제와 진행 기록(옷마다 무엇이 막혔고 어떻게 풀었나). 새 발견은 여기 아래에 붙인다.

## 다음에 줄일 것 (시간 큰 순)

1. 시뮬과 렌더를 Blender 한 번 실행으로 합치기(시작 6초 + 장면 준비를 아낌).
2. 동시 실행 개수(`JOBS`)를 2·4로 재서 고르기.
3. `refit_body.sh`를 `fit_bodies.sh`의 빠른 모드로 넣기(체형 훑어보기 16초).

끝난 것: 결과 폴더별 메시와 동시 실행, 체형만 바뀔 때 패턴 재사용, 체형 비교는 미리보기 그림만(2026-12-09).
