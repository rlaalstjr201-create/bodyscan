# Trust ledger

## 교정 기록
| 날짜 | 영역 | 무엇을 교정했나 | 몇 번째 | 강제수단 | 실패를 보인 증거 |
|---|---|---|---|---|---|
| 2026-12-12 | 천 계산 | 옆구리가 평평하고 주름이 억지스럽다 (원단 값을 실측의 20~140배로 올려 검사를 통과시킴) | 1 | test: gpu/ppf_tests.py (교과서 공식 + 공개 원단, GPU), gpu/test_garment_steps.py, quality_gate fabric | 이전 계산기: 38° 처질 천이 1°, 원단 5종 오차 19점 |
| 2026-12-12 | 천 계산 | (스스로 찾음) SEDDI 드레이프 계수를 실험실 측정으로 잘못 알고 시험의 정답으로 씀. 시뮬레이션 값이었다 | 1 | doc: fabrics.json `_units`, 변환값은 쓰지 않는 원단으로 고름 | ppf_tests units: ×0.75 / ×2.25 / ×4.5 오차 8.8 / 7.1 / 1.4 |
| 2026-12-12 | 텍스처 | 사진의 그늘이 붉은 줄무늬로 칠해짐 (사용자는 "최악"이라고만 함, 원인은 우리가 찾음) | 1 | test: quality_gate tex_shade | 이전 텍스처 9.4 > 한도 6 |
| 2026-12-12 | 검수 | 만든 쪽이 자기 검사를 통과시킴. 검수는 우리 것을 모르는 에이전트가 해야 함 | 1 | test: gates.py (커밋·공개 차단) | 증거 없는 커밋이 거부됨 |
| 2026-12-12 | 절차 | 스킬(pstack, property-check)을 쓰는 걸 잊음 | 2 (메모 bodyscan-use-pstack-and-own-skills 이후 재발) | test: gates.py commit | 위와 같음 |
| 2026-12-12 | 천 계산 | (스스로 찾음) 계산기가 단계마다 천의 원래 크기를 잊어, 티에 제 무게의 2배 힘이 남음. 시험이 늘 평평한 상태에서 시작해 못 봤다 | 1 | test: ppf_tests.py의 pulled(미리 늘여 놓고 시작) | ppf_tests FAULT=rest |
| 2026-12-12 | 차단 장치 | (외부 리뷰 A 10건, B 4건) 시험 실패에도 공개됨, 옛 검사 결과가 새 옷을 통과시킴, 틀린 원단 결과가 파일을 덮어씀 등 | 1 | test: test_gates.py, test_quality_gate.py, gpu/test_garment_steps.py | 각 시험의 FAULT |
| 2026-12-12 | 텍스처 | 음영을 무늬로 착각: 소매와 몸 사이 그늘이 어깨의 붉은 홈으로 칠해짐. 앞 줄의 그늘 줄무늬와 같은 종류 | 2 | test: quality_gate tex_stain(얼룩 면적 1 % 이하), test_flat_texture.py (1) 그늘/인쇄 구분 | 이전 티 2.8, 니트 2.0 → FAIL. FAULT=edge·colour |
| 2026-12-12 | 옷본 | 겨드랑이가 녹아 붙은 듯 뭉침: 소매산이 없는 소매(팔 밑 천이 6 cm 남음) | 1 | test: test_make_tee.py (소매산 5~9 cm 범위, 암홀 길이 일치) | FAULT=flat |
| 2026-12-12 | 뷰어 | (스스로 찾음) 이미 닫힌 솔기의 점을 1.2 cm 안에서 또 합쳐 목선에 홈, 솔기에 덩어리. 품질 검사는 계산 결과만 봐서 몰랐다 | 1 | test: test_weld.py (5) 닫힌 솔기는 움직이지 않는다 | FAULT=closed: 60/60 실패 |
| 2026-12-12 | 옷본 | (스스로 찾음) 목 깊이가 사이즈표 7.0인데 9.4 cm. 로그에 찍히는데 아무도 안 봄 | 1 | test: test_make_tee.py (2) | FAULT=deep |
| 2026-12-12 | 차단 장치 | (외부 리뷰 2차) 옛 판정을 새 옷에 쓸 수 있음, 이름 바꾸면 커밋 통과, 만드는 스크립트 일부가 목록 밖 | 1 | test: test_gates.py (pack 번호, --no-renames, 부르는 파일 자동 추적) | 각 FAULT |
| 2026-12-12 | 계산 환경 | (스스로 찾음) GPU를 못 쓰면 계산기가 말없이 우리 수정이 없는 CPU판으로 바뀜 | 1 | test: ppf_cloth.usable()이 시작 전에 멈춤, gpu/host.sh가 환경을 맞춤 | test_garment_steps FAULT=cpu |
| 2026-12-12 | 입히기 | (품질 검사가 막음) 손을 소매 안에서 벌려 소맷부리가 손바닥에 걸리고 30~50 % 늘어남 | 1 | test: test_garment_steps.py (8) 손바닥은 소매 밖에서 펴고 손목까지 밀고 온다 | FAULT=grow, thumb |
| 2026-12-12 | 텍스처 | 무늬를 음영으로 착각(반대 방향): 등의 라벨 자리가 절반만 펴짐, 라벨 둘레 후광, 밝힌 그늘의 실 잡음 | 3 | test: test_flat_texture.py (3) 사방이 또렷하게 끊긴 조각은 라벨이다 | FAULT=patch, soft, halo, rough |
| 2026-12-12 | 텍스처 | (스스로 찾음) 어깨 줄을 사진 윤곽에 맞추며 옷깃까지 눌러 톱니가 되고 안감이 보임 | 1 | 그 방식을 버림(아래 줄). 남은 부분은 test_flat_texture.py (4) | FAULT=box |
| 2026-12-12 | 텍스처 | (블라인드 판정 6번 모두 "보이면 안 됨") 사진을 통째로 펴 바르고 때우는 방식: 시보리가 어깨에서 끊기고 밑단 바느질이 얼룩덜룩, 소매 봉제선이 안 보임. 하나를 때우면 다른 곳이 깨짐 | 4 | 설계 변경: 봉제 순서대로 조각을 놓음(cloth_pieces.py) + test: test_cloth_pieces.py (1)~(8) | FAULT=bad, joins, bent, light, crease, noseam, smudge, dark, corner, creased |
| 2026-12-12 | 뷰어 | (블라인드 판정) 옷이 상품 사진보다 38 % 어둡고 그림자가 없음, 안쪽 팔의 윤곽이 소매에 점선으로 비침 | 1 | test: test_open_sky.py (가려진 만큼 어두움). 밝기 값은 시험 없음 | FAULT=blind, flip |
| 2026-12-12 | 차단 장치 | (스스로 찾음) 판정을 여러 번 받아 마지막 답만 남기면 공개할 수 있었음 | 1 | test: test_gates.py (판정은 모두 남고, 둘 이상이 모두 좋다고 해야 하며, 떨어진 옷은 같은 화면으로 다시 못 물음) | test_gates FAULT |
| 2026-12-12 | 옷본 | (블라인드 판정) 니트 어깨에서 옷깃이 뾰족하게 솟음: 앞뒤 목선이 어깨에서 이루는 각 228도 | 1 | test: test_make_tee.py (3) 두 각의 합 180도 | FAULT=peak |
| 2026-12-12 | 입히기 | (블라인드 판정) 어깨·가슴선이 각짐: 천이 얹힌 몸이 2 cm 면의 다각형 | 1 | test: test_smooth_body.py; product_build의 기본 몸을 매끈한 것으로 | FAULT=flat, order, shrink |
| 2026-12-12 | 옷본 | (블라인드 판정) V 목깃 모서리가 또 솟음: 옆선을 직선으로 재단 | 2 | test: test_make_tee.py (4), test_product_build.py (7) 사진의 휨을 재서 옷본에 | FAULT=inward |
| 2026-12-12 | 텍스처 | (블라인드 판정) 목깃의 반짝임과 그늘을 무늬로 옮김 | 4 | test: test_cloth_pieces.py (9) | FAULT=shine |
| 2026-12-12 | 하네스 | (스스로 찾음) GPU 결과를 다시 받으면 옛 실패가 report에 남음 | 1 | test: test_product_build.py (6) | 표시를 뺀 코드에서 FAIL |
| 2026-12-13 | 텍스처 | (블라인드 판정) 솔기가 번진 검은 선: 옷과 배경의 경계를 솔기로 쟀다 | 1 | test: test_cloth_pieces.py (5) | FAULT=outline, noseam, nostitch |
| 2026-12-13 | 텍스처 | (블라인드 판정) 사진 조명이 색으로 남음: 밑단이 밝은 띠, 천 색이 군데군데 다름 | 5 | test: test_cloth_pieces.py (8)(9) 한 옷은 한 색 × 밝기 | FAULT=glare, tinted |
| 2026-12-13 | 텍스처 | (블라인드 판정) 립의 골이 삐뚤고 붙음: 조각을 골 중간에서 이음 | 1 | test: test_cloth_pieces.py (11) 골 단위로 잇는다 | FAULT=lean, halfrib |
| 2026-12-13 | 뷰어 | (블라인드 판정) 접힌 끝이 구겨진 소매 끝에서 아래 겹을 뚫어 찢긴 것처럼 보임 | 1 | test: test_turned_edge.py (6) | FAULT=through |
| 2026-12-13 | 품질 검사 | (스스로 찾음) V 끝 각도의 기준이 곧은 V였다. 떨어진 뒤에 고침(한도는 그대로) | 1 | test: test_quality_gate.py (5) | FAULT=straight |
| 2026-12-13 | 뷰어 | (블라인드 판정) 옆선이 지그재그: 화면용 면 나누기가 점을 천 안쪽으로 밀었다 | 1 | test: test_loop_subdivide.py (6) | 옛 코드에서 FAIL |
| 2026-12-13 | 텍스처 | (블라인드 판정) 카메라 물결무늬와 구김을 천의 무늬로 옮김 | 6 | test: test_cloth_pieces.py (17)(20) | FAULT=moire, mark, uneven |
| 2026-12-13 | 원단 | (블라인드 판정) 스웨터를 얇은 저지 값으로 계산해 소매가 부풂 | 1 | doc: fabrics.json에 출처, product_build FABRIC. 원단 종류가 상품과 맞는지 보는 검사는 없음 | 없음 |
| 2026-12-13 | 텍스처 | (스스로 찾음) 확대컷 찾기가 다른 라벨도 같은 라벨로 봄 | 1 | test: test_cloth_pieces.py (22) | FAULT=other |
| 2026-12-13 | 옷본 | (스스로 찾음) 실행마다 조각 순서가 달라 계산 결과를 못 씀 | 1 | quality/import 단계가 격자 지문으로 막음 | 없음(직접 3번 실행해 같음 확인) |
| 2026-12-13 | 텍스처 | (블라인드 판정) V 끝에서 봉제선이 둥글게 돌아 시보리를 가로지름: 같은 거리를 두 방식으로 계산 | 1 | test: test_flat_texture.py (6), test_cloth_pieces.py (23) | FAULT=arc, anymitre |
| 2026-12-13 | 하네스 | (사용자) 고쳐도 점수가 안 오름: 나아졌는지 재지 않고 다음 판정을 받았다 | 1 | test: pair.py와 test_stand_out.py (5). 이긴 뷰가 많을 때만 남긴다 | FAULT=swap, 한쪽만 고른 답은 거절 |
| 2026-12-13 | 마네킹 | (블라인드 판정) 가슴 윤곽이 뾰족 | 2 | test: test_smooth_body.py (5) | FAULT=pointed, hollow, wide |
| 2026-12-13 | 텍스처 | (블라인드 판정) 라벨이 비뚤고 회색으로 번짐 | 3 | test: test_stand_out.py (3)(4) | FAULT=stuck, haze |
| 2026-12-13 | 하네스 | (코드 리뷰) 담은 뒤 지운 파일이 커밋 검사를 통과 | 1 | test: test_gates.py | 고치기 전 코드에서 FAIL |
| 2026-12-13 | 품질 검사 | (코드 리뷰) 텍스처가 안 입혀진 옷이 통과 | 1 | test: test_gate_program.py | 고치기 전 코드에서 FAIL |
| 2026-12-13 | 입히기 | (코드 리뷰) 몸의 일부에만 입힌 결과를 받음 | 1 | test: test_import_result.py | 고치기 전 코드에서 FAIL |
| 2026-12-13 | 텍스처 | (코드 리뷰) 못 그리는 프린트·라벨·다른 색 목대를 말없이 뺌 | 2 | test: test_flat_texture.py (7)(8)(9), test_cloth_pieces.py (18) | FAULT=narrow, fading, gap, dye, arms, bite, floor, halflight |
| 2026-12-13 | 텍스처 | (코드 리뷰) 밝은 옷의 밑단이 배경에서 시작 | 1 | test: test_cloth_pieces.py (25) | FAULT=onfloor |
| 2026-12-13 | 시험 | (코드 리뷰) 커밋 검사에서 시험의 일부만 돎 | 1 | test: test_loop_subdivide.py, 인수 없이 전부 | FAULT=far, tip, wrongside, seam |
| 2026-12-13 | 텍스처 | (코드 리뷰 2차) 회색 옷의 사진에서 그림자까지 옷으로 봄, 글자·테두리 프린트를 말없이 뺌, 겹친 그늘을 솔기로 읽음 | 3 | test: test_garment_box.py, test_flat_texture.py (7), test_cloth_pieces.py (5) | FAULT=nogrey, halfway, trim, shadow, darkonly; letters; overlap |
| 2026-12-13 | 품질 검사 | (코드 리뷰 3차) 몸 옆에 3 m 떨어진 옷, 소매가 뜯긴 옷, 사진이 3배로 늘어난 옷이 통과 | 2 | test: test_gate_program.py (off_body, seam_open, pulled) | FAULT=off_body, seam_open, tex_stretch |
| 2026-12-13 | 차단 장치 | (코드 리뷰 3차) 결함을 못 잡은 계산기 시험, 지운 거절 판정, 다른 옷의 화면이 통과 | 2 | test: test_gates.py | FAULT=a planted fault not caught, refusal taken out of the file, another garment's page filed for this one |
| 2026-12-13 | 시험 | (코드 리뷰 3차) 시험 파일 7개를 아무도 안 돌림. 솔기의 "가장 얕은 값" 규칙은 시험이 없었음 | 2 | `gates.py tests`가 목록에 없는 시험 파일을 보면 멈춤; test_cloth_pieces.py (5) | FAULT=deepest |
| 2026-12-13 | 옷본 | (코드 리뷰 3차) 티 옷본의 어깨가 1.9 cm, 가슴이 1.4 cm 사이즈표보다 좁은데 말이 없음 | 2 | `to_chart`가 사이즈표대로 옮김. 그래도 1 cm 넘게 다르면 WARNING과 report.json | test_make_tee FAULT=narrow, level, twice |
| 2026-12-13 | 빌드 | (코드 리뷰 3차, 두 번째 리뷰어) 중간 단계가 죽어도 성공으로 끝나 전 사이즈의 옷이 섞임; 품질 검사가 사이즈표를 안 봄 | 1 | test: test_size_chain.py, test_gate_program.py (size) | FAULT=nopipe, blind, size |
| 2026-12-13 | 텍스처 | (코드 리뷰 3차, 두 번째 리뷰어) 한쪽에만 있는 박음질을 양쪽에 그림, 검정 옷의 그림자를 옷으로 봄 | 4 | test: test_cloth_pieces.py (5), test_garment_box.py | FAULT=bothsides, onlylarger |
| 2026-12-13 | 측정 | 앞판을 잘못 갈라 잰 주름 각도를 사용자에게 원인의 근거로 쓸 뻔함 | 1 | 없음: 실험용 스크립트. 잰 자리의 그림을 먼저 본다 | - |
| 2026-12-13 | 차단 장치 | (README 세션) 몸 치수 파일 두 개를 시험 없이 커밋할 수 있었음 | 1 | test: test_gates.py | FAULT=rootblind |
| 2026-12-14 | 차단 장치 | (재검토) 다른 옷으로 그린 화면이 이 옷으로 등록됨 | 2 | test: test_gates.py (mark) | FAULT=byname |
| 2026-12-14 | 빌드 | (재검토) Blender·측정·신발·시보리 단계가 죽어도 성공으로 끝남 | 2 | test: test_size_chain.py (모든 단계를 하나씩 죽여 봄) | FAULT=goeson |
| 2026-12-14 | 품질 검사 | (재검토) 좌우 평균이라 짝짝이 소매가 통과, 소매통·암홀·목은 안 봄 | 1 | test: test_size_chain.py (1) | FAULT=mean, blind |
| 2026-12-14 | 텍스처 | (재검토) 옷과 가까운 색의 가는 글자를 말없이 지움 | 5 | test: test_flat_texture.py (7) | FAULT=kinthin |
| 2026-12-15 | 마네킹 | (스스로 찾음) 팔을 내린 자세라고 믿었는데 팔꿈치가 42도 굽어 있었다. 소매를 세 번 고친 뒤에야 쟀다 | 1 | test: test_pose_body.py (1)(3)(5) | FAULT=none, twist, one |
| 2026-12-15 | 시험 | (코드 리뷰) 시험이 뼈만 보고 저장된 몸을 안 봄. 아래팔 8 mm 짧음, 발끝 2 cm 일그러짐 | 2 | test: test_pose_body.py (4)(6)(7)(8) | FAULT=stale, half, rest, toes, wrap, lift |
| 2026-12-15 | 절차 | (사용자) 고칠 때마다 전체 검수를 돌려 느리다 | 1 | doc: CLAUDE.md 검수 세 단계 | 없음 |
| 2026-12-16 | 절차 | (사용자) 심사 12번이 모두 부푼 소매를 지적했는데 잡지 못했다. 지적은 파일에 쌓이기만 하고, 같은 지적이 되풀이되는지 세는 것도, 고친 뒤 사라졌는지 묻는 것도 없다. 원단을 바꾼 뒤 사라졌는지 확인하지 않고 "원단"으로 적었다(위 2026-12-13 원단 줄). pair.py는 새것과 예전 것만 비교해 둘이 같이 틀린 옷본은 못 본다 | 1 | test: test_remarks.py, test_gates.py (pack이 멈춤), test_pattern_outline.py | FAULT=small, once, forever, stale, nearer, again; remarks; mean, blind, lopsided, place. 간직한 니트가 6곳에서 걸림 |
| 2026-12-16 | 품질 검사 | (스스로 찾음) 겨드랑이의 가까운 봉제 점을 합쳐 없는 교차를 만들고 멀쩡한 천을 탈락시킴. 2026-12-12에도 같은 종류 | 2 | test: test_quality_gate.py (10) | FAULT=joined |
| 2026-12-16 | 상품 읽기 | (스스로 찾음) 보이지 않는 겨드랑이를 접힌 자리에서 읽고, 같은 값으로 옷본 대조 검사까지 만들어 통과시킴 | 1 | test: test_armhole_seam.py, test_pattern_outline.py, test_make_tee.py (9) | FAULT=fold, cap, stays |
| 2026-12-16 | 절차 | (사용자) 실수가 계속 나온다. 기다리던 명령이 실패로 끝난 것을 안 읽고 한 시간 전 파일을 결과로 넣음. 멈춘 계산을 16분 넘게 모름 | 2 | arch: fetch_result.py가 결과를 받는 유일한 길(도장으로 확인), `caught`, `untangle` 시간 제한. test: test_fetch_result.py, test_garment_steps.py (12) | FAULT=newest, patient, unseen. 그날의 실제 파일에서 exit 1, 실제 봉제에서 0.14초 |
| 2026-12-16 | 입히기 | (스스로 찾음) 손이 솔기 가장자리보다 낮다고 재고도 괜찮다고 보고 GPU를 한 번 더 씀 | 1 | test: test_wrap_sleeve.py (4), GPU 파일 만들기 전에 멈춤 | FAULT=high, silent. 실제 실패 두 번 -1.0 cm |

## 영역 판정
| 영역 | 표본 커밋 | revert | 강제수단 없는 교정 | 검증 경로 | 단계 | 근거 |
|---|---|---|---|---|---|---|
| drape (옷 만들기) | 3 | 0 | 0 | gates.py tests / review / verdict | L0 | 표본 30 미만이라 판정 불가, 오늘 교정 4건 |
| 루트 *.py (체형 재기) | 1 | 0 | 확인 못 함 | 확인 못 함 | L0 | 표본 30 미만 |
