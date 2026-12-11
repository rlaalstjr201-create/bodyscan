# 기준값과 회귀 확인

하네스 명령은 `drape/HARNESS.md`. 진행 기록은 `drape/LOG.md`.

## 지금 기준값

- 면 티: `BEND=10 MASS=0.25` (기본값). 기모 맨투맨: `BEND=25 MASS=0.35` (옷 한 벌에서 고른 잠정값). 바지(`category: bottom`) 기본값: 대신 장치 없이 물리로. 천의 쉬는 모양은 평평한 패턴(`REST_FLAT=1`), 천 점 간격 0.75 cm(`SP_CM`), 천끼리 충돌 3 mm(`SELF_COLL=0.003`, 45프레임부터), 허리 밴드는 윗단만 고정(`PIN_TOP=1`, 고정점은 따로 둔 닻에 바느질), `BEND=250 MASS=1.0`(두꺼운 플리스, 평평한 쉬는 모양에서 사진과 대조해 다시 고름). 한 체형 약 5분. **옷 전체 압축을 낮추면(`COMPRESSION=0.1`) 다리가 매끈한 통이 된다. 쓰지 말 것.**
- 청바지(`"waist": "fixed"`) 기본값(2026-12-10, OHESHIO 데님 사진과 167에서 고름, BEND는 캔틸레버로 다시 정함 → 아래 '데님 강직도'): `BEND=15000 MASS=1.4 TENSION=250 SEW_FORCE=300`, 허리 밴드 4 cm(`BAND_CM`)는 20배 덜 늘고(`BAND_TENSION`) 15배 뻣뻣(`BAND_BEND`), `PIN_TOP=0`. 명령줄에서 덮어쓸 수 있다. 한 체형 약 2~5분.
- 옷이 피부에서 뜨는 거리 3 mm (`BODY_THICK=0.001`, `CLOTH_DIST=0.002`).

## 회귀 확인

입히기 코드나 기준값을 바꾸면 아래 세 벌을 다시 돌려 밑단 높이와 솔기 틈을 본다. 체형을 건드렸으면 155·178·과체중 몸에서도 본다(167에서만 안 보이는 버그가 있었다).

| 옷 | 명령의 앞부분 | 앞 / 뒤 밑단 (cm), 167 몸 | 솔기 틈 최대 |
|---|---|---|---|
| FINCA 티 M | `charts/finca_graphic_tee.json M finca_m` | 85.7 / 81.5 | 0.7 |
| OHESHIO 티 | `charts/oheshio_logo_tee.json FREE oheshio_free` | 78.9 / 74.1 | 1.5 |
| 맨투맨 M | `charts/cargobros_logo_mtm.json M cargobros_m OUT=cargobros_m_hold BEND=25 MASS=0.35` | 83.5 / 80.4 | 0.5 |
| OHESHIO 바지 | `charts/oheshio_check_pants.json FREE oheshio_pants COLOR=plaid` | 허리 위 103.6, 가랑이 71.4, 밑단 최저 1.7, 무릎 폭 18.6 x 21.9 | 0.4 |
| 옷 모양 검사: 패턴·디테일을 상품 평면 사진에 겹침 (입히기 전에 먼저) | `python drape/flat_compare.py <out>/box_mesh.npz <chart.json> <평면 앞> <평면 뒤> <out.png>` | 빨강 패널 외곽(앞 또는 뒤 패널만이라 폭 비교용 아님), 주황 스티치, 파랑 패치, 초록 스터드. 디테일 위치가 사진 위에 와야 함 | 즉시 |
| 돌려 보는 3D 뷰어 (HTML 한 파일, three.js): 옷 색 ↔ 여유(옷과 몸 사이 cm) 전환, 옷별 켜고 끄기 | `python drape/export_viewer.py viewer/<이름>.html <몸 fitted.npz> [신발.npz] "<draped.npz>:<이름>:denim:<box_mesh.npz>" "<draped.npz>:<이름>:r,g,b"` → `viewer/`. 미리보기: 상위 폴더 .claude/launch.json의 `viewer`(http.server 8765) | 여유 색: 빨강 0 · 노랑 1 · 초록 2.5 · 파랑 6 cm 이상. 몸 표면에서의 거리(면 위 40만 점 KD 트리) | 약 1분 |
| 상의를 바지 위에 겹쳐 입히기 | ① 상의를 몸에만 입힘(`fit.sh ... OUT=<a>`), ② 정착: `START=<a>/draped.npz EXTRA=<바지 draped.npz> EXTRA_GROW=1,40 GRAV_FRAMES=1,2`로 sim_blender를 마지막 자세 몸에서 80프레임(약 1분) | 바지는 피부에 눌린 채 시작해 1~40프레임에 원래 모양으로 부풀며 상의를 밀어냄 | 상의 3분 + 1분 |
| OHESHIO 청바지 1, 160 모델 사진 재현 (발끝 바깥 9°, 더비 구두) | `bash drape/run_photo160.sh <이름> [KEY=VAL]` (몸 runs/model160t*, SHOE_STYLE=derby SOLE_MM=25 TUCK_CM=7, HEM_BEND 1, BEND 15000), 다시 렌더만: `bash drape/render_photo160.sh <이름>` | 밴드 위 101.2, 가랑이 73.5, 밑단이 구두 위로 부드럽게 덮임, 앞 폭 75~35 cm 사진과 1 cm 안 (out_den_b15k) | 1.0 |
| OHESHIO 청바지 1, 160 모델, 실측 패턴 (엉덩이 92·일자 다리) | `charts/oheshio_denim.json 1 oheshio_denim OUT=den_p7 BODY=runs/model160n_am30 BODY_MID=runs/model160n BODY_DOWN=runs/model160n_down SHOES=auto SHOE_STYLE=boot TUCK_CM=7` | 밴드 위 99.9, 가랑이 72.9(몸 -1.1), 앞 폭이 사진과 1 cm 안(75~45 cm), 다리 곧게. TUCK_CM 없이는 밴드 위 91.2·가랑이 62.3 | 1.0 |
| OHESHIO 청바지 1, 160 모델 사진처럼 (옆선 핀 접기·부츠, 옛 104 패턴) | `charts/oheshio_denim.json 1 oheshio_denim OUT=den_t7i BODY=runs/model160n_am30 BODY_MID=runs/model160n BODY_DOWN=runs/model160n_down SHOES=auto SHOE_STYLE=boot TUCK_CM=7` (렌더 SHOE_LEATHER=0.05,0.022,0.012) | 밴드 위 98.0, 가랑이 70.4(몸 가랑이 -3.6), 허리 앞뒤 매끈, 옆 접힘이 안쪽으로, 밑단이 부츠 위에 열림. 남은 것: 엉덩이~무릎이 사진보다 둥글게 부풂 | 1.0 |
| OHESHIO 청바지 1, 160 모델 벨트·부츠 (기각: 허리 우글, 엉덩이 부풂) | `charts/oheshio_denim.json 1 oheshio_denim OUT=oheshio_denim_m160_photo BODY=runs/model160n_am30 BODY_MID=runs/model160n BODY_DOWN=runs/model160n_down SHOES=auto SHOE_STYLE=boot BELT_CM=14` (렌더 SHOE_LEATHER=r,g,b) | 밴드 위 98.4(몸 허리 -1.0), 가랑이 70.5(몸 가랑이 -3.5), 지퍼 끝 약 78(사진 78), 다리 곧게, 밑단이 부츠 위에 열린 채 얹힘, 뒤 매끈. out_oheshio_denim_m160_photo/compare_*.png | 1.0 |
| OHESHIO 청바지 1, 160 모델 몸 (기본값만) | `charts/oheshio_denim.json 1 oheshio_denim OUT=oheshio_denim_m160 BODY=runs/model160n_am30 BODY_MID=runs/model160n BODY_DOWN=runs/model160n_down SHOES=auto` | 밴드 위 90.5, 가랑이 60.0(사진 약 70), 무릎 폭 18.3 x 18.2, 밑단 신발 위에 쌓임. 골반 위에 걸림. 비교 그림 out_oheshio_denim_m160/compare_*.png | 1.0 |
| OHESHIO 청바지 1 (신발) | `charts/oheshio_denim.json 1 oheshio_denim SHOES=auto` | 허리 위 96–98(몸 허리 −6~−8), 가랑이 67–69, 밑단 신발 위에서 접힘, 무릎 폭 18.5–20.5 x 18–19 | 0.5 |

같은 설정을 다시 돌렸을 때의 편차는 0.5 cm 안팎으로 보이나 따로 잰 적은 없다.
