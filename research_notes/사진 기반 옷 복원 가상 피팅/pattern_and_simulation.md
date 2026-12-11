# Parametric sewing patterns and cloth simulators for draping a garment onto a custom (Anny/MPFB) body mesh on Windows CPU + Blender 5.x

(조사 한계: 웹 도구 호출 약 16회, 일부 페이지 403/404/429. 아래 "확인 실패"는 부재 확정이 아님.)

## 1. GarmentCode / GarmentCodeData / pygarment

### Takeaway
GarmentCode(MIT)는 패턴을 파이썬 코드로 만들고 body measurement 파라미터로 리타게팅하는 가장 직접적인 후보다. 단, 드레이프 시뮬레이터는 커스텀 NVIDIA Warp 포크(비상업 라이선스, GPU 전제로 최적화)이고 임의 body mesh 지원은 확인 실패다. 패턴(JSON/SVG)만 pygarment로 뽑아 Blender에서 시뮬하는 경로가 현실적이다.

### Cited Findings
- GarmentCode 저장소는 MIT 라이선스로 표기됨. 핵심 라이브러리 PyGarment는 Edge/Panel/Component/Interface 기본 타입과 패턴 설계용 helper/operator를 제공. 예시 디자인 파라미터는 `assets/design_params/` (default.yaml이 GUI 초기값), 예시 body 프리셋은 `assets/bodies/`. — [GarmentCode repo](https://github.com/maria-korosteleva/GarmentCode)
- `pip install pygarment`로 코어 라이브러리만 설치 가능(경량 옵션). PyPI에 pygarment 2.0.1 존재. — [Installation.md](https://raw.githubusercontent.com/maria-korosteleva/GarmentCode/main/docs/Installation.md), [PyPI 검색결과](https://pypi.org/project/pygarment)
- 전체 설치: Python 3.9 conda, `pip install -e .`, 의존성에 numpy<2, libigl, CGAL, trimesh; Warp 포크를 수동 빌드; `system.json` 경로 설정; PYTHONPATH에 repo root 추가. — [Installation.md](https://raw.githubusercontent.com/maria-korosteleva/GarmentCode/main/docs/Installation.md)
- Windows: cairoSVG 관련 DLL을 `pygarment/pattern/cairo_dlls`에 동봉하고 런타임에 PATH에 추가 -> 패턴 쪽은 Windows를 염두에 둔 흔적. 전체 OS 지원 목록은 문서에 없음. — [Installation.md](https://raw.githubusercontent.com/maria-korosteleva/GarmentCode/main/docs/Installation.md)
- 시뮬레이션 백엔드는 NVIDIA Warp(속도/배치) 또는 Maya+Qualoth(고품질)로 DeepWiki가 설명; Warp는 CPU/GPU 모두 돌지만 CUDA GPU에서 큰 이득이라고 함 (2차 요약 출처). — [DeepWiki 검색결과](https://docsearch.algolia.com/mcp/docs/repo/maria-korosteleva/garmentcode)
- GarmentCodeData 논문: 시뮬레이터는 "GPU-based XPBD" Warp. 샘플당 평균 약 30초(RTX 3090), 최대 5분/2,400프레임 제한, 성공률 약 72%. 패턴 생성은 CPU 코어 1개로 5,000개에 약 7시간. — [arXiv 2405.17609v3](https://arxiv.org/html/2405.17609v3)
- 논문의 body model은 CAESAR(유럽 서브셋 1,700 스캔) 기반 PCA 커스텀 모델(약 47.5k 삼각형), SMPL이 아님. 25개 인체 치수를 자동 측정(축 정렬 평면, 유클리드/측지 거리). — [arXiv 2405.17609v3](https://arxiv.org/html/2405.17609v3)
- 측정 정확도: CAESAR 재단사 치수 대비 bust +2.81cm, hip +1.99cm, leg +3.49cm, shoulder width -4.57cm 오차. 핏은 극단 체형에 jumpsuit 리타게팅의 정성 평가만, 명시적 ease 파라미터는 발췌에 없음. — [arXiv 2405.17609v3](https://arxiv.org/html/2405.17609v3)
- 원단: stiffness는 늘어남 최소화로 고정, 부드러움은 bending 속성으로 변화(3종 소재, 수치 미공개 발췌). — [arXiv 2405.17609v3](https://arxiv.org/html/2405.17609v3)
- body 교체는 `test_garmentcode.py`의 `body_to_use`(neutral, mean_female 등 내장)로 하며, 임의 OBJ 체형 입력은 검색 결과로 확인 불가. 측정 도구 GarmentMeasurements는 GPL-3.0, CMake + CGAL + FBX SDK 2020.3 의존(C++로 추정, 저장소 페이지에 언어 미표기), `./measurements output.obj measurements.yaml` 형태. 임의 메시/랜드마크 요건은 페이지에 없음. — [GarmentMeasurements](https://github.com/mbotsch/GarmentMeasurements), [WebSearch 요약](https://docsearch.algolia.com/mcp/docs/repo/maria-korosteleva/garmentcode)
- Warp 포크(NvidiaWarp-GarmentCode): NVIDIA Source Code License, README상 현재 비상업 용도만 허용(후속 NVIDIA Warp 개정은 상업 허용, 포크는 NVIDIA 결정을 따를 예정이라 함). Windows는 VS2019+ 필요, `python build_lib.py` -> `pip install -e .`, CUDA_PATH 없으면 CUDA 없이 빌드(=CPU 빌드 가능성). 업스트림 Warp v1.0.0-beta.6 기반, XPBD 솔버에 self-collision, attachment constraint, body-part drag, body 내부 정점 밀어내기 추가. — [NvidiaWarp-GarmentCode](https://github.com/maria-korosteleva/NvidiaWarp-GarmentCode)

### Inferences
- 상업 목적이면 Warp 포크는 라이선스상 위험(NSCL 비상업). 패턴 생성(MIT)만 쓰고 시뮬은 Blender 등으로 바꾸는 편이 안전하다.
- 사이즈표 -> 패턴은 pygarment 템플릿(상의/바지)의 파라미터(폭, 길이, 소매 등)를 직접 덮어쓰는 방식이 가능해 보이나(디자인 yaml 구조에서 추정), 정확한 파라미터 이름은 확인하지 못했다.
- 30초/샘플은 GPU 기준이므로 CPU 노트북에서는 수 분 이상 걸릴 수 있다(추정, 측정치 없음).

### Gaps
- 임의 body mesh(Anny) 입력 지원, Windows에서 Warp 포크 실제 빌드/CPU 구동 성공 사례: 확인 실패.
- GarmentCode 패턴 파라미터 전체 목록과 상의/바지 템플릿(rise, inseam 등) 대응: 확인 실패.
- GarmentCodeData 데이터셋 라이선스: 확인 실패(arXiv 헤더의 CC BY-SA 4.0 표기만 확인, 데이터셋 자체 조건은 프로젝트 페이지 미확인).

## 2. Blender 내장 cloth + 애드온

### Takeaway
Blender 내장 cloth는 CPU만으로 동작, 라이선스 제약 없음(GPL), Python 스크립트 제어 가능하고 sewing spring을 지원한다. 사이즈표 기반 패턴 메시를 직접 만들어 sewing edge로 봉제 후 드레이프하는 경로가 CPU 노트북에서 가장 단순한 완결 경로다. 원단별 수치 프리셋은 공식 문서에 없다.

### Cited Findings
- Sewing spring은 face에 속하지 않는 추가 edge로 만들며, 한 천 조각의 정점들을 다른 곳으로 잡아당긴다. Sewing Force 상한을 0(무제한)으로 두는 것은 비권장, shrink 계열 값은 시뮬을 불안정하게 할 수 있어 0에서 키프레임으로 서서히 올리라고 안내. — [Blender manual cloth intro 5.2](https://docs.blender.org/manual/en/5.2/physics/cloth/introduction.html), [검색 요약](https://docs.blender.org/manual/th/5.0/physics/cloth/introduction.html)
- Physical Properties 패널에서 Structural(전체 강성), Bending(주름 계수) 등 스프링 종류를 독립 제어, Presets 메뉴 존재(내용 미확인). — [Blender manual physical properties](https://docs.blender.org/manual/en/dev/physics/cloth/settings/physical_properties.html) (직접 fetch는 403, 검색 스니펫 기준)
- Simply Cloth: CGChannel(2026-01) 기준 Studio 2.0 단일 사용자 $46, Superhive 목록 기준 $36부터, Blender Market에는 $36~$177 티어(완전 상업용 포함), 200+ 패턴 라이브러리 포함판 $63 표기. 가격 출처가 서로 달라 불일치. — [CGChannel](https://www.cgchannel.com/2026/01/vjaceslav-tissen-releases-simply-cloth-studio-2-0-for-blender/), [Superhive](https://superhivemarket.com/products/simply-cloth)
- Garment Studio (beta): $60 정가(베타 50% 할인), 설명상 NVIDIA GPU, Windows 64bit, Blender 5.2+ 필요, GPL 표기 -> CPU 전용 노트북에는 부적합. — [Superhive](https://superhivemarket.com/products/garment-studio)
- Cloth NeXt: 개인 및 연 $1,000 매출 이하 상업 사용 조건(가격 미확인). PatternFlat은 3D->평면 패턴 변환(반대 방향)이라 부적합. — [Superhive Cloth NeXt](https://superhivemarket.com/products/cloth-next?variant=20884), [PatternFlat](https://superhivemarket.com/products/patternflat)

### Inferences
- 패턴 조각을 Blender 메시로 만들고(pygarment SVG/JSON -> 메시, 또는 직접 사각형/곡선 패널을 bmesh로 생성) 인접 edge를 sewing edge로 연결하는 스크립트를 쓰면 애드온 없이 가능. 이때 패널을 body 주위에 먼저 배치(arrangement)해야 수렴한다.
- Blender cloth 파라미터는 질량(kg/m²급이 아니라 정점 질량 기준), tension/compression/shear/bending 강성, damping, 자체 충돌 거리를 쓰는 것으로 알고 있으나(학습 지식, 이번 조사에서 수치 검증 못 함), cotton/denim/spandex는 사용자가 실험으로 맞춰야 한다.

### Gaps
- Blender 5.x에서 cloth API 변경점, sewing 안정화 수치, 내장 프리셋(cotton/denim 등) 실제 값: 확인 실패.
- Garment Tool 애드온: 검색에서 확인 실패.
- Anny 메시(13.7k verts)에 대한 속도 실측: 확인 실패.

## 3. 오픈 시뮬레이터 (Warp, C-IPC, ARCSim, HOOD, ContourCraft)

### Takeaway
학습형(HOOD/ContourCraft)은 SMPL 가정 및 GPU 전제라 Anny에는 부적합. C-IPC/ARCSim은 이번 조사에서 확인하지 못했다. CPU 노트북에서는 Blender cloth가 현실적이다.

### Cited Findings
- ContourCraft: MIT 라이선스 표기, SMPL 지원(SMPL-X는 TODO), GarmentImport.ipynb로 새 의상을 자체 포맷으로 변환, 임의 해상도 자동 리메싱은 TODO. CUDA/Windows 요구사항은 INSTALL.md에 있다고만 확인. — [ContourCraft](https://github.com/Dolorousrtur/ContourCraft)
- Warp 업스트림 및 GarmentCode 포크: 위 1절 참조.

### Inferences
- 학습 기반 모델은 SMPL 체형에 학습되어 Anny 메시에 그대로 적용 시 품질 보증이 없다(추정).

### Gaps
- HOOD 라이선스/CPU 지원(fetch 404), C-IPC, ARCSim의 라이선스/Windows/CPU 실측: 확인 실패.

## 4. 상용 (CLO3D / Marvelous Designer / Style3D / Browzwear)

### Takeaway
MD는 2025-09 Linux판에 Python API를 추가했고 Windows/macOS에서의 API 포함 여부는 확인 실패. 개인 개발자 가격은 Indie 요금제가 2026-01에 생겼으나 공개 가격은 확인 실패. Style3D/Browzwear SDK는 공개 정보 확인 실패.

### Cited Findings
- CLO가 Marvelous Designer Linux판에 Python API를 추가: 스크립트 실행, 배치 import/export, 시뮬 파라미터 조정 등. Windows/macOS 동일 제공 여부는 출처에 없음. — [CGChannel](https://www.cgchannel.com/2025/10/marvelous-designer-is-now-available-for-linux/) (직접 fetch 403, 검색 스니펫 기준), [DigitalProduction](https://digitalproduction.com/2025/09/30/marvelous-designer-finally-sews-itself-into-linux.md)
- Enterprise(2025 출시 보도 기준): Win/macOS 월 $199 또는 node-locked 연 $1,900, floating 연 $2,000; Linux floating 연 $2,300. — 위 검색 스니펫
- Indie License(2026-01): Enterprise와 동일 기능, 저렴, 가격은 신청제로 보도 시점에 미공개. — [DigitalProduction](https://digitalproduction.com/2026/01/12/marvelous-designer-adds-indie-pricing-quietly/)
- 벤더 공지(2025-12-02): MD Standalone Online 라이선스 판매 종료, 기존 연간 사용자는 Network Online으로 연 $1,900 이전(2026-06-30까지 전환 기간). — [MD support](https://support.marvelousdesigner.com/hc/en-us/articles/51136941117849)
- Style3D: Atelier/Simulator는 Windows 10+, GPU 시뮬은 NVIDIA GPU 필요, Unreal 플러그인(UE 4.27+), 30일 체험판. 공식 SDK/개발자 라이선스 문서는 찾지 못함. 서드파티가 공개 API 존재를 주장하나 단일 출처. — [Style3D blog](https://www.style3d.com/blog/?p=17040), [stork.ai](https://www.stork.ai/en/style3d-ai)
- Browzwear: 시스템 요구사항 페이지만 확인, API/SDK 정보 확인 실패. — [Browzwear help](https://help.browzwear.com/en/articles/13065046-system-requirements-details)

### Inferences
- 상용 툴은 "임의 body mesh(Anny) 임포트" 가능성(아바타 OBJ 임포트)은 일반적이나 이번에 검증 못 함. 월 $199급 비용은 프로토타입 단계에 과함.

### Gaps
- CLO3D API/SDK, Style3D SDK 개발자 라이선스, Browzwear API, 개인 개발자용 실제 가격: 확인 실패.

## 5. 원단 물성 DB / 조성 -> 시뮬 파라미터

### Takeaway
조성(예: 면 95% 스판덱스 5%)에서 시뮬 파라미터로 가는 표준 공개 매핑은 찾지 못했다. 정석은 Kawabata/FAST 측정값 피팅이나 측정 장비가 비싸다.

### Cited Findings
- Kawabata/FAST 등 측정 시스템은 구하기 어렵고 고가이며 서로 한계가 있다는 비교 연구가 있음. 데이터 기반 추정(Miguel 등)은 평면/굽힘 변형 데이터로 모델을 피팅. — [UNIGE 논문](https://access.archive-ouverte.unige.ch/access/metadata/e0a58cdb-3438-450e-91c6-9ac6a2eea71d/download), [Data Driven Cloth EG2012](https://cdfg.mit.edu/assets/files/DataDrivenCloth-EG2012.pdf)
- 기본 원단 정보만으로 shell 수준 물성 파라미터를 추정하고 stretch/drape 실험으로 검증한 최근 방법이 있음(스니펫에서는 조성이 어떻게 들어가는지 불명). 관련 후보: arXiv 2401.15169(yarn 수준 homogenization), arXiv 2212.08790(주파수 기반 loss로 탄성 추정). — [arXiv 2401.15169](https://arxiv.org/html/2401.15169v1), [arXiv 2212.08790](https://arxiv.org/pdf/2212.08790)
- FAST-3 신장 시험의 bias 방향 파라미터가 shear. — [특허 US11244223](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11244223)

### Inferences
- 실용 대안: 카테고리별 소수 프리셋(woven cotton / denim / knit / spandex blend)을 만들고 스판덱스 비율로 stretch 강성을 보간하는 휴리스틱을 두고, 실제 의류 사진/치수로 보정(캘리브레이션)한다. 이는 근거 있는 공개 매핑이 아니라 설계 제안이다.

### Gaps
- CLO 원단 프리셋 수치(Kawabata 기반 여부), 오픈 원단 DB(조성별): 확인 실패.

## 6. 최단 경로와 핏 정확도

### Takeaway
(추론 기반) 가장 짧은 경로: 사이즈표 -> 파라메트릭 패널(파이썬으로 직접 또는 pygarment 파라미터) -> Blender에서 패널을 Anny 주위에 배치 + sewing edge + cloth modifier(CPU) -> 베이크 -> 메시 export. 핏 정확도의 정량 검증 근거는 찾지 못했다.

### Cited Findings
- GarmentCodeData의 치수 자동 측정 오차가 2~4.6cm로 보고되어, 측정/리타게팅 단계에서만 cm 단위 오차가 생김. 핏 검증은 정성적. — [arXiv 2405.17609v3](https://arxiv.org/html/2405.17609v3)
- 정량적 ease/tightness 검증 연구(CLO/Style3D/Blender vs 실제 착용): 검색에서 확인 실패.

### Inferences
- 사이즈표 매핑 예: 가슴 반폭 x2 = 앞/뒤 몸판 폭 합, 어깨너비 = 어깨선 길이, 총장 = 패널 높이, 소매길이, 허리/엉덩이/허벅지 반폭, 밑위(rise), 안다리(inseam)를 패널 윤곽 곡선의 제어점으로 사용. 사이즈표는 평면 치수이므로 body 둘레(Anny 측정)와 비교해 ease = 의류 둘레 - 체 둘레로 환산해 검증 지표로 삼을 수 있다.
- Anny 메시는 SMPL이 아니므로 학습형은 제외, Blender cloth가 1순위, GarmentCode는 패턴 생성기로만 사용.

### Gaps
- 위 경로 전체의 실행 시간 및 수렴성 실측: 확인 실패(미실행).
