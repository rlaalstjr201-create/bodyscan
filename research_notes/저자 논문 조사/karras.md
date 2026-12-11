# Johanna Karras 논문 조사 (작성일 2026-12-08)

주의: 모든 페이지는 WebFetch(요약 모델 경유)로 읽었다. 숫자·문장은 원문 직접 대조가 아니므로, 설계 근거로 쓸 값은 원문(PDF/HTML)에서 재확인 필요. 못 연 것은 "확인 실패"로 표기. 원문에 없다고 보고된 항목은 "논문에 기재 없음(요약 모델 보고)"이며 부재 확정이 아니다.

## 1. 저자 검색 결과
출처: https://arxiv.org/search/cs?searchtype=author&query=Karras,+J&size=200
검색 결과 5건 전부 Johanna Karras 논문. 타 J. Karras 논문은 결과에 없었다.

| arXiv | 제목 | 날짜 |
|---|---|---|
| 2604.08526 | FIT: A Large-Scale Dataset for Fit-Aware Virtual Try-On | 2026-04 (SIGGRAPH 2026) |
| 2509.12187 | HoloGarment: 360° Novel View Synthesis of In-the-Wild Garments | 2025-09 |
| 2412.05279 | Perturb-and-Revise: Flexible 3D Editing with Generative Trajectories (제1저자 아님) | 2024-12 |
| 2411.00225 | Fashion-VDM: Video Diffusion Model for Virtual Try-On | 2024-11 (SIGGRAPH Asia 2024) |
| 2304.06025 | DreamPose: Fashion Image-to-Video Synthesis via Stable Diffusion | 2023-04 |

## 2. FIT (2604.08526) 상세
URL: https://arxiv.org/abs/2604.08526 , https://arxiv.org/html/2604.08526 , 프로젝트 https://johannakarras.github.io/FIT/ , 코드 https://github.com/HarryWang355/FIT-VTO , 데이터 https://huggingface.co/datasets/Yuanhao-Harry-Wang/fitvto-100k , 정식 논문 링크 https://dl.acm.org/doi/10.1145/3799902.3811168 (열어보지 않음 = 확인 실패)

### 개요
- 저자: Karras(공동1저), Yuanhao Wang(공동1저), Yingwei Li, Ira Kemelmacher-Shlizerman. UW + Google Research. 상의(upper garment)만, 정면, 캐주얼 포즈.
- 규모(논문): 학습 1,137,282 / 테스트 1,000 샘플. 체형 168개(남 82, 여 86, XS~3XL), 포즈 528, 상의 디자인 158,483종. 프로젝트 페이지는 학습 1,064,824 / 테스트 5,000으로 기재 -> 수치 불일치(어느 쪽이 맞는지 확인 실패). HF 프리뷰는 학습 100K + 평가 5K, 전체 1.13M은 "coming soon"(GitHub README).
- 3XL 의류를 XS 사람에게 입히는 극단 케이스 포함. 의류가 사람보다 3사이즈 초과로 작은 조합은 제외.

### 패턴 샘플링과 사이즈 결정
- GarmentCode 템플릿을 샘플링하고, "알려진 치수를 가진 인체 모델"에 맞춰 패턴을 생성. 한 체형에 맞춘 패턴을 다른 체형에 cross-drape(입히기)하여 타이트/루즈 핏을 만든다. 선형 스케일링은 실제 그레이딩이 비선형이라 비현실적이라고 주장(부록 B.1).
- cross-drape 직접 적용 시 패널 정렬이 틀어져 box-mesh 패널을 잘 맞는 기준 패턴 기준으로 재정렬, 팔 관통 방지를 위해 소매 각도 조정.
- 하의 먼저, 상의 나중 2단계 드레이프(셔츠 밖으로 내놓기 가능). 시뮬레이션 결과는 A-포즈 정적 -> 528 포즈로 reposing. VLM/LLM으로 가슴·고간 노출 등 실패 필터.
- 샘플링 파라미터·범위: 논문에 기재 없음. 실제 사이즈표(real size chart) 사용 여부: 기재 없음. XS~3XL 라벨은 신체 평균 치수 범위(Table 5, 예: 남 XS 가슴 86-91cm)에서 파생해 시각화·그룹핑에만 사용.
- 코드(garmentcode_generation/): 사전 샘플링된 상의 5K + 하의 5K 디자인 템플릿(assets), `--n_bodies_per_size`로 사이즈별 체형 수 지정, `postprocess.py`가 체형 가슴둘레가 의류 가슴둘레를 임계값 이상 초과하는 경우를 필터. 출력에 `*_garment_measures.json`, `*_body_measurements.yaml`, `garment_fabric_props.json` 존재. (https://github.com/HarryWang355/FIT-VTO/tree/main/garmentcode_generation)

### 시뮬레이터
- "GarmentCode's custom implementation of Warp(Macklin 2022)". 메쉬 해상도, 타임스텝, 강성, 원단 파라미터, 재질 개수: 논문·README에 기재 없음. 72종 원단은 리텍스처 텍스트 프롬프트에만 쓰이고 시뮬 재질이 아님. 시뮬 설정은 `pattern_sampler.py`, `run_experiment.py`, `system.template.json`, `garment_fabric_props.json`에 있을 가능성(미열람 = 확인 실패).

### 체형
- 168개 체형은 GarmentCode 파라메트릭 인체 모델 기반. SMPL 사용 여부, 선택·샘플링 방식 기재 없음.

### 리텍스처(sim2real)
- FLUX.1-dev + LoRA(rank 64, alpha 64). 학습 데이터: 실제 인물 이미지 50k(VITON-HD + 스크랩한 스튜디오 패션).
- 조건: Sapiens 법선맵 + Gemini 생성 텍스트(상의·하의 2부분, 72 원단 랜덤). 코드 쪽은 추가로 세그멘테이션맵(0 배경/85 상의/170 하의/255 신체)과 3문장 캡션을 사용(논문에 없는 추가 사항, 상·하의 경계 모호성 해소용).
- 도메인 갭 처리: 합성 머리·발은 인페인팅한 실제 머리·발로 대체해 그 부위만 법선맵화 후 합성; 법선맵 랜덤 블러로 합성 법선의 매끄러움에 맞춤.
- 학습: Prodigy, lr 1.0, wd 0.01, H200 8장, batch 64, 5k iter(약 1일).
- 지오메트리 보존: 법선맵 조건으로 "설계상" 보존한다고 주장. 정량적 drift 측정: 논문에 기재 없음. 코드에는 품질 검사 옵션(RMBG-2.0 마스크 vs 입력 법선 마스크 실루엣 IoU, 기본 임계 0.93)이 있어 배경 환각·팔다리 누락만 거른다.
- 쌍 이미지(같은 사람, 다른 옷): identity map으로 피부·배경 유지, 두 의류 영역 마스킹 후 인페인팅. 마스킹 L1: 제안 1.61 vs Nano Banana Pro 4.45 / CatVTON 2.29 / FLUX ControlNet 인페인팅 3.91.
- 레이플랫 의류 이미지는 Nano Banana Pro로 try-off 생성.
- 가중치: HF `Yuanhao-Harry-Wang/FIT-sim2real` default.safetensors (README 기재; 열어보지 않음). 코드: 2단계(f_texture, f_paired) 한 LoRA 공유. (https://github.com/HarryWang355/FIT-VTO/tree/main/sim2real)

### Fit-VTO 모델과 치수 임베딩
- FLUX.1-dev + LoRA(rank 128). 사람 latent는 채널 concat, 레이플랫 의류 latent는 시퀀스 concat. CLIP/T5 텍스트 인코더 제거.
- 치수 벡터(신체 4: 키·가슴·허리·엉덩이 + 의류: 가슴너비·기장·소매길이(데이터카드 기준 3), 총 7차원)를 8개 Fourier 주파수 대역으로 인코딩 -> MLP -> hidden dim -> cross-attention 주입, zero-init. 결측값은 -1, 학습 시 measurement dropout. 실제 크롤 이미지 330,559장은 -1로 혼합 학습.
- 논문 본문은 의류 지표를 5개(상의: 기장·가슴너비·소매, 하의: 허리·아웃심)로 기술하나 조건 벡터는 7차원 -> 상의 3개만 사용으로 추정되며 논문이 명시하진 않음.
- 학습 2M iter, lr 1e-4, batch 64, TPU-v5 64개 약 2일. 추론 50 step, guidance 1.0.

### 평가·사용자 연구
- 핏 지표: 합성 vs GT 의류 마스크 IoU("FIT 사이즈 충실도용"). 생성된 의류 치수를 조건 치수와 직접 대조하는 지표는 없음. FID, VITON-HD 평가 병행.
- FIT 테스트: Fit-VTO FID 10.381 / IoU 0.955. 비교: Nano Banana Pro 19.926/0.792, Any2AnyTryon 25.059/0.783, COTTON 29.716/0.739, IDM-VTON 31.229/0.789. VITON-HD FID: Fit-VTO 11.391, IDM-VTON 9.115(IDM이 자기 학습셋에서 우세).
- 절제: FIT 데이터 없음 IoU 0.844, 텍스트 인코더 사용 0.932, FIT만 0.952, 전체 0.955.
- 사용자 연구: 없음(보고 기준).

### 한계(저자)
상의 한정·정면·캐주얼 포즈; GarmentCode 한계로 단순 디자인; "tight"와 "very tight" 구분 불가; 치수 간 상관으로 하나를 바꾸면 다른 것도 변함. 향후: 하의·원피스 확장.

### 공개·라이선스
논문 CC BY-NC-ND 4.0. HF 데이터 프리뷰(100K+5K, 768x1024, 212GB, 필드: 신체 bust/height/hips/waist, 의류 bust/length/sleeve length, cm) CC BY-NC-ND 4.0 = 비상업·변경 금지. GitHub 코드 라이선스: 확인 실패(LICENSE 파일 미확인). 학습 코드 없음(README 기준), 전체 1.13M 데이터 미공개.

### 우리 프로젝트에 쓸 점
1. 법선맵 조건 sim2real: 우리 Blender 드레이프 결과의 법선맵(+세그멘테이션)을 입력으로 하면 핏(지오메트리)을 유지한 채 플라스틱 질감을 실사 원단으로 바꾸는 경로. 코드·LoRA 가중치가 공개돼 있어(라이선스 확인 필요) 바로 시험 가능. 단, drift는 우리가 직접 측정해야 함(예: 입력 법선 vs Sapiens로 재추정한 법선, 의류 마스크 IoU).
2. 핏 지표: 마스크 IoU + 치수 직접 재측정(생성 이미지에서 기장·너비 픽셀 측정)을 병행하면 FIT보다 엄밀.
3. cross-drape 아이디어: 패턴을 한 체형에 맞춘 뒤 다른 체형에 입히는 방식은 우리 "사이즈표 -> 패턴" 과정의 검증 실험으로 재사용 가능.
4. FIT는 실제 사이즈표를 쓰지 않고 합성 치수만 사용 -> "실제 쇼핑몰 사이즈표 충실" 목표는 FIT에 선점되지 않음.

## 3. 나머지 논문

### Fashion-VDM (2411.00225) https://arxiv.org/html/2411.00225
- 기능: 의류 이미지 1장 + 사람 영상 -> 512x384, 최대 64프레임 try-on 영상. M&M VTO 기반 단일(비캐스케이드) 비디오 확산 모델, split-CFG, 3D-conv/temporal attention.
- 데이터: 크롤 이미지쌍 약 17M, 패션 영상 52K+(3.9M 프레임), UBC 500 영상(학습)/100(테스트).
- 핏 충실도: 명시적으로 다루지 않음. 오히려 clothing-agnostic 입력이 체형 정보를 지워 몸이 날씬해지는 실패를 한계로 기술.
- 평가: FID/FVD/CLIP, 사용자 연구 5명 0.91-0.97 선호. 한계: 체형 부정확, 가려진 영역 환각, 물리 시뮬 없음, 세그멘테이션 오류 민감. 코드 공개 언급 없음(벤치마크 데이터 공개 예정), 논문 CC BY-NC-ND 4.0.
- 활용: 직접 활용도 낮음. 영상 시간 일관성 지표(FVD)·split-CFG 정도. 우리 렌더가 영상이면 후처리 비교 대상.

### HoloGarment (2509.12187) https://arxiv.org/html/2509.12187
- 기능: 의류 이미지 1-3장 또는 영상 -> 정자세 360도 회전 32프레임 의류 영상. 실제 영상 + 합성 3D 렌더(8,473 에셋, 32뷰)를 공유 garment embedding으로 암묵 공동 학습, 영상 1개로 garment atlas 임베딩 미세조정(약 30분/TPU 1개).
- 핏·사이즈·재질: 명시적으로 다루지 않음. 텍스처 충실도는 CLIP/FID로 간접 측정. 시뮬레이션 사용 없음. 사용자 연구 없음. 코드 공개 언급 없음, 프로젝트 페이지 https://johannakarras.github.io/HoloGarment/ (미열람 = 확인 실패).
- 활용: 상품 사진 1-3장에서 의류 뒷면·측면 텍스처 추정하는 아이디어(우리 패턴에 텍스처 입힐 때 뒷면 정보 보충). 직접 이식은 어려움(모델 비공개).

### DreamPose (2304.06025) https://arxiv.org/html/2304.06025
- 기능: 인물 이미지 + DensePose 시퀀스 -> Stable Diffusion 기반 패션 영상. CLIP+VAE 분할 어댑터, 5포즈 스택, 대상별 2단계 미세조정(UNet 500 step, VAE 디코더 1,500 step).
- 데이터: UBC Fashion(339 학습/100 테스트; 본문 내 323 표기와 불일치).
- 핏: 다루지 않음. 평가: L1/SSIM/LPIPS/FID/FVD/AED, MTurk 50명(65% 선호). 한계: 사지가 천에 합쳐짐, 환각, 느림. 코드 공개 언급 없음, 논문 CC BY 4.0.
- 활용: 낮음(시대 뒤짐).

### Perturb-and-Revise (2412.05279) https://arxiv.org/html/2412.05279
- 기능: NeRF 텍스트 편집(파라미터 교란 + 멀티뷰 SDS + identity-preserving gradient). 합성 패션 객체 150개로 실험하나 try-on·핏 무관. 코드 링크 없음. 활용: 거의 없음.

## 4. FIT 관련 연구·참고문헌 중 우리와 관련 높은 것 (FIT 참고문헌 목록 기준, 논문 본문 발췌는 요약 모델 경유)
- GarmentCode (Korosteleva & Sorkine-Hornung, ACM TOG 2023): 우리 패턴 생성의 기반.
- GarmentCodeData (Korosteleva et al., ECCV 2024): 대규모 패턴·시뮬 데이터, 샘플링 파라미터 참고.
- Towards Garment Sewing Pattern Reconstruction from a Single Image (Liu et al., ACM TOG 2023): 사진에서 패턴 추정.
- GarmageNet (Li et al., ACM TOG 2025): 패턴 생성/복원.
- SIZER (Tiwari et al., ECCV 2020): 사이즈별 의류 3D 데이터.
- SV-VTO (Yamashita et al., arXiv 2412.06201, 2024): 사이즈 가변 try-on.
- FitControler (Yang et al., arXiv 2512.24016, 2025): 핏 제어 try-on.
- COTTON "Size does matter" (Chen et al., ICCV 2023): 사이즈 인지 try-on 비교 기준.
- Size-adjusted VTO (Kuribayashi et al., arXiv 2302.14197, 2023).
- Sapiens (Khirodkar et al., ECCV 2024): 법선 추정(sim2real 조건 생성).
- Warp (Macklin, GTC 2022): 시뮬레이터.
- IDM-VTON(ECCV 2024), CatVTON(arXiv 2407.15886), Any2AnyTryon(ICCV 2025): 비교 기준.
- 논문에는 소재(material) 추정 전용 연구와 별도의 sim-to-real 선행연구 인용이 없다고 요약 모델이 보고(확인 필요).
위 제목·연도는 FIT 참고문헌 요약에서 옮긴 것이며 개별 URL은 열어보지 않았다(확인 실패).

## 5. 종합 판단
- 선점·충돌: FIT는 "치수 조건 + 합성 드레이프 -> 실사화"를 이미 했으나, (a) 실제 사이즈표 미사용, (b) 상의 한정·단순 디자인, (c) 이미지 생성 모델이 최종 출력(물리 핏은 학습 신호일 뿐 추론 시 시뮬 없음), (d) 핏 지표가 마스크 IoU뿐. 우리의 "시뮬 지오메트리를 그대로 렌더 + 사이즈표 충실"은 접근이 다르다.
- 직접 가져올 것: sim2real 코드·LoRA(라이선스 확인), 법선맵+세그멘테이션 조건, 실루엣 IoU 품질 필터, cross-drape 정렬 요령, 치수 JSON 포맷.
- 미확인: 시뮬레이션 재질/해상도 값(코드 파일 미열람), GitHub 코드 라이선스, 정식 ACM 논문과 보충자료.
