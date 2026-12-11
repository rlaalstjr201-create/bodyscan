# Kemelmacher-Shlizerman 논문 조사 (가상 피팅 프로젝트용)

조사일: 2026-12-08. 방법: arXiv 저자 검색 + arXiv HTML 본문(WebFetch 요약 경유). 주의: WebFetch는 소형 모델이 본문을 요약해 돌려주는 방식이라 수치·문구는 원문 대조가 필요하다. 긴 HTML(10만자 초과) 일부는 앞부분만 읽었다(해당 항목에 표기). 코드/데이터 공개는 "논문에서 확인된 범위"만 적었다.

## 1. 전체 목록 (47건, 한 페이지)
출처: https://arxiv.org/search/cs?searchtype=author&query=Kemelmacher-Shlizerman,+I&size=200
(마지막 3건은 두 번째 조각에서 확인. 44번째 항목 직전 1건은 id 잘림 -> 아래 표는 id 확인된 것만)

| id | 제목 | 날짜 |
|---|---|---|
| 2611.34939 | A Mesh for Every Moment | 2026-11 |
| 2607.24729 | MicroZoom | 2026-07 |
| 2607.22924 | Layering Virtual Try-On | 2026-07 |
| 2606.29535 | GarmentZoom | 2026-06 |
| 2604.08526 | FIT: A Large-Scale Dataset for Fit-Aware Virtual Try-On | 2026-04 |
| 2603.11048 | COMIC | 2026-03 |
| 2512.17143 | Pro-Pose | 2025-12 |
| 2510.02291 | Test-Time Anchoring for Discrete Diffusion Posterior Sampling | 2025-10 |
| 2509.12187 | HoloGarment | 2025-09 |
| 2508.14930 | Hybrelighter | 2025-08 |
| 2506.21839 | GenEscape | 2025-06 |
| 2506.13756 | UltraZoom | 2025-06 |
| 2505.23886 | Generating Fit Check Videos with a Handheld Camera | 2025-05 |
| 2503.14505 | MusicInfuser | 2025-03 |
| 2412.05279 | Perturb-and-Revise | 2024-12 |
| 2411.00359 | Linearly Constrained Diffusion Implicit Models | 2024-11 |
| 2411.00225 | Fashion-VDM | 2024-11 |
| 2409.20556 | Inverse Painting | 2024-09 |
| 2408.15239 | Generative Inbetweening | 2024-08 |
| 2406.04542 | M&M VTO | 2024-06 |
| 2404.17104 | Don't Look at the Camera | 2024-04 |
| 2310.08534 | Animating Street View | 2023-10 |
| 2308.14740 | Total Selfie | 2023-08 |
| 2306.08276 | TryOnDiffusion | 2023-06 |
| 2304.06025 | DreamPose | 2023-04 |
| 2302.08504 | PersonNeRF | 2023-02 |
| 2206.13611 | ClearBuds | 2022-06 |
| 2201.04127 | HumanNeRF | 2022-01 |
| 2112.11427 | StyleSDF | 2021-12 |
| 2105.08051 | A Light Stage on Every Desk | 2021-05 |
| 2101.02285 | TryOnGAN | 2021-01 |
| 2012.12884 | Vid2Actor | 2020-12 |
| 2012.07810 | Real-Time High-Resolution Background Matting | 2020-12 |
| 2010.06007 | The Cone of Silence | 2020-10 |
| 2007.13303 | Reconstructing NBA Players | 2020-07 |
| 2004.00626 | Background Matting | 2020-04 |
| 2003.09764 | Lifespan Age Transformation Synthesis | 2020-03 |
| 1812.02246 | Photo Wake-Up | 2018-12 |
| 1809.04765 | Video to Fully Automatic 3D Hair Model | 2018-09 |
| 1809.04764 | 3D Face Hallucination from a Single Depth Frame | 2018-09 |
| 1809.04763 | Head Reconstruction from Internet Photos | 2018-09 |
| 1806.00890 | Soccer on Your Tabletop | 2018-06 |
| 1712.09382 | Audio to Body Dynamics | 2017-12 |
| 1705.00393 | Level Playing Field for Million Scale Face Recognition | 2017-05 |
| (id 확인 실패) | 2017-04/05 제출 항목 1건(제목 확인 실패; 위 1705.00393 또는 인접 항목일 가능성) | 2017 |
| 1512.00596 | The MegaFace Benchmark | 2015-12 |
| 1506.00752 | What Makes Kevin Spacey Look Like Kevin Spacey | 2015-06 |
| 1505.02108 | MegaFace | 2015-05 |

주: 검색 결과 총 47건. 날짜는 arXiv 검색 목록 표기 그대로(2026년 id 포함). 위 표는 확인된 46줄 + 잘린 1건.

## 2. 관련 논문 선별
본문까지 읽은 것: FIT, Fashion-VDM, M&M VTO, TryOnDiffusion, HoloGarment, Fit Check Videos, Pro-Pose, Layering VTO, GarmentZoom, Hybrelighter, A Mesh for Every Moment.
**확인 실패(열지 않음)**: TryOnGAN(2101.02285), Total Selfie(2308.14740), DreamPose(2304.06025), HumanNeRF(2201.04127), PersonNeRF(2302.08504), Vid2Actor, A Light Stage on Every Desk(2105.08051, 인간 재조명 관련), UltraZoom(2506.13756), MicroZoom(2607.24729), Photo Wake-Up 등. 제목만 보고 관련 가능성이 있어 후속 조사 후보로 남긴다.

---
## 3. 논문별 노트

### 3.1 FIT: A Large-Scale Dataset for Fit-Aware Virtual Try-On (2604.08526, SIGGRAPH 2026) -- 최우선
URLs: https://arxiv.org/abs/2604.08526 , https://arxiv.org/html/2604.08526 , 프로젝트 https://johannakarras.github.io/FIT
- 무엇: 기존 VTO가 옷 외형만 옮기고 "어떻게 맞는지"를 무시한다는 문제 제기. 신체·의류 치수가 붙은 합성 데이터셋과 이를 쓰는 fit-aware VTO 기준 모델(Fit-VTO) 제시.
- 입력/출력: Fit-VTO = 사람 이미지 + 플랫레이 의류 이미지 + 신체/의류 치수 -> 착용 이미지. 치수는 텍스트 인코더 대신 Fourier feature 측정 인코더로 주입. Flux.1-dev 기반 flow-matching, LoRA.
- 데이터 제작: (1) GarmentCode로 패턴 생성 후 NVIDIA Warp 물리 시뮬레이션으로 서로 다른 체형에 드레이프. 크로스-바디 실패 방지로 box-mesh 재정렬. 상의/하의 따로 시뮬 후 포즈 변경. (2) 법선맵+텍스트 -> Flux.1-dev 계열로 사실적 재텍스처(기하 유지), 머리/발은 Nano Banana Pro로 인페인팅. (3) 동일 인물 다른 옷 쌍은 인페인팅. (4) VLM으로 try-off(플랫레이) 생성. (5) LLM으로 가슴/股 드레이프 오류 필터.
- 규모/다양성: 논문 본문 기준 학습 1,137,282 + 테스트 1,000, 체형 168종(남82/여86), XS-3XL, 포즈 528, 고유 의류 158,483. (프로젝트 페이지는 학습 1,064,824 / 테스트 5,000으로 다르게 표기 -> 불일치, 어느 쪽이 맞는지 확인 실패.) 실제 이미지 약 33만 장(치수 null)도 함께 학습.
- 치수: 의류는 패턴에서 cm(길이, 가슴너비, 소매, 허리, 아웃심), 신체는 파라메트릭 모델에서 키/가슴/허리/엉덩이.
- 핏 측정: 의류 마스크 IoU(크기 충실도, Fit-VTO 0.955)가 핵심. 그 외 masked L1 identity, SSIM, FID, LPIPS, KID. 비교 대상 Any2AnyTryon, Nano Banana Pro, COTTON, IDM-VTON. 측정 인코더를 T5/CLIP 텍스트로 바꾸거나 FIT를 빼면 크기 충실도 하락(ablation). VITON-HD에서는 IDM-VTON이 일부 지표 우세.
- 저자 명시 한계: 상의만, 정면, 캐주얼 포즈; GarmentCode의 구조 다양성 한계(복잡/다층 의류 불가); 서로 다른 타이트함 정도가 시뮬에서 거의 동일하게 보임; 치수끼리 상관돼 하나를 바꾸면 다른 것이 변함.
- 공개: "모든 데이터와 코드를 공개할 것"(미래형, 실제 공개 여부 확인 실패). 라이선스 논문 CC BY-NC-ND 4.0, 데이터/코드 라이선스는 언급 없음.
- 우리가 가져갈 것:
  1. 평가 지표: 의류 마스크 IoU로 "같은 치수 입력 시 실루엣이 맞는가"를 재는 설계. 우리 시뮬 결과를 같은 방식으로 사이즈표 기반 기대 실루엣과 비교 가능.
  2. 사이즈표(cm) -> GarmentCode 패턴 -> 시뮬이 이미 검증된 파이프라인이라는 선례(우리 접근과 동일 계열).
  3. "기하는 시뮬이 정하고 외형만 diffusion이 칠한다"(법선맵 조건 retexture)는 설계 -> 우리가 던진 질문 "시뮬 기하 변경 없이 사실적 외형"에 대한 직접 선례. 단 FIT는 이를 데이터 생성용으로 쓰고 추론 시 시뮬하지 않는다.
  4. 데이터 공개 시 학습/검증용 ill-fit 사례(헐렁/꽉 낌) 확보.
- 기각 소지: 시뮬에서 타이트함 차이가 안 보인다는 한계는 우리 드레이프-사진 불일치 문제와 같은 뿌리일 수 있음(소재 파라미터 미반영 추정이나, 논문이 원인을 소재로 단정하지는 않음).

### 3.2 Fashion-VDM (2411.00225)
URL: https://arxiv.org/html/2411.00225
- 무엇: 의류 이미지 + 사람 영상 -> 착용 영상 생성하는 단일 비캐스케이드 비디오 확산(64프레임, 512x384). M&M VTO 확장(3D conv+temporal attention), split CFG, progressive temporal training.
- 데이터: 크롤링 쌍 이미지 약 1,700만, 영상 5.2만(약 390만 프레임), 평가 5천 영상, UBC Fashion. 시뮬/치수 사용 없음.
- 평가: FID/FVD/CLIP, 사용자 5명. 핏 평가 없음.
- 한계: 체형 부정확(clothing-agnostic 입력이 체형 정보를 지움), 가려진 부분 환각, 물리 천 시뮬 없음("정확한 물리 동역학 비시뮬").
- 공개: 벤치마크 데이터셋 공개 예정(얼굴 등 식별 가능 요소 제외), 코드/가중치 언급 없음. CC BY-NC-ND 4.0.
- 가져갈 것: 우리 방식(회전 영상)과 직접 비교될 비디오 기준선. FVD로 시간 일관성 평가 방식. 물리 없이 영상만 생성하는 방식의 한계가 저자 입으로 확인됨 -> 우리 물리 접근의 정당화 근거.

### 3.3 M&M VTO (2406.04542, CVPR 2024)
URL: https://arxiv.org/html/2406.04542
- 무엇: 사람 + 상의/하의/전신 의류 이미지 + 선택적 레이아웃 텍스트 -> 1024x512 착용 이미지. VTO-UDiT. 사람별 파인튜닝은 person feature만(논문 내 용량 수치 불일치 6MB/4GB vs 66MB/44GB).
- 데이터: 약 1,700만 garment-paired + 약 180만 layflat-paired. 파인튜닝용 합성 데이터 체형 2XS-2XL.
- 핏: 논문이 명시: "크기 정보를 포함하지 않고 정확한 핏을 풀지 않는다". 레이아웃은 PaLI-3로 5속성(소매 걷음, 넣어 입음, 겉옷 착용, 열림 등) 라벨.
- 평가: FID, SSIM, LPIPS, 사용자 16명. 핏 지표 없음.
- 공개: 코드/가중치 공개 언급 없음. CC BY-NC-ND 4.0.
- 가져갈 것: "핏/크기는 미해결"이라는 2024년 시점 저자 진술 -> FIT가 이를 메우려 한 것. 레이아웃 속성(tucked/rolled) 라벨은 우리 사이즈표에서 얻을 수 없는 스타일링 정보로 별도 입력 필요함을 시사.

### 3.4 TryOnDiffusion (2306.08276, CVPR 2023)
URL: https://arxiv.org/html/2306.08276
- 무엇: Parallel-UNet, 크로스어텐션으로 의류를 암묵적 워핑. 입력 사람+의류 이미지, 출력 1024x1024.
- 데이터: 약 400만 쌍(같은 사람 같은 옷 다른 포즈), 테스트 6천.
- 평가: FID/KID, 사용자 15명. 핏 평가 없음.
- 한계: 세그/포즈 오류 시 garment leakage, 식별 단서 손실, 배경 단조, 상의 중심.
- 공개: 언급 없음. CC BY-NC-ND 4.0. 3D/물리 방식 논의 없음.
- 가져갈 것: 사실상 인용 기준선. 직접 기여는 작음.

### 3.5 HoloGarment (2509.12187)
URL: https://arxiv.org/html/2509.12187
- 무엇: 1-3장 이미지 또는 영상에서 의류만 A-포즈 360도 스핀 영상으로 생성(주름/가림 제거). 비디오 DiT(Fashion-VDM 기반), 실제 애니메이션과 합성 스핀을 공유 garment 임베딩으로 학습("implicit training").
- 데이터: 실제 1,700만 이미지, 52K 영상, UBC; 합성 3D 에셋 8,473개(TurboSquid/Objaverse 등) 32뷰 렌더. 물리 시뮬 생성 언급 없음.
- 평가: FID, CLIP, FVD, SSIM. Garment3DGen, Gemini 2.5 Flash Image, Stable Virtual Camera, CAT3D 대비 우수.
- 한계: 비대칭/컷아웃 의류, 합성 다양성 제한, 바지/티셔츠 편향, 파인튜닝 30분(TPU), 해상도 제한.
- 공개: 코드/데이터 언급 없음. 프로젝트 페이지 https://johannakarras.github.io/HoloGarment/ , CC BY-NC-ND 4.0.
- 가져갈 것: 상품 사진 몇 장에서 "정규 자세 의류 외형(텍스처/뒷면)"을 얻는 대체 경로. 우리 패턴의 텍스처 소스로 쓸 수 있는지는 검증 필요. 한계: 기하는 크기 충실도 보장 안 함.

### 3.6 Generating Fit Check Videos with a Handheld Camera (2505.23886)
URL: https://arxiv.org/html/2505.23886 (본문 앞 10만자만 읽음, 나머지 확인 실패)
- 무엇: 앞/뒤 거울 셀카 + 폰 IMU 모션 -> 새 배경에서 전신 영상 생성(MimicMotion 기반, multi-reference attention).
- 데이터: 웹 fit-check 영상 1,590개, 합성 이미지 122쌍. 평가 자체촬영 24건(8명), TikTok/UBC.
- 평가: LPIPS/SSIM/PSNR/FID/FVD, 사용자 21명(체형 정확도, 의류 정확도, 사실감 항목 포함: 체형 3.88/의류 4.08/사실감 3.75).
- 한계: 햇빛 그림자, 손/미세 텍스처, 배경 색 이동. 코드 공개 언급 없음, CC BY 4.0.
- 가져갈 것: 사용자 연구에서 "body size 정확도" 문항을 따로 두는 평가 설계. 자체촬영 + 별도 ground truth 영상 쌍 구축 방식(우리 셀프 회전 영상과 유사).

### 3.7 Pro-Pose (2512.17143)
URL: https://arxiv.org/html/2512.17143 (앞 10만자만, 부록 일부 확인 실패)
- 무엇: 사진 한 장 -> 표준 UV 맵 -> 기본 의류(검은 탱크탑+반바지) 입은 SMPL-X 포즈 지정 전신 초상. VTO의 깨끗한 입력용 canonical avatar. Flux.1-dev + LoRA, donor 기반 UV 재포징.
- 데이터: 약 50만(비쌍 47만 + DeepFashion 쌍 3만 + Base Clothing).
- 체형: SMPL-X 단일 이미지 추정 오차가 출력으로 전파(허벅지 부피 손실 등)을 저자가 명시. 체형 다양성 정량화 없음.
- 평가: PSNR/SSIM/FID/LPIPS/OKS/FaceSim/DINOv2/HPSv3, VTO 사용자 연구 10명(71.98% 선호).
- 공개: 프로젝트 https://pro-pose-portrait.github.io , 코드/모델 공개 언급 없음, 논문 CC BY 4.0.
- 가져갈 것: 우리는 스캔 메쉬(다각도)가 있으므로 SMPL-X 단일 이미지 추정보다 낫다. 대신 "UV 텍스처로 신원 분리"와 "포즈 단서 제거 donor 마스킹" 아이디어는 외형 단계 참고.

### 3.8 Layering Virtual Try-On (2607.22924)
URL: https://arxiv.org/html/2607.22924 (앞 10만자만, 부록 "데모그래픽" 절 확인 실패)
- 무엇: 이미 입은 옷 위에 add/swap/remove. Qwen-Image-Edit LoRA. 데이터는 패션 영상 362개에서 합성 29,151쌍 + 레이어링 5,768쌍. 핏/크기/시뮬 없음(사용자 연구 30명, MPS 지표).
- 한계: 상류 세그/인페인팅 아티팩트, 데이터 작음, 시간 역전이 옷 제거를 불완전하게 모사. 코드 공개 언급 없음.
- 가져갈 것: 낮음. 다층 의류는 우리 범위 밖.

### 3.9 GarmentZoom (2606.29535)
URL: https://arxiv.org/html/2606.29535 (앞 10만자만)
- 무엇: 상품 전체샷 + 정렬 안 된 클로즈업 -> 클로즈업 수준 디테일의 고해상도 전체샷(FLUX.1-dev + 4x SR ControlNet, LoRA r512). 데이터 클로즈업 8,547장.
- 평가: LPIPS, DISTS, LSD, 사용자 13명. 물리/소재 모델링 없음. 참조에 없는 질감은 환각.
- 공개: 코드/데이터 언급 없음, 프로젝트 https://jason-31.github.io/garmentzoom
- 가져갈 것: "소재를 싼 증거(쇼핑몰 클로즈업)에서 얻는다"에 대한 외형 쪽 답. 단, 물리 파라미터(두께/강성)는 안 나옴. 참조 문헌에서 FabricDiffusion (arXiv:2410.01801, 2024)만 소재 관련.

### 3.10 Hybrelighter (2508.14930)
URL: https://arxiv.org/html/2508.14930
- 무엇: MR 패스스루 영상을 스캔 메쉬로 만든 셰이딩 필터와 곱한 뒤 가이드 이방성 확산으로 가장자리 오류 보정. 학습은 DIML 깊이 초해상 데이터(방 장면), iPhone 16 Pro 50fps.
- 한계: 그림자와 스캔 기하 오류 구분 불가, 방 장면 1개 메쉬 평가, 인간 재조명은 미검증. 코드 언급 없음.
- 가져갈 것: "메쉬 렌더 셰이딩을 사진에 곱해 기하를 안 바꾸고 조명만 보정"이라는 구조. 사람/의류에 쓰려면 새 검증 필요.

### 3.11 A Mesh for Every Moment (2611.34939)
URL: https://arxiv.org/html/2611.34939 (앞 10만자만)
- 다시점 동기 영상의 동적 장면 프레임별 메쉬(가우시안). 단일 회전 영상/의류 시뮬과 무관. 관련성 낮음. 인체 회전 스캔과 직접 연결되지 않음(다시점 동기 카메라 전제).

---
## 4. 관련 논문들의 related work에서 모은 인용 (우리 관련 우선)
(모두 FIT 논문 related work 등에서 인용된 것. 원문을 직접 열어 확인하지 않았으므로 제목/연도는 인용 표기 기준)

핏/크기 인식 VTO
- COTTON: Chen et al., "Size does matter: size-aware virtual try-on via clothing-oriented transformation try-on network", ICCV 2023 -- 크기 인식 VTO 선행. M&M VTO, FIT 둘 다 인용.
- Kuribayashi et al., "Image-based virtual try-on system with clothing-size adjustment", arXiv:2302.14197, 2023 -- 이미지 기반 크기 조정.
- Yamashita, Nakatani, Ukita, "Size-Variable Virtual Try-On with Physical Clothes Size", arXiv:2412.06201, 2024-12 (초록 직접 확인) -- 실제 치수 반영, 26명 1,524장 데이터셋과 크기 변화 평가 지표 공개라고 주장. 우리 평가 지표 후보.
- Yang et al., "FitControler: Toward Fit-Aware Virtual Try-On", arXiv:2512.24016, ECCV 2026 채택(초록 직접 확인) -- fit layout generator + fit injector, Fit4Men 13,000쌍, 핏 일관성 지표 2개. 코드/데이터 미공개.
- Lewis et al., TryOnGAN, ACM TOG 2021 (저자 본인 논문) -- 체형 인식, 이번에는 열지 않음.

시뮬 + 패턴
- Korosteleva & Sorkine-Hornung, "GarmentCode: programming parametric sewing patterns", ACM TOG 42(6), 2023 -- 우리 사용 도구.
- Korosteleva et al., "GarmentCodeData: a dataset of 3D made-to-measure garments with sewing patterns", ECCV 2024 -- 맞춤 치수 패턴 데이터.
- Macklin, "Warp", NVIDIA GTC 2022 -- GPU 시뮬(우리 Blender 대안 후보, FIT가 사용).

사진에서 패턴 복원
- Liu et al., "Towards garment sewing pattern reconstruction from a single image", ACM TOG 42(6), 2023.
- Li et al., "GarmageNet", ACM TOG 44(6), 2025.
- Bang et al. (CGF 2021, 스캔에서 패턴 추정), Korosteleva & Lee, NeuralTailor(2022), Lim et al. SPnet(2023), He et al. DressCode(2024) -- HoloGarment 인용.
- 사이즈표 + 사진으로 패턴을 만드는 연구는 위 인용에서 발견되지 않음(부재 확정 아님; 확인 실패).

시뮬 + 신경 렌더/최적화
- Li et al., "DiffAvatar: Simulation-ready garment optimization with differentiable simulation", 2023 -- 미분가능 시뮬로 의류 최적화. 소재 파라미터를 이미지로 맞추는 방향의 후보.

소재/텍스처
- Zhang et al., "FabricDiffusion", arXiv:2410.01801, 2024 -- 사진에서 텍스처 전이. 물리 파라미터 아님.
- 소재(물리) 추정 인용은 검토한 논문들(FIT, HoloGarment, GarmentZoom, Layering)에서 발견되지 않음. 이 영역은 이 저자군 문헌으로는 비어 있다(부재 확정이 아니라 읽은 범위 한정).

재조명
- Hybrelighter 인용: Neural Gaffer(NeurIPS 2024), SwitchLight(CVPR 2024), GS3(SIGGRAPH Asia 2024), Weakly-supervised single-view image relighting(CVPR 2023) -- 모두 제목만 확인, 열지 않음.

## 5. 우리 프로젝트에 대한 시사 요약
- 선점: FIT가 "GarmentCode + 물리 시뮬 + 치수 라벨 + 시뮬 기하 고정 retexture" 파이프라인으로 대규모 데이터를 이미 만들었다. 단 최종 모델은 치수 입력 -> 이미지 직접 생성이라 추론 때 시뮬을 안 쓴다. 우리는 특정 몸+특정 상품을 실제로 시뮬하므로 목적이 다르다(개인 맞춤 충실도).
- 모순/주의: FIT는 "타이트함 정도 차이가 시뮬에서 거의 비슷하게 보인다"고 인정. 소재/핏 민감도가 시뮬의 약점일 수 있음.
- 소재(물리 파라미터) 추정 선행연구는 이 저자 문헌에서 발견 못 함(확인 범위 한정).
