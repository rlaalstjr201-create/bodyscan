# 문헌 탐색 노트: 사이즈 차트 기반 가상 착용 (discovery)

작성일 2026-12-08. 범위: 하위 문제 A-F, 5가지 탐색 방법. 시드 논문 중 Kemelmacher-Shlizerman/Karras 계열(FIT, TryOnDiffusion, M&M, Fashion-VDM)은 다른 에이전트 담당이라 본문은 읽지 않았고 메타데이터만 확인했다. 다운로드·설치 없음, 공개 API와 웹페이지만 사용.

하위 문제: A 핏/사이즈 제어 VTO와 평가, B 시뮬레이션→사진 변환(기하 보존), C 패턴/파라미터 추정, D 원단 물성 추정, E 모델 체형 불일치·쇼핑몰 모델 체형 추정, F 데이터셋.

## 0. 시드 ID 검증

| 시드 | 확인된 ID | 근거 |
|---|---|---|
| FIT | 2604.08526 (SIGGRAPH 2026, TOG) | https://arxiv.org/abs/2604.08526 |
| TryOnDiffusion | 2306.08276 | OpenAlex가 해당 id로 "A Tale of Two UNets" 반환 https://api.openalex.org/works/arxiv:2306.08276 |
| M&M VTO | 2406.04542 | OpenAlex 동일 방식 확인 |
| Fashion-VDM | 2411.00225 | https://api.semanticscholar.org/graph/v1/paper/arXiv:2411.00225 |
| GarmentCode | 2306.03642 | Semantic Scholar 확인 |
| GarmentCodeData | 2405.17609 | OpenAlex 확인 |
| ChatGarment | 2412.17811 | OpenAlex 확인 |
| Dress-1-to-3 | 2502.03449 | OpenAlex 확인 |
| SIZER | 2007.11610 | OpenAlex 확인 |
| FitVTON | 2606.12012 | https://arxiv.org/abs/2606.12012 |
| SV-VTON | 2504.00562 (제목 "Diffusion Model-Based Size Variable Virtual Try-On Technology and Evaluation Method") | https://arxiv.org/abs/2504.00562 |
| Image2Garment | 2601.09658 (id 모르던 항목) | https://arxiv.org/abs/2601.09658 |

틀린 id는 없었다.

## 1. 상위 후보 순위 (유용도 순)

각 항목: 문제 태그 / 요약 / 가져올 것 / 코드·데이터·라이선스. 라이선스는 명시된 것만 적고, 불명은 "확인 실패".

### 1. FitVTON (A, B) arXiv 2606.12012, 2026-06, PolyU
- 요약: GarmentCode로 의류를 만들고 SMPL-X에 NVIDIA Warp 기반 시뮬레이션으로 입혀 (사람, 옷, 결과) 삼중쌍을 만든 뒤 FLUX.1 Kontext를 파인튜닝한다. 의류·신체 사이즈를 구조화된 텍스트 프롬프트로 넣고, 의류/노출 신체 마스크 보조 헤드와 실사 텍스처 보정 단계(sim2real)를 둔다. 평가용 실사 벤치마크 FittingEffect3K(참가자 10명)와 VLM 점수 프로토콜을 제시. https://arxiv.org/html/2606.12012
- 가져올 것: 우리 파이프라인(GarmentCode+시뮬)과 동일 계열의 사전 사례. 삼중쌍 생성 방식, 텍스처 보정 단계, VLM 기반 핏 평가 프로토콜.
- 한계(저자 명시): 16개 체형 프로토타입이라 제어가 거칠고, 연속적인 신체 치수나 의류 치수는 지정 못 함. 우리의 cm 단위 사이즈 충실도가 차별점이 될 수 있는 틈.
- 선점/반박 플래그: 부분 선점. "시뮬 데이터로 생성 모델 학습"이라는 접근을 이미 실현. 단 추론 시 물리를 쓰지 않고 거친 프롬프트. 논문은 "프롬프트만으로는 핏이 안 나오고 물리 감독이 필요하다"고 주장해 물리 우선 접근을 지지.
- 코드/데이터: https://github.com/ZenoNing/FitVTON (라이선스 NOASSERTION), 데이터 GarmentCodeVTON·FittingEffect3K는 HuggingFace 링크 존재(README). 데이터 라이선스는 확인 실패.

### 2. FIT (A, F) arXiv 2604.08526, SIGGRAPH 2026 (시드)
- 요약: 1.13M 개 시착 삼중쌍과 정밀한 신체·의류 치수를 제공하는 합성(시뮬) 기반 데이터셋. 큰 옷이 작은 사람에게 어떻게 보이는지 같은 ill-fit을 다룸. https://arxiv.org/abs/2604.08526
- 가져올 것: 치수 라벨 포맷, 합성→실사 전이(sim2real) 전략, 평가 설계. 본문은 다른 에이전트 담당.
- 코드/데이터: 저장소 https://github.com/HarryWang355/FIT-VTO, 100K 미리보기 HF 데이터셋 링크(README). 논문 PDF는 CC BY-NC-ND 4.0(arXiv HTML 표기). 데이터 라이선스 확인 실패.
- 플래그: 가장 가까운 선행 연구. 이 방향의 최고 기준선이므로 우리 결과의 비교 대상.

### 3. Image2Garment (D, C) arXiv 2601.09658, 2026-01 (Stanford/Google 등)
- 요약: VLM을 파인튜닝해 사진에서 소재 조성·원단 속성을 추정하고, 경량 Random Forest로 속성을 굽힘/전단/신장/좌굴 강성 같은 물리 파라미터로 변환. 데이터셋 FTAG(케어 라벨 기반)와 T2P(태그→물성 측정)를 새로 구축. https://arxiv.org/html/2601.09658
- 가져올 것: 라벨(혼용률)→물성 파라미터 매핑이 곧 우리 D 문제의 저비용 증거 경로. 물성 파라미터 목록(Browzwear/Marvelous Designer/Blender 호환).
- 코드/데이터: 프로젝트 페이지 https://image2garment.github.io, 저장소 image2garment/image2garment.github.io는 페이지용으로 보임. 학습 코드·데이터 공개 여부는 확인 실패. 논문 CC BY 4.0.

### 4. Dress Anyone: Physically-Based Garment Pattern Refitting (A, C, E) arXiv 2405.19148, PACMCGIT 2025
- 요약: 미분 가능 시뮬레이션으로 3D 의류와 2D 패널을 새 체형에 맞게 재피팅. 한 사이즈로 설계하면 다른 체형으로 변환. https://arxiv.org/abs/2405.19148
- 가져올 것: 쇼핑몰 모델 체형과 우리 체형이 다를 때 의류를 역으로 옮겨 비교하는 E 문제의 직접 도구. 패턴 수준 그레이딩.
- 코드/데이터: 본문에서 링크 확인 실패.

### 5. DressAgent / Inverse Garment Design with Visual Agents (C, E) arXiv 2610.15582, 2026-10
- 요약: 단일 이미지에서 시뮬레이션 기반 폐루프(Tailor/Critic/Orchestrator 에이전트가 편집-시뮬-판정 반복)로 GarmentCode 계열 패턴을 복원. 다층 의류 패턴 15K+ 데이터셋. 측정된 증거까지 사용해 정련. https://arxiv.org/abs/2610.15582
- 가져올 것: "시뮬 결과를 사진과 대조해 패턴을 고치는" 루프 설계는 우리 검증 단계(E)와 동일 구조. API 비용 케이스당 $0.52-1.49(논문 본문).
- 코드/데이터: 프로젝트 페이지 github.io/dress-agent 존재. 코드 공개 여부 확인 실패. 논문 CC BY 4.0.

### 6. MV-Fashion (F, A, D) arXiv 2603.08147, CVPR 2026
- 요약: 80명, 3,273 시퀀스, 7250만 프레임의 다시점 영상. 의미 분할, 탄성 같은 물성 정답값, 3D 점군, 의류만 따로 촬영한 짝 데이터를 제공해 VTON과 사이즈 추정을 목표로 함. https://arxiv.org/abs/2603.08147
- 가져올 것: 실제 의류+치수/물성 라벨+착용 영상이 한 세트인 드문 데이터. 검증 데이터 후보.
- 코드/데이터: 논문은 게재 후 공개 예정이라 서술. 현재 공개 여부와 데이터 라이선스는 확인 실패. 프로젝트 페이지 github.io/MV-Fashion 링크 있음.

### 7. SAFT (D) arXiv 2509.08828, ICCV 2025
- 요약: 단일 단안 RGB 영상에서 템플릿과 미분 가능 시뮬·렌더링으로 직물의 형상과 외관(PBR)을 추정. https://arxiv.org/abs/2509.08828
- 가져올 것: 회전 영상에서 물성을 맞추는 영상 기반 D 경로. 단 의류 아닌 직물 시트 위주일 가능성이 있어 적용성은 확인 필요.
- 코드: https://github.com/vc-bonn/saft (논문 본문 링크). 라이선스 확인 실패.

### 8. Bayesian Differentiable Physics for Cloth Digitalization (D, F) arXiv 2402.17664, CVPR 2024
- 요약: 엄격한 측정 프로토콜로 얻은 소량 데이터(660개 드레이프 이미지·메시)로 베이지안 미분 가능 천 모델을 학습해 불균질 소재까지 물성 추정. https://arxiv.org/abs/2402.17664
- 가져올 것: 드레이프 테스트에서 물성을 얻는 레시피, 데이터셋.
- 코드/데이터: https://github.com/realcrane/Bayesian-Differentiable-Physics-for-Cloth-Digitalization (본문에 코드와 데이터 공개 명시). 라이선스 확인 실패.

### 9. PhysAvatar (D, B) arXiv 2404.04421, ECCV 2024
- 요약: 다시점 영상에서 역렌더링과 역물리로 의류 물성(원단 파라미터)을 경사 하강으로 추정하고 새 조명·동작에서 렌더. https://arxiv.org/abs/2404.04421
- 가져올 것: "물성을 영상으로 맞추고 포토리얼 렌더"라는 우리 목표와 가장 가까운 end-to-end 사례. 우리는 회전 영상 한 대라는 입력 제약이 더 약함.
- 코드: GitHub API가 qingqing-zhao/PhysAvatar 저장소를 찾지 못함(프로젝트 페이지 링크는 있음). 공개 여부 확인 실패.

### 10. FitControler (A) arXiv 2512.24016, ECCV 2026
- 요약: 기존 VTON에 붙이는 플러그인. 핏 인식 레이아웃 생성기와 다중 스케일 핏 인젝터로 핏을 제어. Fit4Men(1.3만 쌍, 상의·하의) 구축. https://arxiv.org/abs/2512.24016
- 가져올 것: 2D 레이아웃 기반 핏 제어와 평가 지표.
- 플래그: 물리 없이 학습된 핏 제어라 물리 우선과 대조되는 경쟁 접근.
- 코드/데이터: https://github.com/tiny-smart/FitControler (라이선스 NOASSERTION).

### 11. SV-VTON (A) arXiv 2504.00562 (시드)
- 요약: 사이즈별 마스크를 만들어 의류 이미지와 비율 혼합하고, 국제 사이즈 표준과의 차이로 사이즈 정확도를 재는 평가 모듈 제안. https://arxiv.org/abs/2504.00562
- 가져올 것: 사이즈 증가분을 표준 사이즈 표와 대조하는 평가 아이디어(우리 "사이즈 차트 대비 충실도" 지표 설계에 참고).
- 플래그: 마스크 확대 기반이라 물리적 핏이 아님. 우리 접근과 대비.

### 12. GeRM (B) arXiv 2604.09304, 2026-04
- 요약: G-buffer(법선/깊이 등)와 텍스트로 제어하는 다중 조건 ControlNet이 물리 기반 렌더(PBR)를 포토리얼로 전이. https://arxiv.org/abs/2604.09304
- 가져올 것: 시뮬 렌더의 G-buffer를 조건으로 사진처럼 만드는 B 문제의 일반 렌더링 기법. 의류 전용은 아님.
- 코드: 본문에서 공개 링크 확인 실패.

### 13. EASE: explicit and local ease control (A, C) arXiv 2606.29419, SMI 2026
- 요약: 파라메트릭 체형 표면에 의류 메시를 심고 삼각형별 이방성 스케일로 여유분(ease)을 직접 변수화, 패턴을 최적화. https://arxiv.org/abs/2606.29419
- 가져올 것: 사이즈 차트 치수를 여유분 분포로 해석하는 방법. 시뮬 없이 ease를 지정.
- 코드: 확인 실패.

### 14. DressWild (C) arXiv 2602.16502, 2026-02
- 요약: VLM으로 포즈를 정규화한 뒤 변환기로 재봉 패턴 파라미터를 직접 예측하는 순방향 파이프라인. 시뮬·텍스처·다층 VTO에 바로 연결. https://arxiv.org/abs/2602.16502
- 코드: 확인 실패. 저자 Huamin Wang 이름이 검색에 걸렸으나 소속(Style3D 여부)은 확인 실패.

### 15. ReWeaver (C) arXiv 2601.16672, CVPR 2026
- 요약: 4개 시점 RGB에서 솔기·패널·연결성을 2D/3D로 예측해 위상이 정확한 시뮬 가능 의류를 복원. https://arxiv.org/abs/2601.16672
- 코드: 확인 실패.

### 16. AIpparel (C) arXiv 2412.03937, CVPR 2025
- 요약: 12만 의류 멀티모달 데이터로 LMM을 파인튜닝해 텍스트·이미지→재봉 패턴, 편집. https://arxiv.org/abs/2412.03937
- 코드: 저장소 georgenakayama/AIpparel 존재(라이선스 없음, 별 0, GitHub API). 데이터 공개 여부 확인 실패.

### 17. Gaussian Garments (D, B) arXiv 2409.08189, 3DV 2025 (Black 계열 확인 필요)
- 요약: 다시점 영상에서 메시+가우시안 텍스처 의류를 복원하고, GNN을 파인튜닝해 실제 의류 거동을 재현. https://arxiv.org/abs/2409.08189
- 가져올 것: 실제 의류를 실사 외관으로 시뮬 자산화하는 흐름.

### 18. Inverse Garment and Pattern Modeling with a Differentiable Simulator (C) arXiv 2403.06841, CGF 2024
- 요약: 3D 착의 형상에서 2D 패턴을 복원하고 미분 가능 시뮬로 정련. https://arxiv.org/abs/2403.06841
- 가져올 것: 패턴 치수를 시뮬 오차로 보정하는 수치 최적화.

### 19. Estimating Cloth Elasticity Parameters From Homogenized Yarn-Level Models (D) arXiv 2401.15169, MIG 2024
- 요약: 표준 실 인장 시험의 영률에서 셸 재료 파라미터를 도출하는 정방향 파이프라인. https://arxiv.org/abs/2401.15169
- 가져올 것: 값싼 측정(실 인장)에서 시뮬 파라미터로 가는 경로.

### 20. FabricDiffusion (B, C 텍스처) arXiv 2410.01801, SIGGRAPH Asia 2024
- 요약: 한 장의 옷 사진에서 왜곡 없는 타일링 텍스처를 추출해 3D 의류 UV에 입힘. https://arxiv.org/abs/2410.01801
- 가져올 것: 상품 사진→UV 텍스처 단계. 저장소 humansensinglab/FabricDiffusion는 GitHub API에서 Not Found(주소 달라졌을 수 있음, 확인 실패).

### 21. LoBoFit: Flexible Garment Refitting (A, E) arXiv 2605.07450, 2026-05
- 요약: 국소 본 매핑 블렌딩으로 의류를 다른 아바타에 재피팅(시뮬 없이). https://arxiv.org/abs/2605.07450
- 가져올 것: 체형이 다른 모델 사진과 비교할 때 빠른 근사 재피팅.

### 22. Body-Band Suit (E, A) VRST 2026, DOI 10.1145/3822517.3848746
- 요약: 같은 참가자에게 물리적 보정 수트로 체형 조건을 단계별로 바꿔 VTON의 체형 강건성을 평가. https://doi.org/10.1145/3822517.3848746
- 가져올 것: 체형 변수를 통제한 실사 평가 설계(E).

### 23. Proportional validation of digital avatars for reliable 3D garment simulation (E) Res. J. Textile Apparel 2026
- 요약: 소프트웨어 생성 아바타의 비례 왜곡이 가상 핏에 주는 영향을 PDIw 지수와 Bland-Altman으로 분석(바지 38 사이즈, 5쌍). https://doi.org/10.1108/rjta-07-2026-0223
- 가져올 것: 아바타 체형 오차가 핏 판정을 흔드는 정도를 정량화하는 지표 아이디어. 표본이 작은 개념 증명 수준.

### 24. Single Camera based Simulation and Try-on Ready Avatar Modeling (B, E) arXiv 2610.34223, TVCG
- 요약: 단안 영상/단일 이미지에서 이중층 GS-메시 표현으로 의류와 신체를 분리해 시뮬 가능 아바타를 재구성. https://arxiv.org/abs/2610.34223
- 가져올 것: 우리 입력(회전 영상)과 가장 가까운 아바타 복원 사례. 코드 확인 실패.

### 25. Stitched Embeddings (C) arXiv 2607.00829 / NGL (C) arXiv 2602.20700 / SARA (B) arXiv 2611.28101
- Stitched Embeddings(Pons-Moll 그룹 확인): 시뮬 없이 3D 의류와 패턴을 하나의 잠재공간으로 묶음. https://arxiv.org/abs/2607.00829
- NGL(Black 그룹 검색에서 포착): 전용 언어로 VLM 출력을 유효 패턴으로 변환, 학습 불필요. https://arxiv.org/abs/2602.20700
- SARA: 확대 수준을 알려 주는 참조 어텐션과 원단 매크로 사진을 참조로 써 상품 사진→착용 사진에서 디테일 보존. https://arxiv.org/abs/2611.28101 (우리에게는 원단 클로즈업 활용 아이디어)

## 2. 하위 문제별 빈틈 (참고)
- A: 연속 치수(cm)로 핏을 제어하고 사이즈 차트와의 정합을 정량 평가한 연구는 이번 검색에서 FitVTON/FIT/FitControler/SV-VTON 안에서는 거칠거나 간접적이었다. 다른 곳에 있을 가능성은 확인 실패.
- D: 라벨→물성(Image2Garment), 영상→물성(PhysAvatar, SAFT), 측정→물성(Bayesian, yarn) 세 갈래 확인.
- E: 쇼핑몰 모델 체형을 사진에서 추정해 드레이프를 검증하는 직접 논문은 이번에 못 찾음(확인 실패, 부재 확정 아님). 인접 도구는 Dress Anyone, LoBoFit, ClothHMR(arXiv 2512.17545, 제목만 확인).
- B: 시뮬 결과를 기하 보존하며 사진화하는 의류 전용 연구는 FitVTON의 텍스처 보정이 가장 가까움. 일반 도구로 GeRM.
- 업계(Zalando, ZOZO, Amazon, Google Shopping, Style3D): arXiv 검색에서 관련 논문을 못 찾음. 쿼리와 이름 매칭의 한계 때문에 "확인 실패"로 기록.

## 3. 공동 인용(co-citation) 결과
OpenAlex 기준(시드 11개, 인용한 쪽 + 참고문헌 쪽). 시드 간 겹침이 컸던 항목.
- 시드 5개가 공통 인용한 논문: "Generative AI in Fashion: Overview"(2025), "How to Build Digital Humans?"(2026, CGF), FIT, "What You See Is What You Wear"(TVCG 2026), GarmageNet(arXiv 2504.01483).
- 시드 4개가 공통 인용: FitVTON, Image2Garment, ReWeaver, Garment Particles, Inverse Garment Design with Visual Agents, Textile IR, BodyWeave, MV-Fashion(3개), DressWild(3개), InverseDraping(3개) 등.
- 두 시드 이상이 인용한 VTO 계열: FitControler, SV-VTON, Voost, DiT-VTON, Dress-ED, MMTryon 등(MM+TryOnDiff 겹침).
- 공통 참고문헌(3개 이상 시드): VITON/VITON-HD/DressCode/StableVITON, Deep Fashion3D, BCNet, CLOTH3D, "Towards Garment Sewing Pattern Reconstruction from a Single Image" 등 고전. 새 정보는 적음.
- 주의: OpenAlex에서 TryOnDiffusion의 인용 논문은 299건 중 200건만 수집(페이지 처리 한계). 전수 아님.
- 주의: Semantic Scholar 그래프(citations/references)는 429로 시드 대부분 확인 실패(아래 평가 참조). 이 절은 OpenAlex만 근거.

## 4. 찾는 방법 평가

| 방법 | 결과 | 다른 방법이 놓친 것을 잡았나 | 잡음 |
|---|---|---|---|
| 1. 인용 그래프 | OpenAlex 성공, Semantic Scholar 그래프 429 (11개 시드 첫 호출 중 8개가 429, 재시도 없이 OpenAlex로 전환했으므로 S2 그래프는 전 시드 확인 실패로 기록) | 최다. 2026 신작(Image2Garment, ReWeaver, MV-Fashion, DressWild, InverseDraping, Body-Band Suit)을 공동 인용으로 포착 | 중간. 설문·비관련 저널 논문 다수 |
| 2. S2 추천 | 시드 5개 모두 성공(재시도 포함) | 일부. 텍스트상 "Proportional validation of avatars", "fabric simulation system(e-commerce)", SARA, Single Camera 아바타 | 높음. 안경 시착, 손 포즈 등 엉뚱한 결과 절반 이상 |
| 3. arXiv 키워드 | 성공 | fit-aware 계열(FitControler)과 재봉 패턴 목록은 정확. D/E 쪽 구문(fabric parameter 등)은 0건 | 낮음~중간. 구문 일치가 엄격해 놓침이 많음 |
| 4. 큐레이션 목록 | 성공(GitHub README) | D 분야(SAFT, Bayesian Diff. Physics, PGC, Φ-SfT)와 LoBoFit을 잡음 | 낮음. 단 날짜순 정렬이 없어 신작 발견은 약함 |
| 5. 저자 추적 | arXiv au: 와 OpenAlex 저자 검색 모두 동명이인 문제(Korosteleva 물리학자, Huamin Wang 다수) | 소수(FittedGenes, Stitched Embeddings, NGL, Gaussian Garments) | 높음 |

결론: 1(OpenAlex 공동 인용)이 가장 생산적이고, 4(큐레이션)는 D 분야 보완에, 3은 핏 계열 확인에 유용. 5는 효율이 낮고 2는 노이즈가 큼.

## 5. 월간 재실행 레시피
1. 시드 id를 OpenAlex로 변환: `https://api.openalex.org/works/arxiv:<id>?select=id,referenced_works,cited_by_count`
2. 인용한 논문 수집: `https://api.openalex.org/works?filter=cites:<W-id>&select=id,title,publication_year,primary_location&per-page=200&cursor=*` (cursor 반복, 200건 초과 시 페이지 필요). 시드 2개 이상에 걸리는 논문을 신규 후보로 추림.
3. 추천(보조): `https://api.semanticscholar.org/recommendations/v1/papers/forpaper/arXiv:<id>?fields=title,year,externalIds&limit=50` (429가 잦아 호출 간 5초 대기, 최대 6회 재시도).
4. arXiv 쿼리: `https://export.arxiv.org/api/query?search_query=<쿼리>&sortBy=submittedDate&sortOrder=descending&max_results=25` 에 `all:"fit-aware" AND all:try-on`, `all:"sewing pattern" AND all:image`, `all:"garment size" AND all:try-on`, `all:"physically based" AND all:"virtual try-on"`, `abs:"fit" AND abs:"ease" AND abs:"garment"`. 호출 간 4초 대기.
5. 큐레이션: https://raw.githubusercontent.com/Shanthika/Awesome-3D-Garments/main/README.md 와 https://raw.githubusercontent.com/Zheng-Chong/Awesome-Try-On-Models/main/README.md 를 diff.
6. OpenAlex 키워드: `https://api.openalex.org/works?search=<구문>&filter=from_publication_date:<지난달>&per-page=25` (D/E처럼 arXiv 구문이 약한 영역을 보완).
7. 새 후보는 `https://export.arxiv.org/api/query?id_list=<ids>` 로 초록을 받고, 코드는 `https://api.github.com/search/repositories?q=<제목>` 로 확인.

## 6. 확인 실패 항목
- Semantic Scholar 그래프 API: 시드 대부분에서 429. 해당 경로 기반 공동 인용은 확인 실패(OpenAlex로 대체).
- Image2Garment, DressWild, ReWeaver, Dress Anyone, DressAgent, GeRM 등의 코드/데이터 공개 여부.
- Zalando, ZOZO, Amazon, Google Shopping, Style3D 소속 논문: arXiv 문자열 검색으로는 관련 항목 미발견(부재 확정 아님).
- Tuanfeng Wang, Chaitanya Patel의 2025-03 이후 의류 관련 논문: 이름 검색에서 미발견(확인 실패).
- E 문제의 "쇼핑몰 모델 체형 추정" 직접 논문.
