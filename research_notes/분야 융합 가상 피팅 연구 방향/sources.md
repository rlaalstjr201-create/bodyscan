# 출처 메모 (2026-12-08, 분야 융합 조사)

조사 방법: 4개 하위 조사(영화·게임 천 / 섬유 계측·역추정 / 외형 캡처·3D 복원 / 패턴 합성·검증)를 WebSearch·WebFetch로 1회씩 수행. 아무것도 내려받거나 설치하지 않음.
표기: (열람) = 페이지를 직접 열어 확인, (스니펫) = 검색 요약만 봄. "확인 실패" = 검색 미발견·차단·바이너리 PDF 때문에 못 봤다는 뜻이고, 없다는 뜻이 아니다.

## 영화·게임 천
- (열람) WrinkledTensionFields, Chen et al. TOG 2021 "Fine Wrinkling on Coarsely Meshed Thin Shells" — https://github.com/zhenchen-jay/WrinkledTensionFields — GPL-3.0, Windows 실행파일 포함, 정적(quasistatic) 주름
- (열람) Pixar Blended UVs 초록 — https://history.siggraph.org/?p=227348 ; Pixar Tailoring 2022 talk PDF https://research.pixar.com/docs/2022.SiggraphTalks.WG.pdf (본문 바이너리, 확인 실패)
- (스니펫) Pixar Untangling Cloth 2003, 특허 US 6,970,171 — https://patents.google.com/patent/WO2002093479A3/en
- (스니펫) Implicit Untangling (Buffet et al. SIGGRAPH 2019) — https://history.siggraph.org/?p=100181 (HAL은 차단)
- (열람) Rohmer et al. Animation Wrinkling 2010 — https://history.siggraph.org/?p=197284
- (스니펫) Wrinkle maps: Oat 2007 https://www.advances.realtimerendering.com/s2007/Oat%20-%20Wrinkles%20-%20Course%20notes%20(SIGGRAPH%202007).pdf , Unity Blacksmith https://unity.com/vn/blog/technology/wrinkle-maps-in-the-blacksmith , Jimenez https://graphics.unizar.es/papers/JimenezWrinkles_low.pdf
- (열람) Deep Detail Enhancement for Any Garment — https://arxiv.org/abs/2008.04367 (코드 확인 실패)
- (열람) Kavan 2011 physics-inspired upsampling — https://users.cs.utah.edu/~ladislav/kavan11physics/kavan11physics.html ; 특허 US 8,831,919 (스니펫)
- (열람) Huamin Wang 2021 GPU submillimeter wrinkles — https://history.siggraph.org/?p=121285
- (스니펫) UE ML Deformer — https://dev.epicgames.com/documentation/unreal-engine/ml-deformer-framework-in-unreal-engine ; (열람) Panel Cloth Editor https://dev.epicgames.com/documentation/unreal-engine/panel-cloth-editor-overview
- (열람) SNUG https://github.com/isantesteban/snug ; NeuralClothSim https://github.com/hbertiche/NeuralClothSim (라이선스 내용 확인 실패)
- (열람) ISP multi-layer implicit sewing patterns — https://arxiv.org/abs/2305.14100
- (스니펫) Meta 의복 분리 레이어 — https://ar5iv.labs.arxiv.org/html/2106.14879
- 확인 실패: Weta/ILM/DreamWorks 공개 자료, Ubisoft/EA/Activision 신경 천, Disney Research 2020~2025 주름 업샘플링, "Chaos Cloth Generator", Blender Studio procedural wrinkles(403), Disney Raya wrapped clothing PDF 본문

## 섬유 계측·역추정
- (열람) 스마트폰 드레이프 계수 = Cusick (Textiles 5(4):63, 2025) — https://www.mdpi.com/2673-7248/5/4/63
- (스니펫) 캔틸레버 굽힘 길이 IS 6490 — https://archive.org/stream/gov.in.is.6490.1971/is.6490.1971_djvu.txt
- (스니펫) KES B 범위(면 니트 특허 US 5427156), 싱글저지 굽힘 길이(banglajol), Springer s12221-012-1341-z
- (열람) Bouman 2013 hanging fabric 데이터 — https://people.csail.mit.edu/klbouman/materialproperties.html (규모·라이선스 확인 실패)
- (열람) fabric-drape-calibration — https://github.com/SamuelZhu1/fabric-drape-calibration (라이선스 미기재)
- (열람) Image2Garment arXiv 2601.09658 — https://arxiv.org/html/2601.09658v4
- (열람) ChatGarment 재질 점수 방식 — https://arxiv.org/html/2412.17811
- (열람) Bayesian Differentiable Physics (CVPR 2024) — https://arxiv.org/abs/2402.17664 , https://github.com/realcrane/Bayesian-Differentiable-Physics-for-Cloth-Digitalization
- (열람) DiffCloth MIT — https://github.com/omegaiota/DiffCloth
- (스니펫) DiffAvatar https://arxiv.org/abs/2311.12194v2 ; Cloth in the Wind https://arxiv.org/abs/2003.05065v1 ; Physics-guided SfT https://arxiv.org/html/2311.12796v3 ; (열람) DiffCP https://arxiv.org/abs/2311.05141
- (열람) Real-to-sim 직물 벤치마크 — https://arxiv.org/html/2503.16310v1
- (열람) emberwood PR #61 (캔틸레버 보정 커뮤니티 솔버) — https://github.com/shuyi56/emberwood/pull/61
- 확인 실패: 플리스·데님 KES B값, GarmentLab/SoftGym/ClothesNet, Spring-Gaus/OmniPhysGS/NeuMA, Yuksel stitch mesh·Kaldor 니트 시뮬(검색 안 함)

## 외형 캡처·3D 복원
- (열람) FabricDiffusion — https://github.com/humansensinglab/fabric-diffusion (코드 X11, 체크포인트 라이선스 미기재)
- (스니펫) OmniFabric arXiv 2609.30234 — https://arxiv.org/pdf/2609.30234 (코드 확인 실패)
- (열람) Material Palette — https://github.com/astra-vision/MaterialPalette (코드 MIT, 체크포인트 OpenRAIL-M)
- (스니펫) MaterialPicker — https://arxiv.org/html/2412.03225v3
- (열람) Material Anything — https://github.com/3DTopia/MaterialAnything (repo MIT, 체크포인트 확인 실패)
- (열람) FabricBTDF-Recovery — https://github.com/lxtyin/FabricBTDF-Recovery (GPL-3.0)
- (열람) ltc-sheen — https://github.com/tizian/ltc-sheen (Apache-2.0)
- (열람) RGB↔X — https://github.com/zheng95z/rgbx (라이선스 본문 확인 실패)
- (스니펫) Marigold IID — https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1
- (스니펫) GarmentCrafter https://humansensinglab.github.io/garment-crafter ; (열람) Dress-1-to-3 https://dress-1-to-3.github.io ; Garment3DGen https://nsarafianos.github.io/garment3dgen
- 확인 실패: Paint3D·TEXTure·MatFusion·ControlMat·Deschaintre·MaterialGAN·Neural BTF(검색 안 함)

## 패턴 합성·검증
- (스니펫) CADCodeVerify https://arxiv.org/html/2410.05340v2 ; BlenderAlchemy https://arxiv.org/abs/2404.17672 ; BlenderGym https://arxiv.org/html/2504.01786v1 ; ReCAD https://arxiv.org/html/2512.06328v1
- (열람) Inverse Garment and Pattern Modeling (Yu et al.) — https://arxiv.org/html/2403.06841v2
- (열람) GarmentCode MIT — https://github.com/maria-korosteleva/GarmentCode ; FreeSewing MIT(2025-04 Codeberg 이전) https://github.com/freesewing/freesewing
- (스니펫) 립 넥밴드 비율: https://www.chalkandnotch.com/?p=29187 , https://lifesewsavory.com/?p=44075 , https://www.seamwork.com/sewing-tutorials/how-to-sew-a-perfect-neckband
- (스니펫) Seamly2D GPLv3 — https://wiki.seamly.io/wiki/FAQ ; KS K 0050/0051 https://www.standard.go.kr/KSCI/standardIntro/getStandardSearchView.do?ksNo=KSK0050
- (스니펫) ISO 20685-1:2018 허용 오차(2차 출처) — https://braceworks.ca/wp-content/uploads/2021/06/3D-Body-Scanning-has-Suitable-Reliability-17298parker.pdf , https://www.baua.de/EN/Service/Publications/Essays/article2980.pdf?__blob=publicationFile&v=2
- (스니펫) BodyM https://registry.opendata.aws/bodym/ ; SMPL-Anthropometry https://www.github.com/DavidBoja/SMPL-Anthropometry ; SIZER https://arxiv.org/pdf/2007.11610
- (열람) MV-Fashion https://arxiv.org/html/2603.08147v1
- (스니펫) 4D-DRESS https://github.com/eth-ait/4d-dress ; RentTheRunway/ModCloth https://rishabhmisra.github.io/Would-This-Clothing-Product-Fit-Me
- (스니펫) 천 지각 연구: Sigal 2015 https://www.cs.ubc.ca/~lsigal/Publications/siggraph2015_pcloth.pdf , Disney "Sackcloth or Silk?" https://media.disneyanimation.com/uploads/production/publication_asset/113/asset/clothPerception.pdf
- 확인 실패: Size Korea 8차 데이터 이용 조건, SizeUSA, CAESAR 공식 약관, KS 현행 편차, Aldrich ease 표, GarmentCode 소매·커프·칼라 파라미터 문서(docs 404), 자세 정규화 연구(검색 안 함)
