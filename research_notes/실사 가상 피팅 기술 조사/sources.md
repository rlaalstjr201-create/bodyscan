# 출처 메모 (2026-12-08 조사)

확인 방법: WebSearch 요약 + 일부 WebFetch. "확인 실패" = 쿼터·403·검색 미발견으로 확인 못 함(부재 확정 아님).

## 직접 페이지를 열어 확인한 것
- GarmentCode repo: MIT 라이선스, warp 데이터 생성 문서, Maya+Qualoth 구버전 — https://github.com/maria-korosteleva/GarmentCode
- Codim-IPC repo: Apache-2.0, 설치 문서는 Ubuntu/macOS만 — https://github.com/ipc-sim/Codim-IPC
- FIT (SIGGRAPH 2026, arXiv 2604.08526, 2026-04-09): GarmentCode + GarmentCode용 Warp로 드레이프 → Flux.1-dev LoRA(rank 64)가 노멀맵+텍스트로 재텍스처링, 머리·발만 인페인트 후 합성 — https://johannakarras.github.io/FIT , https://arxiv.org/html/2604.08526
  - 한계: 타이트 정도별로 시뮬 결과 외형이 거의 같음, 상의·정면만

## 검색 요약으로만 확인한 것 (원문 미열람)
- Blender Sheen BSDF(Cycles 전용, Ashikhmin/Microfiber), Principled Sheen Weight/Roughness/Tint — https://www.blender.org/manual/en/render/shader_nodes/shader/sheen.html (직접 열기 403)
- Blender cloth 물성(Bending = 주름 계수 등) — https://www.blender.org/manual/en/physics/cloth/settings/physical_properties.html
- Blender 5.2 LTS(2026-07) Geometry Nodes 기반 실험적 cloth/hair, XPBD Solver — https://digitalproduction.com/2026/07/21/blender-5-2-lts-lands-with-node-physics.md , https://docs.blender.org/manual/sl/latest/modeling/geometry_nodes/simulation/cloth_dynamics.html
- U3M(2018 Browzwear+Vizoo), U3M 1.1(2020) FAB 물성 포함 — https://browzwear.com/about-u3m
- CLO Fabric Kit(경사·위사·바이어스 220x30mm 시편, 굽힘·인장) ~90% 정확 주장 — https://support.clo3d.com/hc/en-us/articles/360041074334-Fabric-Kit-Manual
- Browzwear FAB(두께·인장·굽힘 측정, U3M 저장) — https://help.browzwear.com/en/articles/13065916-fabric-analyzer
- Style3D 해상도 추정 논문(2025) — https://wanghmin.github.io/publication/zhang-2025-pie
- Luible 박사논문(KES-F/FAST → 시뮬 입력) — https://access.archive-ouverte.unige.ch/access/metadata/e0a58cdb-3438-450e-91c6-9ac6a2eea71d/download
- Neural Appearance Model for Cloth Rendering(CGF 2024) — https://arxiv.org/abs/2311.04061
- Gaussian Garments — https://arxiv.org/html/2409.08189v1 ; PGC — https://arxiv.org/pdf/2503.20779 ; MPMAvatar — https://arxiv.org/html/2510.01619v1
- FitControler(2512.24016), SV-VTON(2504.00562), FitVTON(2606.12012)
- IDM-VTON CC BY-NC-SA 4.0 — https://github.com/yisol/IDM-VTON ; OOTDiffusion CC BY-NC-SA(HF 토론) ; CatVTON NC는 FASHN 표 기준(1차 확인 실패)
- FASHN VTON v1.5 Apache-2.0(2026-01-27) — https://github.com/fashn-AI/fashn-vton-1.5
- Qwen-Image-Edit Apache-2.0(모델카드) — https://huggingface.co/Qwen/Qwen-Image-Edit ; Qwen-Image-2.1은 Research License
- Kling Virtual Try-On API 2026-09-15 종료 예고 — https://kling.ai/document-api/api/image/virtual-try-on.md
- Google try-on: 핏 보장 안 함 명시 — https://support.google.com/googleshopping/answer/16253678
- Zalando 가상 피팅룸(2024-10 치수 입력 아바타, 반품 최대 40% 감소 주장) — https://corporate.zalando.com/en/node/10672
- Amazon Fit Review Highlights(2024-01) — https://techcrunch.com/2024/01/08/amazon-turns-to-ai-to-help-customers-find-clothes-that-fit-when-shopping-online/
- CLO-SET AI Visualizer(Beta, 유료) — https://support.clo-set.com/hc/en-us/articles/61771970309657-AI-Visualizer
- Bods×Balmain(2023-11) — https://fashionunited.com/news/business/balmain-introduces-virtual-fitting-with-bods-partnership/2023111756901
- Fit:match — https://builders.intel.com/docs/networkbuilders/revolutionizing-the-fitting-room-experience-with-3d-body-mapping-fit-match-ai-1717497998.pdf
- 무신사 유즈드 AI 피팅(2025-08~) — https://news.mtn.co.kr/article/2026111319592737612 ; 에이블리 AI 피팅룸 — https://www.newsis.com/view/NISX20250724_0003264943
- Houdini Indie $299/년 — https://sidefx.com/products/compare ; Marvelous Indie 견적제(2026-01) — https://digitalproduction.com/2026/01/12/marvelous-designer-adds-indie-pricing-quietly/

## 확인 실패
- 29CM 가상 피팅, 국내 3D 핏 스타트업 최신 현황, Style3D SDK 라이선스, Marvelous 개인 라이선스 현재가, CatVTON 1차 라이선스, Codim-IPC Windows 빌드, FLUX.1 Kontext dev 라이선스, CLO "Vmod" 제품, Style3D 원단 측정기
