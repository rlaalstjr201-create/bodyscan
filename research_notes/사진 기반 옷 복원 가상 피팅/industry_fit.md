# 패션 이커머스 핏 예측 업계 현황 및 한국 플랫폼 실측 규칙 (2026-12 기준)

## Q1. 글로벌 핏 추천 업체는 어떤 입력을 쓰고, 성과를 어떻게 주장하는가

### Takeaway
주류(Fit Analytics, True Fit, Zalando, Amazon)는 구매·반품 결과 데이터와 상품 스펙을 쓰는 협업 필터링형이다. 사용자 신체치수를 직접 입력받는 방식은 3DLOOK, Bold Metrics, Zalando 일부 기능이다. 정확도·반품 감소 수치는 전부 벤더 자체 보고이며 독립 검증은 찾지 못했다.

### Cited Findings
- Fit Analytics(Snap 인수)는 사용자 정보(키, 체형 등)를 비슷한 쇼핑객과 비교하는 ML을 쓰고, 의류·사이즈·핏 정보와 구매·반품 기록 DB를 기반으로 한다고 설명한다. 계정 없이 쓸 수 있다 — [Fit Analytics](https://fitanalytics.com/fit-finder), [Fit Analytics 홈](https://fitanalytics.com/)
- Fit Analytics 자체 주장: 전환율 평균 4~6% 증가, 반품률 2~4% 감소. 사례로 Mammut -20%, 신발 리테일러 -13.5% — [Fit Analytics 사례](https://fitanalytics.com/case-studies) (벤더 자체 수치, 검색 요약 경유)
- True Fit은 "Fashion Genome"(구매·반품 결과 기반 독자 데이터셋)을 쓰며, 신체 치수 직접 측정을 요구하지 않는 방식이라고 설명. 새 상품을 사용자가 이미 산 비슷한 상품에 매핑해 사이즈를 정한다. 상품 스펙(치수 등)을 보유하나 추천에 어떻게 반영하는지는 공개 안 됨 — [True Fit](https://www.truefit.com/post/how-fit-finder-tools-work), [True Fit spec](https://www.truefit.com/fit-intelligence-spec)
- True Fit의 규모 수치(등록 쇼핑객, 브랜드 수 등)는 페이지마다 불일치하고 독립적 정확도 측정은 없다 — [True Fit](https://www.truefit.com/fit-intelligence-spec), [True Fit about](https://truefit.com/about)
- Zalando: 상품 단위 "size flag"(정사이즈 여부), 개인 단위 추천(구매이력·반품사유·프로필 사이즈), 폰 사진 2장/영상 기반 Body Measurements. 추천 커버리지 약 70% 상품. 사이즈 어드바이스가 있는 상품은 없는 상품 대비 사이즈 관련 반품 10% 감소. 가상 피팅룸 파일럿(청바지, Levi's 등)에서 반품률 최대 40% 감소 주장. 전체 반품률 약 50% — [Zalando 기술](https://corporate.zalando.com/en/node/11013), [Zalando 신체치수 기반](https://corporate.zalando.com/en/node/10477), [Zalando 가상피팅룸](https://corporate.zalando.com/en/node/10419), [just-style](https://www.just-style.com/news/zalando-reduces-size-related-returns-with-new-tool/)
- Amazon: 비슷한 핏 선호 쇼핑객/상품을 그룹화해 추천. 구매·반품·불만족 데이터 사용. 브랜드용 Fit Insights Tool(LLM)이 반품·사이즈표 분석을 리뷰와 연결. Fit Review Highlights는 리뷰에서 핏 주제를 요약. 반품 가중 방식은 비공개 — [Amazon](https://www.aboutamazon.com/news/retail/how-amazon-is-using-ai-to-help-customers-shop), [Digital Commerce 360](https://www.digitalcommerce360.com/2024/01/09/amazon-ai-improve-apparel-conversions/)
- 3DLOOK YourFit: 사진 2장으로 신체 치수 산출 후 사이즈 추천. TA3 Swim 6개월 사례에서 사이즈 관련 반품률 9%(사이트 전체 대비 47% 낮음, 시장 평균 대비 76% 낮음), 벤더 주장 최대 48% 감소 — [Textile World](https://www.textileworld.com/textile-world/knitting-apparel/2022/10/3dlooks-virtual-fitting-room-yourfit-achieves-a-47-lower-return-rate-in-a-6-month-case-study/), [TrustRadius](https://www.trustradius.com/products/3dlook-yourfit)
- Bold Metrics: 추천 사이즈를 따른 경우 핏 관련 반품 평균 18% 감소(자사 페이지). G2 32%, Retail Dive 50% 이상 등 수치가 서로 다름. 한 남성복 사례 47.4% — [Bold Metrics](https://boldmetrics.com/capabilities/returns), [Retail Dive](https://www.retaildive.com/news/bold-metrics-debuts-smart-size-chart-to-reduce-online-returns/549938), [G2](https://www.g2.com/products/bold-metrics/reviews)
- 제3자 요약: AI 사이즈 예측 사용 브랜드가 사이즈 관련 반품 10~25% 감소를 보고 — [ClaimLane](https://www.claimlane.com/resources/blog/ai-size-recommendations-online-stores) (2차 출처)

### Inferences
- 상품 실측표를 직접 수치 비교하는 방식(본 프로토타입)은 True Fit/Fit Analytics의 "구매·반품 결과 학습"보다 Bold Metrics·3DLOOK 계열(신체치수→사이즈차트 매칭)에 가깝다.
- 반품 데이터 없이 시작하므로, 초기에는 규칙 기반(신체-의류 ease 비교)이 현실적이고, 사용자 피드백이 쌓이면 학습으로 보정하는 구조가 업계 패턴과 부합한다.
- 반품 감소 수치(2~50%)는 비교 기준이 제각각이라 정확도 목표치로 직접 쓰기 부적절하다.

### Gaps
- Vue.ai, Virtusize, Easysize 등 기타 업체의 입력·수치: 확인 실패(검색 미수행/미완).
- 각 업체가 상품 실측표를 쓰는지 반품 데이터를 쓰는지의 정량적 비중: 확인 실패.
- 3DLOOK과 Bold Metrics의 관계(인수 여부): 확인 실패.
- 어느 업체의 정확도 수치도 독립·동료심사 검증 확인 못함.

## Q2. 한국 플랫폼(무신사, 지그재그, 29CM, W컨셉)의 실측 방식, 오차, 추천 기능, 수집 약관

### Takeaway
무신사는 자체 "사이즈 측정 기준" 페이지와 약 2cm(일부 1cm) 오차 안내, 구매내역 대비 실측 비교형 추천을 제공한다. 단면·총장의 세부 측정 위치는 검색으로 확인하지 못했다. 무신사 robots.txt는 허용 목록 외 봇을 전면 차단하며, 약관 내 크롤링 조항 원문은 확인 실패다.

### Cited Findings
- 무신사는 "아래의 사이즈 측정 기준에 따라 각 제품의 실측을 측정"한다고 안내하며, 입점업체 사정으로 무신사 기준 데이터가 없는 브랜드도 있다. 측정 방법에 따라 "약 2cm 정도의 오차"가 있을 수 있다고 표기(일부 상품은 1cm) — [무신사 real_size](https://www.musinsa.com/app/product/real_size)
- 무신사 실측 서비스는 무신사 측정 방식의 실측표와 고객이 기존 구매한 옷의 사이즈를 비교해 맞는 사이즈를 알려준다. 구매내역이 없으면 마이 사이즈에 옷 치수를 직접 입력. 바지 추천은 벨트를 골반뼈 바로 위에 찼을 때 기준 — [무신사 real_size](https://www.musinsa.com/app/product/real_size)
- 무신사 실측 항목 예: 총장, 어깨너비, 가슴단면, 소매길이 등(제3자 분석 글, 공식 정의 아님) — [tech42](https://www.tech42.co.kr/?p=62631)
- 무신사 robots.txt: 허용 목록의 봇은 일부 경로(/auth/, /mypage/, /order/ 등) 제외하고 허용, Baiduspider와 그 외 모든 봇(`User-agent: *`)은 사이트 전체 Disallow. 미리보기·검색·AI 이용·AI 학습 봇 구분 없이 심사 후 허용 정책 — [무신사 robots.txt](https://www.musinsa.com/robots.txt)
- 지그재그: 리뷰를 AI가 분석해 체형 태그를 자동 생성(리뷰 요약형). 사이즈 추천 엔진 여부는 확인 안 됨 — [지그재그 브런치](https://brunch.co.kr/@zigzag/230)
- 한국 일반 이용약관 사례: 네이버·당근마켓 약관은 자동화된 수집을 명시 금지. 명시 금지 조항 위반 시 계약 위반 민사 책임 가능, 크롤링 자체가 절대 금지는 아니라는 해설 — [이노포레스트](https://www.innoforest.co.kr/report/NS00000366/)

### Inferences
- robots.txt가 기본 전면 차단이므로 무신사 상품 페이지의 자동 수집은 사이트 의사에 반한다고 보는 것이 안전하다. 프로토타입은 사용자가 직접 입력하거나 직접 열람한 실측표를 붙여넣는 방식, 또는 제휴 API/데이터 협의가 적절하다.
- 실측 오차 ±1~2cm는 신체-의류 비교 결과의 신뢰구간을 설정할 때 하한 노이즈로 쓸 수 있다.
- 단면 = 평면에 편 상태에서 한쪽 폭(둘레의 절반)이라는 관행은 업계 통념이나, 이번 조사에서 플랫폼 공식 문구로는 확인하지 못했다.

### Gaps
- 무신사 사이즈 측정법 페이지의 항목별 정의(가슴단면 위치, 총장 기준점(뒤목점/목옆점), 허리단면, 허벅지단면 위치, 밑위 기준): 확인 실패.
- 무신사 이용약관 원문의 자동화 수집 금지 조항: 확인 실패.
- 29CM, W컨셉, 지그재그의 실측 정의·오차 표기·약관·robots.txt: 확인 실패. 29CM 개인정보 페이지가 검색에 잡혔으나 수집 조항 확인 안 함.
- 무신사 사이즈 추천의 정확도·반품 감소 수치: 확인 실패(뉴스룸 페이지는 리다이렉트되어 열람 못함).
- Virtusize가 지그재그/W컨셉/29CM에 도입되었는지: 확인 실패.

## Q3. 표준 여유분(ease) 가이드와 KS/ISO·Size Korea 정의

### Takeaway
슬림/레귤러/오버사이즈별 cm 표준값을 공식 표준으로 제시하는 단일 출처는 찾지 못했다. 근거 가능한 값은 학술 논문·패턴 참고서의 범위이며, 핏 단계는 브랜드마다 정의가 다르다. ISO 8559와 KS K 0051 원문은 유료/미열람이다.

### Cited Findings
- 재킷 가슴둘레 여유량 추정 범위 5.17~8.25cm(인체 5~95백분위 기준) — [Fashion and Textiles 2019](https://doaj.org/article/17d3f50927fc45628ee46989f1724c04)
- 35~59세 한국 여성 대상 연구에서 여유량 평균: 바스트 6.2cm, 허리 14.7cm, 힙 4.5cm — [KoreaScience](https://koreascience.kr/article/JAKO201208636391764.pdf) (검색 요약 경유, 원문 미확인)
- 브랜드 예: 휴고보스 셔츠 같은 사이즈에서 레귤러 핏 가슴 101~103cm vs 슬림 핏 96~98cm(약 5cm 차) — [Hugo Boss KR](https://www.hugoboss.com/kr/size-charts/menswear-%EC%85%94%EC%B8%A0/size-chart_BOSS_btm2.html) (플랫 치수 표기 기준 여부는 미확인)
- COS 핏 가이드는 슬림/레귤러/릴랙스드/오버사이즈 단계를 구분하지만 cm 값은 제시하지 않음 — [COS](https://www.cos.com/ko-kr/fitguide/women/t-shirt-fit-guide.html)
- 기성복 통상 ease: 가슴 2", 허리 1", 힙 2" (약 5/2.5/5cm) — [Wikipedia Ease (sewing)](https://en.wikipedia.org/wiki/Ease_(sewing))
- 바지 힙 ease 사례: 표준 직조 바지 패턴은 허리 1/4~1/2", 힙 2"(약 0.6~1.3cm, 5cm). 풍성한 직조 바지는 힙 4~6"(10~15cm) 제안 — [NMSU Making Perfect Pants](https://pubs.nmsu.edu/_c/C227/), [Seamwork](https://www.seamwork.com/sewing-tutorials/complete-guide-to-pants-fitting)
- 직조는 비신축이라 니트보다 훨씬 많은 ease 필요. 슬림 핏은 ease를 줄이되 신축 원단으로 보완. 스판덱스 2~7% 권장(한 출처), 스트레치 직조 팬츠 패턴은 신축 25~30% 또는 라이크라 3~4% 지정(Style Arc 예) — [NMSU](https://pubs.nmsu.edu/_c/C227/), [Style Arc](https://www.stylearc.com/?p=95303)
- ISO 8559-1:2017은 신체 치수 측정의 인체계측 정의(Part 1), ISO 8559-3:2018은 신체 치수표 작성 방법. 사이즈 표기는 의류 치수가 아니라 신체 치수에 기반하며 의류 치수는 문서 범위 밖 — [ISO 8559-1 AFNOR](https://www.boutique.afnor.org/en-gb/standard/iso-855912017/size-designation-of-clothes-part-1-anthropometric-definitions-for-body-meas/xs024438/124513), [ISO 8559-3 AFNOR](https://www.boutique.afnor.org/en-gb/standard/iso-855932018/size-designation-of-clothes-part-3-methodology-of-the-creation-of-the-body-/xs131200/129121)
- 목옆점은 한국 연구에서 승모근·경추점·흉골상절흔 기반으로 정의 제안, 어깨끝점은 의복 구성 연구에서 별도 방법 제안(Size Korea 표준 정의 아님) — [KoreaScience](https://koreascience.kr/article/JAKO200131559975997.pdf)

### Inferences
- 아래는 위 출처를 종합한 작업용 가정이며 표준 아님: 상의 가슴 ease 슬림 약 4~8cm / 레귤러 약 8~14cm / 오버 약 14cm 이상(둘레 기준). 단 단면(플랫)은 이 값의 절반이고, 플랫 가슴단면 x2 - 신체 가슴둘레 = ease로 계산한다. 근거가 약하므로 프로토타입에서는 브랜드 사이즈 데이터로 보정 가능한 파라미터로 둘 것.
- 니트·스트레치 원단은 신체 대비 ease가 0 또는 음수(네거티브 ease)도 정상일 수 있어, 단일 ease 임계값으로 핏을 판정하면 오류가 난다. 신축률 입력이 필요하다.
- 허벅지 ease는 직접 수치 출처를 못 찾아 추정 불가에 가깝다.

### Gaps
- KS K 0051 본문(정의·측정 위치), Size Korea 어깨너비 정의(어깨가쪽점 기준 직선/곡선): 확인 실패.
- 허벅지단면, 밑위 ease 표준값: 확인 실패.
- 니트 vs 직조 ease의 수치 표(공식): 확인 실패.
- ISO 8559-1 본문의 어깨너비 정의: 확인 실패(유료).
