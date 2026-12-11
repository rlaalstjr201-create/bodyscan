# 무료 비전 API 키 등록 목록

## 왜 필요한가

옷 사진에서 기준점을 찍어 줄 비전 모델이 있어야 상품 빌드가 사람 손 없이 끝까지 돌아갑니다. 지금은 Gemini 무료 하나뿐이고, 그것도 모델마다 하루 20회라 금방 바닥납니다.

여기 있는 곳에 가입해 키를 넣으면 `vision.py`가 바로 그 모델을 부를 수 있습니다. 다만 품질 시험(`vision_bench.py`, 모든 점 0.5 cm 안)을 통과한 모델만 실제 빌드에 씁니다.

목록은 FreeLLMAPI 앱 안에 든 제공자 목록에서 뽑았고, 확인된 회사 서비스만 남겼습니다. 출처를 알 수 없는 중개 서버는 뺐습니다. 무료 한도는 자주 바뀌므로 가입할 때 각 사이트에서 직접 확인하세요.

## 지킬 것

- **결제 카드를 등록하지 마세요.** 카드가 붙은 계정은 무료 한도를 넘으면 요금이 나갈 수 있고, 코드로는 그걸 막을 수 없습니다. 예외는 OpenRouter 하나로, 이름이 `:free`로 끝나는 모델만 보내게 코드가 막습니다.
- **같은 서비스에 계정이나 프로젝트를 여러 개 만들어 한도를 늘리지 마세요.** 약관 위반이고 계정이 막힐 수 있습니다.
- **키는 이 파일 한 곳에만 넣습니다:** `C:\Users\rlaal\.config\bodyscan\keys.env`
  - 한 줄에 하나씩 `이름=값` 형식으로 넣습니다.
  - 저장소 폴더나 OneDrive(바탕화면 포함)에는 두지 마세요. 클라우드로 동기화됩니다.
  - 키 값을 채팅에 붙여 넣지 마세요. 저는 파일에서 이름만 읽고 값은 출력하지 않습니다.

## 가입 순서 (추천 순)

| 순서 | 서비스 | 가입 및 키 발급 | keys.env에 넣을 줄 | 시험할 비전 모델 (예시, 가입 뒤 모델 목록에서 정확한 이름 확인) | 메모 |
|---|---|---|---|---|---|
| 1 | NVIDIA NIM | https://build.nvidia.com → 로그인 → 모델 페이지의 "Get API Key" | `NVIDIA_API_KEY=nvapi-...` | `meta/llama-4-maverick-17b-128e-instruct`, Qwen VL 계열 | 무료 개발용. 휴대폰 인증이 있을 수 있음 |
| 2 | Mistral | https://console.mistral.ai → Billing에서 무료 "Experiment" 플랜 선택(카드 없이) → API Keys | `MISTRAL_API_KEY=...` | `mistral-medium-latest`, `mistral-small-latest`, `pixtral-large-latest` | 휴대폰 인증 필요. 무료 플랜은 요청 내용이 학습에 쓰일 수 있음(상품 사진은 공개 사진이라 괜찮음) |
| 3 | Z.ai (GLM) | https://z.ai → 로그인 → API Keys | `ZAI_API_KEY=...` | `glm-4.6v-flash` (무료 Flash) | GLM-V는 물체 위치 찍기(그라운딩)에 강한 편. 중국 회사 서버 |
| 4 | Cloudflare Workers AI | https://dash.cloudflare.com → 가입 → AI → Workers AI → "Use REST API"에서 토큰(Workers AI 권한) 만들기. 계정 ID도 같은 화면에 있음 | `CLOUDFLARE_API_TOKEN=...`<br>`CLOUDFLARE_ACCOUNT_ID=...` | `@cf/meta/llama-4-scout-17b-16e-instruct`, Gemma 4 계열 | 하루 무료 사용량(neurons)이 정해져 있음 |
| 6 | Groq | https://console.groq.com/keys | `GROQ_API_KEY=gsk_...` | `meta-llama/llama-4-scout-17b-16e-instruct` | 매우 빠름. 비전 모델이 지금도 있는지 가입 뒤 확인 |
| 7 | Hugging Face | https://huggingface.co/settings/tokens → "Make calls to Inference Providers" 권한 | `HF_TOKEN=hf_...` | `Qwen/Qwen3-VL-235B-A22B-Instruct` | 무료 크레딧이 월 소액이라 시험용 |
| 8 | Cohere | https://dashboard.cohere.com/api-keys (Trial key) | `COHERE_API_KEY=...` | `command-a-vision-07-2025` | Trial 키는 비상업 용도만. 나중에 서비스로 팔면 못 씀 |

이미 있는 키:
- **Gemini (AI Studio):** `GEMINI_API_KEY`가 `keys.env`에 있습니다.
- **OpenRouter:** `~/agentjrny/.env`에 있고, `:free` 모델만 씁니다.

## 2026-12-11 첫 시험에서 알게 된 것
- GitHub Models: 2026-07-30에 서비스 종료(목록에서 뺌). 지금은 어떤 요청에도 "OK"만 돌려줌. 만든 토큰은 https://github.com/settings/personal-access-tokens 에서 지우고 keys.env의 GITHUB_MODELS_TOKEN 줄도 지우면 됨.
- Mistral: 402 "You need a subscription" → console.mistral.ai의 Billing(또는 Plans)에서 무료 "Experiment" 플랜을 켜야 함(카드 없이, 휴대폰 인증).
- Hugging Face: 401 "Invalid username or password" → 토큰을 다시 만들 것: Fine-grained, 권한 "Make calls to Inference Providers" 체크. 붙여 넣을 때 앞뒤 공백·따옴표 없이.
- NVIDIA·Z.ai: 일시적인 혼잡(503/429), 키는 정상.

## 등록한 다음

말씀만 해 주시면 제가 다음을 돌립니다.

1. **키가 읽히는지 확인:** 키의 이름만 보고, 값은 출력하지 않습니다.
2. **각 모델 품질 시험:**
   ```
   python drape/vision_bench.py nvidia:<모델> mistral:<모델> zai:glm-4.6v-flash ...
   ```
3. **통과한 모델만 허용 목록에 넣기:** 통과한 모델은 `drape/vision_models.json`에 들어갑니다. 빌드는 그 순서대로 쓰고, 한 곳이 막히거나 한도가 차면 다음 곳으로 넘어갑니다.
