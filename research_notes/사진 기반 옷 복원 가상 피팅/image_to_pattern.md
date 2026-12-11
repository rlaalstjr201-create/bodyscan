# Image-to-sewing-pattern / image-to-garment methods (2022-2026) for a CPU-only Windows try-on prototype

Research date: 2026-12-08. Method: GitHub READMEs/issues, arXiv, HF cards via WebFetch/WebSearch. About 15 tool calls; fetch summaries came from a small model, so details are only as good as the pages. "확인 실패" = could not be verified in this pass (not proof of absence).

## 1. Which methods have released code AND weights, and under what license?

### Takeaway
ChatGarment (Apache-2.0 code) and AIpparel (MIT code + MIT-tagged HF weights) are the only image-to-pattern methods confirmed to have code and weights. ChatGarment's weight license is explicitly unresolved (open issue). DressWild, NGL-Prompter, Design2GarmentCode and GarmentDiffusion have no confirmed weights; Sewformer/NeuralTailor code is public but license/weight status is partly unverified.

### Cited Findings
- ChatGarment: code Apache-2.0; weights are a single `pytorch_model.bin` on SharePoint/OneDrive (not Hugging Face); training dataset ChatGarmentDataset is on HF. — [repo](https://github.com/biansy000/ChatGarment), [Installation.md](https://raw.githubusercontent.com/biansy000/ChatGarment/main/docs/Installation.md)
- ChatGarment issue #31 (Dec 3, 2026): "ChatGarment weights licence for commercial use" is open. Issue #30: SharePoint download blocked by PolicyViolationThrottle. Issue #8: request to put weights on HF (open since Apr 2025). — [issues](https://github.com/biansy000/ChatGarment/issues)
  - Implication: weights license is not stated anywhere I could see -> commercial use of weights = 확인 실패 / treat as unclear.
- AIpparel: HF model card tagged MIT; code repo AIpparel-Code is MIT (LICENCE file). Weights `aipparel_pretrained.pth` on HF; base is llava-hf/llava-1.5-7b-hf and the vision encoder + mm-projector must be downloaded separately. Dataset GCD-MM annotations on HF. — [HF](https://huggingface.co/georgeNakayama/AIpparel), [code](https://github.com/georgeNakayama/AIpparel-Code)
  - Caveat: the MIT tag does not remove LLaVA-1.5/Llama-2 base-model terms and GarmentCodeData dataset terms; those were not checked (확인 실패).
- Sewformer: paper says code/dataset/pretrained models at sewformer.github.io; code at github.com/sail-sg/sewformer; SewFactory dataset (~1M images) at HF `liulj/sewfactory`. License and pretrained availability not stated on project page (확인 실패). AIpparel's paper reports comparing against SewFormer's pretrained model, which suggests a checkpoint exists. — [project](https://sewformer.github.io), [search/AIpparel paper](https://arxiv.org/pdf/2412.03937)
- NeuralTailor (Garment-Pattern-Estimation): MIT; pretrained models stated to exist; input is 3D point clouds, not images. — [repo](https://github.com/maria-korosteleva/Garment-Pattern-Estimation)
- Garment-Pattern-Generator (dataset generator behind NeuralTailor): MIT; needs Maya 2022+; dataset on Zenodo (19 garment types, 20k+ samples). — [repo](https://github.com/maria-korosteleva/Garment-Pattern-Generator)
- GarmentCode (parametric DSL, SIGGRAPH Asia 2023) repo: MIT. — [repo](https://github.com/maria-korosteleva/GarmentCode)
- DressCode (text-to-pattern): README states no license; pretrained SewingGPT and PBR texture models on HF; requires SD 2-1 base. — [repo](https://github.com/IHe-KaiI/DressCode)
- GarmentDiffusion (IJCAI 2025): official repo exists but contains only a project-page site (README, index.html, static); no weights, no license listed. — [repo](https://github.com/Shenfu-Research/Garment-Diffusion), [arXiv 2504.21476](https://arxiv.org/pdf/2504.21476)
- Design2GarmentCode (CVPR 2025): github.com/Style3D/Design2GarmentCode returned a web-template README only (site content CC BY-SA 4.0); no code/weights/instructions visible. Project page style3d.github.io/design2garmentcode. -> code/weights release = 확인 실패. — [repo](https://github.com/Style3D/Design2GarmentCode), [arXiv](https://arxiv.org/abs/2412.08603)
- NGL-Prompter (arXiv 2602.20700, Feb 2026): "code and data will be released for research use"; no license named; no confirmed release. — [paper](https://arxiv.org/html/2602.20700v1)
- DressWild (arXiv 2602.16502, Feb 2026): no code/weights/license statement found in paper. — [paper](https://arxiv.org/html/2602.16502)
- Garment3DGen (Meta, 3DV 2025): arXiv says code publicly available; license and repo URL not seen. — [project](https://nsarafianos.github.io/garment3dgen), [arXiv](https://arxiv.org/abs/2403.18816)
- Other 2026 papers found by search only (not investigated): ReWeaver (2601.16672, sparse multi-view RGB, not single image), InverseDraping (2604.02764, pattern from 3D garment surface via BoxMesh). — [search results](https://arxiv.org/html/2601.16672v2)

### Inferences
- For a product you may ship, AIpparel is the cleanest license story on paper (MIT/MIT) but still has LLaVA/Llama and GarmentCodeData dataset terms to audit. ChatGarment weights should not be assumed commercial-safe until issue #31 is answered.

### Gaps
- Sewformer repo license/weights, Design2GarmentCode and Garment3DGen repo state, and base-model license chains were not verified.

## 2. Which accept a product photo (flat lay or model-worn)?

### Takeaway
ChatGarment, AIpparel, NGL-Prompter, DressWild and Design2GarmentCode(paper) take a single 2D image; Sewformer takes a single image too (synthetic-trained). All were trained/evaluated mostly on synthetic renders; real-world e-commerce robustness is weakly evidenced.

### Cited Findings
- ChatGarment: image -> GarmentCode JSON + patterns; also text and edit. Own docs warn: "may occasionally produce garments with incorrect lengths or widths from input images." — [repo](https://github.com/biansy000/ChatGarment)
- ChatGarment issue #26 (Dec 2025): "Significant visual discrepancy between input image and generated 3D simulation" (title only; body not read). — [issues](https://github.com/biansy000/ChatGarment/issues)
- AIpparel: image and/or text input via `assets/data_configs/inference_example.json`; output sewing patterns; also supports editing. — [code](https://github.com/georgeNakayama/AIpparel-Code)
- NGL-Prompter: single image, training-free; VLM (GPT-5.0 or open Qwen2.5-VL 3B-72B) answers structured questions -> NGL text -> deterministic parser -> GarmentCode params. Handles multi-layer outfits. Re-evaluated vs ChatGarment: Dress4D CD 3.99 (ChatGarment) vs 2.03 (NGL-0-Qwen2.5-72B) / 1.19 (NGL-1-GPT-5.0, but GPT refused ~half the images for privacy); CloSe CD 3.59 vs 2.08; AI-judged ASOS_5K single-layer 2.54 vs 4.80. Authors' own comparisons; Dress4D only four loose outfits. — [paper](https://arxiv.org/html/2602.20700v1)
- NGL-Prompter limitations: inherits GarmentCode limits (no classic collars, halter necks, tie designs); VLMs weak on skirt asymmetry, ruffle volume, cuff size. — same paper
- DressWild: one in-the-wild image, any pose; needs Nano Banana Pro (proprietary VLM) to canonicalize to T-pose, Hunyuan3D-2.0 + SAM3D-Body features. Own-test-split results: panel acc 94.35% vs SewFormer 28.81% and NeuralTailor 25.99% (note authors' split derived from synthetic data). — [paper](https://arxiv.org/html/2602.16502)
- Sewformer: single image -> pattern (ACM TOG / SIGGRAPH Asia 2023); trained on synthetic SewFactory. — [arXiv 2311.04218](https://arxiv.org/abs/2311.04218)
- DressCode: text only (no image input mentioned). — [repo](https://github.com/IHe-KaiI/DressCode)
- GarmentDiffusion: README lists text, image, incomplete patterns as inputs, but no runnable code. — [repo](https://github.com/Shenfu-Research/Garment-Diffusion)
- Garment3DGen: image or text -> stylized 3D garment mesh by deforming a template (not a sewing pattern). Details not fetched. — [project](https://nsarafianos.github.io/garment3dgen)

### Inferences
- Flat-lay product shots are probably closer to training distribution than worn photos for pattern-only methods, but no source tested flat lay specifically (확인 실패).

### Gaps
- No independent real-product-photo benchmark found; all numbers are authors' own. ISP, DrapeNet, and other mesh-reconstruction methods were not researched in this pass (확인 실패).

## 3. Do outputs use GarmentCode / a parametric format exposing measurements? Can they be resized to a size chart? Draped on arbitrary body mesh?

### Takeaway
ChatGarment, AIpparel, Design2GarmentCode, NGL-Prompter, DressWild-type outputs are in GarmentCode-family 2D panel formats, which is the right substrate for resizing; but none exposes a "chest half-width / length / sleeve length" fit-to-chart API. Size fitting must be built on top (panel edge-length editing or GarmentCode design params). Draping in the released pipelines targets SMPL-family bodies via simulators.

### Cited Findings
- ChatGarment outputs final GarmentCode patterns (via GarmentCodeRC, a refined GarmentCode) and drapes with `run_garmentcode_sim.py` using ContourCraft-CG. No built-in tape measurement input. An optional postprocess adjusts garment length and width to a SAM garment mask, using TokenHMR body pose/shape; no explicit measurements as inputs. — [repo](https://github.com/biansy000/ChatGarment), [postprocess.md](https://github.com/biansy000/ChatGarment/blob/main/docs/postprocess.md)
- GarmentCode (pygarment): design parameters in `assets/design_params/*.yaml`, body presets in `assets/bodies/`; body measurements handled by separate "GarmentMeasurements" project; patterns are parametric Python programs, so panel dimensions follow body measurements. — [repo](https://github.com/maria-korosteleva/GarmentCode)
- NGL-Prompter aligns GarmentCode body to the estimated SMPL body, compiles garment to estimated body size. — [paper](https://arxiv.org/html/2602.20700v1)
- DressWild drapes with SMPL-X and CIPC simulation; outputs 2D patterns with panel vertices/curvature/transforms/stitching (so panel geometry is editable). Units/scale handling unstated. — [paper](https://arxiv.org/html/2602.16502)
- DressCode simulates with Maya (Windows only per README), outputs patterns loadable in Marvelous Designer. — [repo](https://github.com/IHe-KaiI/DressCode)
- NeuralTailor/Sewformer predict Garment-Pattern-Generator-style panels (not GarmentCode), generator needs Maya. — [repo](https://github.com/maria-korosteleva/Garment-Pattern-Generator)

### Inferences
- Resizing to shop size-chart numbers: GarmentCode panels are parametric 2D curves, so you can measure chest half-width, length, sleeve length directly from panel edges (2D geometry, no GPU) and rescale panels to match chart values. This is my engineering inference, not a feature any repo documents.
- "Arbitrary body mesh (not only SMPL)": no source showed it. ContourCraft-CG and Warp-based GarmentCode simulation are SMPL-oriented; draping on an arbitrary mesh would need your own cloth simulator/fitting (확인 실패 for any off-the-shelf support).

### Gaps
- Whether GarmentCodeRC exposes its design-parameter schema with measurable sizes per garment was not checked.

## 4. Practicality on a CPU-only Windows laptop (possibly with cloud VLM API)

### Takeaway
ChatGarment and AIpparel are local 7B LLaVA models needing CUDA/Linux: not practical on a CPU-only Windows laptop. The most practical path is NGL-Prompter-style (or Design2GarmentCode-style) VLM-prompting -> GarmentCode params with a cloud VLM, plus `pygarment` (pip, pure Python) for panel geometry. NGL-Prompter code is not confirmed released, so you may have to re-implement that idea.

### Cited Findings
- ChatGarment install: Linux assumed, Python 3.10 conda, `pip install -e ".[train]"`, `flash-attn` (CUDA build), plus GarmentCodeRC and symlinked assets; GPU/VRAM not stated; no Windows steps (points to LLaVA guides). Issue #25 asks about inference GPU memory cost (unanswered in title). Text-generation scripts use GPT-4o to rewrite prompts. — [Installation.md](https://raw.githubusercontent.com/biansy000/ChatGarment/main/docs/Installation.md), [issues](https://github.com/biansy000/ChatGarment/issues)
- AIpparel install: conda py3.10, PyTorch 2.3.1 + CUDA 12.1, tested only on CUDA 12.1; VRAM/OS not stated; LLaVA-1.5-7B base. — [code](https://github.com/georgeNakayama/AIpparel-Code)
- GarmentCode: `pip install pygarment` for core library; full setup needs NVIDIA Warp fork for simulation; Python 3.9; cairoSVG quirks on Windows worked around with bundled DLLs; Windows support not explicitly stated; GPU need unstated. — [Installation.md](https://github.com/maria-korosteleva/GarmentCode/blob/main/docs/Installation.md)
- DressCode: conda env; Blender for render; Maya (mayapy) for simulation, Windows-only; optional ChatGPT interpreter via OpenAI key; no hardware requirements listed. — [repo](https://github.com/IHe-KaiI/DressCode)
- NGL-Prompter: uses frozen VLM (GPT-5.0 or Qwen2.5-VL); logits-constrained decoding needs logit access (not available via typical hosted APIs; the paper does not say how GPT-5.0 was run). GPT-5.0 refused about half of Dress4D images (privacy). Hardware not reported. Optional textured reconstruction uses TokenHMR, SAM, FabricDiffusion (GPU stack). — [paper](https://arxiv.org/html/2602.20700v1)
- DressWild: Hunyuan3D-2.0, SAM3D-Body, Nano Banana Pro, CIPC simulation; trained on one H100; heavy GPU pipeline. — [paper](https://arxiv.org/html/2602.16502)

### Inferences
- Ranking for CPU-only Windows laptop:
  1. Build own pipeline: cloud VLM (Claude/GPT/Gemini) reads product photo -> structured garment attributes (type, neckline, sleeve, length, fit, etc.) -> GarmentCode design params via `pygarment` (CPU, 2D patterns) -> rescale panels to shop size-chart numbers. This mirrors NGL-Prompter/Design2GarmentCode ideas and avoids local GPU. Limited to GarmentCode's garment vocabulary.
  2. Run ChatGarment or AIpparel on a rented cloud GPU (Linux) as a service, returning GarmentCode/pattern JSON to the laptop. Needs weight-license check for ChatGarment.
  3. For try-on visual draping on laptop: a simple 2D->3D panel placement or lightweight cloth step; full simulation (Warp/ContourCraft) wants GPU (Warp has CPU mode in general, but not verified for this fork: 확인 실패).

### Gaps
- Actual VRAM numbers for ChatGarment/AIpparel inference (issue #25 content not read). Whether pygarment pattern generation + SVG export works on Windows CPU in practice: 확인 실패 (only the DLL workaround is documented).

## Per-method quick table

| Method | Input | Output | Code license | Weights | GPU | Resizable | Notes |
|---|---|---|---|---|---|---|---|
| ChatGarment (CVPR25) | image/text | GarmentCode patterns | Apache-2.0 | SharePoint file; license open (#31) | CUDA/Linux | postprocess length/width to mask; chart sizes need custom work | 8 open issues |
| AIpparel (CVPR25) | image/text | patterns (GarmentCodeData-style) | MIT | HF, MIT tag, LLaVA parts separate | CUDA 12.1 | panels editable | 7B LLaVA |
| Sewformer (TOG23) | image | GPG-style panels | 확인 실패 | 확인 실패 (likely exists) | 확인 실패 | panels | SewFactory dataset HF |
| NeuralTailor (2022) | 3D point cloud | panels | MIT | stated | 확인 실패 | panels | needs Maya for data |
| DressCode (SIGGRAPH24) | text | patterns + PBR textures | not stated | HF | not stated | panels | Maya Windows sim |
| Design2GarmentCode (CVPR25) | image/text/sketch (per paper) | GarmentCode programs | 확인 실패 | 확인 실패 | 확인 실패 | yes in principle | repo empty template |
| GarmentDiffusion (IJCAI25) | text/image/partial pattern | edge-token patterns | none listed | none | n/a | n/a | repo is website only |
| NGL-Prompter (Feb26) | image | GarmentCode params | "research use", unreleased | none (VLM frozen) | VLM only | GarmentCode | best fit for API-VLM idea |
| DressWild (Feb26) | image | patterns + textured 3D | unstated | unstated | H100-trained | panels | needs proprietary VLM |
| Garment3DGen (3DV25) | image/text | 3D mesh by template deformation | 확인 실패 | 확인 실패 | GPU likely | no (mesh) | Meta |
