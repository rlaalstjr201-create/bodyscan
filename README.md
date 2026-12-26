<p align="right"><b>English</b> | <a href="README.ko.md">한국어</a></p>

# room-fitting

You usually can't tell if clothes work for you until you try them on in a store, and I'd like to be able to do that at home. This project takes a shop's product photos and size chart, builds a sewing pattern from them, and runs a cloth simulation to put the garment on a virtual body. You can turn it around in 3D. I've also got one shirt walking.

I'm building it alone and writing the code with Claude. You can't shop with it yet. Of the seven garments below, only the green tee has passed my own judging. Two pairs of trousers are the newest addition and they're still failing.

<p align="center">
  <img src="docs/media/walk.gif" width="320" alt="A mannequin in a red printed T-shirt walks slowly and stops">
</p>
<p align="center"><sub>Cloth simulation moves the shirt. I lifted the print from the product photos.</sub></p>

<p align="center">
  <a href="#where-i-need-help">Where I need help</a> ·
  <a href="#garments">Garments</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#what-works-and-what-doesnt">What works and what doesn't</a> ·
  <a href="#walking">Walking</a> ·
  <a href="#running-it">Running it</a>
</p>

## Where I need help

Mostly I want to know if I'm going the right way. If the goal is checking fit before you buy, would you keep building a pattern and simulating each garment (about 15 minutes apiece), or use a model that predicts the pattern straight from the photos and only simulate at the end?

And if you've worked with cloth: what would you suspect first when measured fabric values still look stiff? The mesh, the pattern, the damping, or just my rendering?

I also have no good way to prove the fit is right, since I've never compared a result with a real person wearing the same shirt. If you know a public dataset that has garment measurements, body measurements and photos of the person wearing it, please point me at it.

If you think the whole approach is a dead end, I'd like to hear that too, preferably with the reason. Please open an issue. Code comments are in English; the work log and most of the notes are in Korean.

## Garments

![Seven garments built in 3D: a printed T-shirt from the front and back, a green tee, a white tee, a burgundy knit, a plain burgundy tee, blue jeans and wide checked trousers](docs/media/garments.jpg)

Everything in this picture came out of the simulation, and the first two shots are the front and back of one shirt. The trademarks and prints belong to their owners, who have nothing to do with this project.

| Garment | Virtual body | Quality checks | Last AI judging |
|---|---|---|---|
| Green tee, M | 182 cm | pass | 7 and 7, no serious remarks. **Pass** |
| Printed tee, one size (the one walking above) | 176 cm, 78 kg | pass | 6 and 7, 2 serious remarks. **Fail** |
| Plain burgundy tee, M | 160 cm | pass | 7 and 6, 2 serious remarks. **Fail** |
| Burgundy V-neck knit, one size | 176 cm | pass | 6 and 6, 2 serious remarks. **Fail** |
| White tee, L | 182 cm | pass | 5 and 5. **Fail**. Later fixes have not been judged |
| Checked wide trousers, elastic waist | 167 cm | partly checked | 6 and 5, 10 serious remarks. **Fail**. The version in the picture is newer and hasn't been scored |
| Jeans, size 1 | 160 cm | partly checked | Not scored yet |

<sub>As of 2026-12-26. A garment passes when both judges give it 7 or more and neither has a serious remark. The green tee needed a second try: the same drape got 7 and 6 on December 24, and 7 and 7 that evening after I replaced the way its shadows are drawn. Both judges said the green was too minty. I've corrected that since, so the picture shows a colour they haven't seen.</sub>

The quality checks are plain measurements: whether cloth passes through itself or into the body, how far the garment is from the size chart, and how much the fabric stretches. The five tops have zero intersections, no cloth inside the body, and sizes within 0.3 cm of the chart. Trousers have no cloth passing through itself or the body either, but the size check only understands tops for now.

The judges are AI models, so read the scores with that in mind. Two of them look at six views next to the product photos, without being told anything about the project, and score how real the garment looks. When I gave them real photos of people wearing clothes, they answered 9 and 8.

I also simulated two tees with character prints. Both failed the quality checks because the proportions in their product photos didn't match the size chart, which left me no way to work out how big the print really is.

### Trousers

![The jeans from the front and back, and the checked trousers from the front, at an angle and from the back](docs/media/trousers.jpg)

I started dressing bodies in these on December 25. The shoes go on first, then the trousers come down over them, because most of what makes trousers look right happens where the hem lands on the shoe. For the waist I assume a belt or a tailor: the code takes the band in until it fits whoever is wearing it.

The judges' complaints about the checked pair are the low waist, cloth bunched at the heel, and legs that hang like a smooth pipe before crumpling sharply at the ankle. The version above stands with one knee slightly bent. It beat the straight-legged one 5 to 1, and its bent leg folds more below the knee, as it does in the shop's photo.

## How it works

![The sewing pattern, the pieces placed around the body, the draped garment, and the garment with its fabric](docs/media/tee-process-en.jpg)

It starts with the photos. The code reads the garment's outline and landmarks, builds a pattern from the size chart, and stands the pieces up around the body. Charts often leave out things like sleeve width, so I measure those on the flat-lay photo. If a measurement is off, the run stops there, before it uses any GPU time.

Next, [ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver) sews the pieces together on a free cloud GPU, drapes them and lets them settle. Trousers take a detour: ppf sews them, [NeDO](https://github.com/zhojyu/nedo) pulls them on over the shoes, and ppf finishes the job. I don't paint in any wrinkles.

For the tops, the fabric values are published measurements of similar fabrics, since nobody has measured these particular garments. Trousers aren't there yet. The jeans use about 8 times the measured bending stiffness everywhere except near the ankles, because that's what looked most like the photo, and the checked pair borrows the values of a sweater knit until I find measurements for fleece.

Then the fabric and print from the photos go onto the mesh and the quality checks run. If they pass, an AI that knows nothing about the project sees the old and new versions side by side, in random order, and picks one. I keep the winner. Scoring only happens at the end.

## What works and what doesn't

I can build T-shirts and a V-neck knit from product photos and a size chart, and two pairs of trousers with a lot more hand-holding. Front and back prints end up where they should, as long as they fit inside the body panel. I can also swap between sizes M and L on virtual bodies made from a height and weight, and all four combinations I tried pass the quality checks. And I can make a body walk in the shirt.

The main problem is that the clothes don't look real enough. The judges keep saying they're too smooth and stiff like a tube.

It also breaks on clothes it hasn't seen. On December 16 I tried 20 new tops and not one made it to the end. After fixing the code I reran 10 T-shirts; 5 finished the simulation and 2 of those passed the quality checks. One top takes about 15 minutes; trousers take longer, and their code still lives in my experiments folder, so a new pair won't build by itself. I can't do hoodies, shirts or anything with a zip.

Nor can I show that the fit is right, because I haven't yet compared a result with a real person of the same build wearing the same garment. Every body you see here is virtual. I'm still checking how accurately a phone video can measure a real one.

My laptop has 16 GB of memory and no NVIDIA GPU, so every simulation has to fit into the free tiers of Kaggle, Modal and Colab.

## Walking

NVIDIA's [Kimodo](https://github.com/nv-tlabs/kimodo) repository includes an example motion of someone walking slowly. I put it on a 176 cm body and simulated 8 seconds in the printed tee, which took about 18 minutes on a free T4.

| Check | Result |
|---|---|
| Cloth passing through cloth | 0 (7 frames checked) |
| Cloth more than 4 mm inside the body | 0 (41 frames checked) |
| Stretch, for 99% of the cloth | 8.6% or less at the worst moment |
| Does the hem follow F = ma? | correlation 0.969, median error 0.07 g (median acceleration 0.40 g) |

To see whether that last check means anything, I ran it on simulations I'd broken on purpose, with no gravity, no air, or double the weight. It caught all of them.

My first version wobbled like thin rubber, because the simulated cloth never lost any energy as it moved. Once I added real air drag and the energy cloth loses when it bends, the hem's swing after stopping dropped from 24 mm to 7 mm at most. I haven't modelled the energy lost in stretching.

The example motion barely swings the arms. The shirt is also an older version than the one in the table, and I've never had a moving garment judged.

## Changing the size or the body

I put the green tee on two virtual bodies in M and L and measured how much room was left around the chest.

| | 182 cm | 170 cm, 80 kg |
|---|---|---|
| M | 19.1 cm | 11.6 cm |
| L | 25.4 cm | 18.1 cm |

Going from M to L also lowers the hem by 1.1 to 1.5 cm, where the chart says 1.0.

The viewer can colour the garment by its distance from the body. On the plain tee below, the shoulders and chest touch while the sides of the waist stand about 6 cm away.

![Front and back of a tee, coloured by the gap between cloth and body](docs/media/tee-ease-en.jpg)

## What I learned

For a while my garments passed the checks and still looked stiff. Much of that was my own doing: to get past a wrinkle check, I had raised the bending stiffness to about 140 times the measured value. Now a top fails if any fabric value differs from the measured one.

Another time, cloth kept sticking out behind the sleeve. I changed the arm angle, the friction and the height I dressed the body from, and it stayed. When I finally measured the sleeve in the product photo, its cap was about 13 cm high and mine was 6.5. Cutting the pattern to match got rid of it, and the new version won its comparison 6 to 0.

The jeans had a dent and a bulge at the hip that I first blamed on side seams of unequal length. Evening those out changed nothing. The cause was that I'd taken 6 cm off the waist by folding it in at the sides, which dragged the side seams inward. Taking it in at the back instead, where a tailor would, made the dent disappear.

I've also learned not to trust a number just because it gets closer to the photo. I once matched the amount of fine wrinkling, and the result lost 0 to 6 for looking like "crumpled paper". If a change loses the comparison now, I drop it, even when the numbers improve.

## Running it

You can't clone this and run it, because I keep the product photos, model weights and virtual bodies out of the repository. On a machine that has them, run this from the top folder:

```bash
# From photos to a 3D garment in one go (simulation runs on Kaggle)
python drape/make_garment.py products/m<product id>:<size>

# View it in 3D: http://localhost:8765/m<product id>.html
python -m http.server 8765 --bind 127.0.0.1 --directory viewer
```

[drape/HARNESS.md](drape/HARNESS.md) lists the other commands, in Korean. I haven't added the walking code or the trousers code to this repository yet.

| Where | What |
|---|---|
| [`drape/`](drape) | Reading photos, patterns, textures, quality checks, viewer and tests |
| [`drape/gpu/`](drape/gpu) | Cloth simulation on free GPUs |
| [`gates.py`](gates.py), [`evidence/`](evidence) | Blocks commits and releases until tests and judging pass, and keeps the records |
| [`STATUS.md`](STATUS.md), [`drape/LOG.md`](drape/LOG.md) | Current state and work log, failures included (Korean) |
| [`charts/`](charts) | Example size charts |
| `fit*.py`, `measure.py` and others at the top, [`blender/`](blender) | Earlier work: measuring body shape from video |

## Built with

| Tool | Used for | License |
|---|---|---|
| [ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver) (ZOZO) | Cloth simulation | Apache-2.0 |
| [NeDO](https://github.com/zhojyu/nedo) | Pulling the trousers on | Apache-2.0 |
| [GarmentCode](https://github.com/maria-korosteleva/GarmentCode) | Sewing patterns | MIT |
| [Anny](https://github.com/naver/anny) (NAVER) | Virtual bodies | Apache-2.0, body data CC0 |
| [Kimodo](https://github.com/nv-tlabs/kimodo) (NVIDIA) | Walking motion (example) | Apache-2.0 |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | Removing photo backgrounds | MIT |
| [DeepFashion2](https://github.com/switchablenorms/DeepFashion2) | Finding garment outlines | Non-commercial research |
| [three.js](https://threejs.org) | 3D viewer | MIT |
| [Blender](https://www.blender.org) | Rendering the walking clip | GPL |
| Claude | Writing code, reading landmarks, comparing and judging | Commercial service |

DeepFashion2 only allows non-commercial research, so the current setup can't be used commercially.
