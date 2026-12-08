# CAD vs Real part check (VizExperts AI Developer Intern assignment)

**Atharva Gupta**, Reg. No. 23BAI11076

Results for every test image: [outputs/](outputs) (`*_report.png`), summary in [outputs/summary.md](outputs/summary.md).

![case 1 result](outputs/case1_TestImage_report.png)

- **Problem 1 (working code):** [part_check.py](part_check.py) takes a real photo, the CAD render, the CAD stencil mask and the part JSON. It decides, for every part in the JSON, whether it is **present**, **absent**, **uncertain** or **not visible in this view**, and draws the result on the CAD and real images.
- **Problem 2 (architecture):** [ARCHITECTURE.md](ARCHITECTURE.md) describes how to also check that present parts are in the correct position and have the correct dimensions.

## Data
The assignment data is not included in this repository. Download the shared `AI_sample_CAD` folder and place it at `data/AI_sample_CAD/` (with its `TestCase2/` subfolder).

## Run
```powershell
pip install -r requirements.txt
python run_all.py                       # all 5 sample images -> outputs/
python make_submission.py               # single combined image (+ PDF) -> submission/
python part_check.py --real data/AI_sample_CAD/TestCase2/BG_00.png --cad data/AI_sample_CAD/TestCase2/FG_00.png --mask data/AI_sample_CAD/TestCase2/Mask_00_00.bmp --json data/AI_sample_CAD/TestCase2/0000.json --out outputs --name case2
```
Each case takes about 10 s on a CPU. For each case, `outputs/` gets:
- `<case>_report.png`: the screenshot to submit (CAD + real image with present parts, real image with absent parts, and a per-part table)
- `<case>_cad_present.png`, `<case>_real_present.png`, `<case>_real_absent.png`: the individual panels
- `<case>_result.json`: per-part status, scores and the matched position

## Data notes
- In the shared Drive folder, `BG_*.png` are the real photos, `FG_00.png` is the CAD render, `Mask_00_00.bmp` is the stencil and `0000.json` maps part names to stencil values.
- `BG_00_TestImage*.png` are edited copies of the real photo:
  - `TestImage`: top-right bolt and washer removed
  - `TestImage2`: top-right bolt moved and enlarged
  - `TestImage3`: top-left bolt head replaced with texture
- `TestCase2` is a second assembly whose real photo is missing the two top M8 bolts.
- The part ID is stored in the mask's red channel. The renderer leaves 1–2 px anti-aliasing lines carrying other parts' IDs along every border, and the code removes them.

## Method
For each part listed in the JSON:
1. **Visibility.** Clean the stencil. A part with almost no visible pixels (hidden behind other parts in this camera view) is reported as *not visible*; the code does not guess.
2. **Outline evidence.** Oriented chamfer matching: what fraction of the part's own silhouette has a photo edge nearby *with the same orientation*. The search covers a small shift / scale / rotation window, because real parts differ from CAD: the registration is off by a few pixels, the real washers are about 1.35× the modelled size, and hex heads sit at an arbitrary rotation. The same outline is also scored at 8 displaced positions around the part. That gives the support you'd get from background clutter alone, and a present part must beat it clearly.
3. **Appearance evidence (small parts).** A missing fastener leaves behind paint, an empty hole, or whatever was pasted in its place, and those can still contain edges. So a fastener must also stand out from the surface around it (Lab colour distance).
4. **Sibling consistency.** If the outline is there but the contrast is low (a washer in shadow), the part is compared with confirmed instances of the same family, e.g. `large_washer_1..5` or `Bolts_M8_1..6`, using rotation-invariant colour/gradient histograms. It is present only if it looks like them. With no confirmed sibling to compare against, the result is *uncertain*.
5. **Unexpected objects (not in CAD).** On the body parts (box / covers), away from every CAD part, the checker looks for photo edges that no edge of the CAD render or mask explains. A compact cluster of them, at least about half the size of the assembly's fasteners, is reported as an *extra object not in the CAD*, together with the confirmed part it looks most like. In case 1 this finds the nut-and-bolt on the box's inner left wall: it is in the real photo but not in the CAD model. Long thin clusters (scratches, dents on edges) and small specks are ignored.
6. **Thin slivers / occlusion.** Some parts show only as a thin strip at the edge of the assembly, like side bolt #27 (`hex nut …1.003`), which sticks out past the box's left wall. For these, only the outline facing the background is matched, in a tight search window. The pixels where the part should be are also compared with the background next to it and with the neighbouring part. If they look like the background (the bedsheet shows through), the part is absent.

## Results on the provided data
| case | present | absent | not visible | extra (not in CAD) | absent parts | expected |
|---|---|---|---|---|---|---|
| case1 BG_00 (original photo) | 13 | 1 | 18 | 1 (nut on inner left wall) | hex nut …1.003 (left-side bolt #27) | the CAD has a bolt sticking out of the left wall; the photo does not ✔ |
| case1 TestImage | 11 | 3 | 18 | 1 | large_washer_1, hex nut …1.021 (top-right bolt + washer), …1.003 | ✔ |
| case1 TestImage2 | 13 | 1 | 18 | 1 | …1.003 | moved bolt is still present ✔ (position = Problem 2) |
| case1 TestImage3 | 12 | 2 | 18 | 1 | hex nut …1.017 (top-left head; its washer kept), …1.003 | ✔ |
| case2 BG_00 | 6 | 2 | 24 | 0 | Bolts_M8_2, Bolts_M8_1 (top two plate bolts) | ✔ |

## Limitations
- **Thresholds tuned on these images.** They were set on these 5 images, which is a very small set. Two calls sit close to a threshold, and the sibling check is what settles them:
  - TestImage3's pasted texture has a contrast of 8.5 against a cutoff of 9.
  - Washer 3 in shadow has a contrast of 6.6.
- **Alignment assumed.** The photo must already be roughly aligned with the CAD render, as in the provided data. A production system estimates the camera pose first (see [ARCHITECTURE.md](ARCHITECTURE.md)).
- **Extra-object check is a detector, not an identifier.** It says something is there that the CAD does not explain, and which known part it resembles. It cannot tell which JSON part it is (for example a hidden M8 nut fitted in the wrong place).
- **Single view.** Parts hidden in this view can't be checked. Adding a second camera view fixes that.
