# Problem Statement 2: checking position and dimensions against CAD

**Goal.** For every part that is present, check that it sits in the right place, with the right orientation, and has the right size compared with the CAD model. Return a per-part pass/fail against tolerances, with the measured deviation in millimetres.

The Problem 1 prototype ([part_check.py](part_check.py)) only answers *is it there?*. Its matching deliberately ignores small differences: it searches over a few pixels of shift, ±20° of rotation and 0.9–1.5× scale, so that small differences don't hide a part that is present. For example, in this dataset the real washers are about 1.35× bigger than in the CAD model. Problem 2 has to measure exactly those differences. That needs a metric calibration, an accurate camera pose, and measurement routines written for each kind of feature.

## Pipeline

```mermaid
flowchart LR
  subgraph IN[Inputs]
    CAD[CAD assembly<br/>STEP/mesh + part tree<br/>nominal poses, dims, tolerances]
    IMG[Real images<br/>calibrated camera<br/>optional depth / 2nd view]
  end
  CAD --> R[S1 Render engine<br/>RGB, stencil, depth, edge maps<br/>for any camera pose]
  IMG --> P[S2 Assembly pose estimation<br/>coarse: 2D-3D matches + PnP<br/>fine: render-and-compare]
  R --> P
  P --> RR[Re-render at refined pose<br/>expected mask / edges / depth per part]
  RR --> PR[S3 Presence check<br/>Problem 1 module]
  PR -->|present parts| LOC[S4 Per-part localisation<br/>part-level 2D/6D pose refinement<br/>instance segmentation]
  LOC --> MET[S5 Metrology<br/>feature fitting in metric space<br/>position, orientation, size]
  CAD --> TOL[Tolerances / PMI]
  MET --> CMP[S6 Compare vs nominal<br/>deviation + uncertainty<br/>pass / fail / review]
  TOL --> CMP
  CMP --> REP[S7 Report & feedback<br/>overlays, deviation table, heatmap<br/>QA DB, human review, retraining]
```

## Stages

**0. Setup and calibration (done once per station).**
- Calibrate the camera intrinsics and lens distortion with a checkerboard or ChArUco board.
- Use a fixture with ArUco/AprilTag fiducials at known positions. They give metric scale and a stable reference frame. Without them, scale has to come from the CAD (a known plate width), which is less accurate.
- Keep lighting controlled and diffuse; that matters more than the algorithm for edge accuracy on shiny fasteners.
- Resolution budget: in this dataset the box face (~200 mm) spans ~1800 px, about 0.1 mm/px. With 1–2 px edge noise, the system can resolve about ±0.2–0.3 mm. Tolerances tighter than that need a closer camera or a telecentric lens.

**1. Render engine.** Renders the CAD model (pyrender, Open3D or Blender) from any camera pose and outputs:
- RGB image, stencil (part IDs), depth, and normal/edge maps
- per-part 3D geometry: centroid, axes, and key features such as hole axes, hex across-flats, washer OD/ID and plate corners

This replaces the fixed, pre-rendered `FG` / `Mask` images.

**2. Assembly pose estimation.** Find where the camera is relative to the CAD model.
- *Coarse:* Use fiducials when present. Otherwise match photo keypoints to the rendered CAD (SuperPoint + LightGlue, or a DINOv2 feature matcher, which copes with the render-vs-photo domain gap), lift them to 3D with the rendered depth, then solve PnP + RANSAC.
- *Fine:* Render-and-compare: iteratively minimise the distance between rendered silhouette/edges and photo edges (chamfer or distance-transform cost, Gauss-Newton or LM). Alternatives are a learned refiner such as MegaPose or FoundationPose, which work from CAD alone.
- Use only large, rigid, reliably present parts (the box, the cover) as anchors, so that a misplaced bolt cannot bias the global pose.
- Output: camera pose plus its covariance. The covariance feeds the uncertainty estimate in stage 6.

**3. Presence (Problem 1).** Re-run the presence check on masks re-rendered at the refined pose. Only parts marked present go on to measurement. Absent and not-visible parts are reported as they are.

**3b. Unexpected objects.** The prototype already flags objects the CAD does not explain. In case 1 it finds a nut-and-bolt fitted on the inner left wall, where the CAD model has none. In production these go to stage 4 like the other parts: identify them (which JSON part is it, perhaps one fitted in the wrong hole?) and report them as *misplaced* or *extra*.

**4. Per-part localisation.** For each present part, estimate its own pose, starting from the nominal one.
- *Planar/visible features (fast, single image):* constrained render-and-compare of just that part, optimising its 6D pose (or 3 DoF in the plane it sits on).
- *Learned:* an instance-segmentation model (YOLOv8-seg or Mask R-CNN), or SAM prompted with the CAD-predicted box. Train it on synthetic images generated from the CAD: randomised materials, lighting and backgrounds, plus synthetic defects (missing, shifted, rotated, wrong-size parts). The observed mask/contour is then the measurement input.
- *With depth or a second view:* segment the part's point cloud and run ICP against its CAD mesh to get a full 6D pose.

**5. Metrology.** Measure in the part's own plane, in millimetres.
- For a planar face, the face's pose gives a homography to a rectified, metric top-down view.
- Fit geometric primitives to sub-pixel edges in that view (RANSAC + least squares):
  - circle: washer OD/ID, hole diameter
  - hexagon: across-flats and rotation of a nut or bolt head
  - line/rectangle: plate edges and slot widths
- Derived quantities:
  - **position error** = observed − nominal feature centre (mm, in the assembly frame)
  - **orientation error** = angle between observed and nominal axes (a hex head's rotation about its own axis is usually *not* toleranced, so it is ignored)
  - **dimension error** = fitted size − CAD size
  - **depth/protrusion** (bolt not fully seated) needs depth or a second view, or the head's apparent size changing under perspective

**6. Compare against tolerances.**
- Read tolerances from the CAD PMI/GD&T, or from a per-part-class table: hole position ±x mm, washer OD ±y mm, and so on.
- Propagate the uncertainty from calibration, pose covariance and edge-fit residuals.
- Three-way decision: **pass** if the deviation plus its uncertainty is inside the tolerance, **fail** if the deviation minus its uncertainty is outside it, otherwise **review**. The system does not force a binary verdict when the measurement can't support one.

**7. Reporting and feedback.**
- Overlays: nominal outline vs measured outline per part, with arrows showing displacement. For 3D input, a deviation heatmap on the CAD.
- Per-part table: Δx, Δy, Δθ, Δsize, tolerance, verdict, confidence. A JSON record goes to the QA/MES database.
- Operator corrections on *review* items are stored and used to retrain the stage-4 models and tune thresholds (active learning).

## Design choices
- **CAD-driven, not "golden photo"-driven.** Expectations are rendered from the CAD for whatever pose the camera actually has, so the same system works for new products and new viewpoints without collecting reference photos.
- **Coarse-to-fine, with a robust anchor.** Assembly pose first, from parts that can't be wrong; then each small part relative to it. A single misplaced bolt then shows up as a local deviation instead of skewing everything.
- **Classical geometry for the measurement, learning for robustness.** Learned models find and segment parts under real lighting and clutter; the number that is reported comes from explicit primitive fitting, which can be inspected and has a known uncertainty.
- **Multi-view where it matters.** One view cannot see occluded fasteners. In this dataset 19 of the 32 parts are not visible in case 1. Two or three fixed cameras, or a turntable, cover the whole assembly, and their measurements are fused per part.
- **Runtime.** Pose estimation plus per-part fitting takes about 0.5–2 s per view on a GPU; render-and-compare is the main cost. All parts run in parallel.

## How the prototype maps onto this
| Prototype ([part_check.py](part_check.py)) | Production version |
|---|---|
| Assumes the photo is already aligned with the CAD render | Stage 2: estimate the pose, then re-render |
| Oriented-chamfer search over shift/scale/rotation (tolerant on purpose) | Stage 4: per-part pose refinement whose result *is* the measurement |
| Colour contrast + comparison with sibling parts | Learned part classifier trained on CAD-synthetic data |
| Pixels | Millimetres, via calibration and plane rectification |
| present / absent / uncertain | + in tolerance / out of tolerance / review |
