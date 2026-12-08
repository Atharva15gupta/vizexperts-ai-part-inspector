"""
CAD-vs-Real part presence checker
VizExperts - AI Developer Intern assignment, Problem Statement 1

Inputs (one camera view)
  real : photo of the physical assembly, taken from (approximately) the CAD camera pose
  cad  : render of the CAD model from that pose
  mask : stencil image rendered from the CAD model; part id = pixel value (red channel)
  json : {"<mask>": [{"Name": ..., "StencilValue": ...}, ...]}

Output
  per part: present / absent / uncertain / not_verifiable  (+ scores and found pose)
  images  : CAD + Real with present parts highlighted, Real with absent parts highlighted,
            and one combined report image; plus a JSON report.

Method (classical CV, no training data needed)
  The stencil tells us where every CAD part must appear in the photo and what its
  silhouette looks like. For each part:

  0. Visibility. The stencil is cleaned (the renderer leaves 1-2 px anti-aliasing lines
     with other parts' ids along borders). Parts with too little visible area, or only a
     thin sliver, cannot be judged from this view -> NOT_VERIFIABLE (never guessed).

  1. Outline evidence (geometry). Oriented chamfer matching: the fraction of the part's
     own silhouette pixels that have a photo edge nearby *with the same orientation*.
     Searched over a small similarity-transform window, because real assemblies differ
     from CAD (registration off by a few px, washers bigger than modelled, hex heads at
     an arbitrary rotation). The same outline is also matched at 8 displaced positions
     around the part: that "chance" level says how much support mere clutter gives.
     Present needs support >= ABS_THRESH and >= chance + MARGIN.

  2. Appearance evidence (small parts only). A missing fastener leaves behind the
     surface it sat on (paint, an empty hole, whatever was pasted there), which often
     still contains *some* edges. So small parts must also stand out from the surface
     around them (Lab colour distance >= MIN_CONTRAST) ...

  3. ... or, when the contrast is low (a washer in shadow), look like a confirmed
     instance of the same part family (large_washer_1..5, Bolts_M8_1..6 ...), compared
     with rotation-invariant colour/gradient histograms. With no confirmed sibling to
     compare against the part is reported UNCERTAIN.

Usage
    python part_check.py --real BG_00.png --cad FG_00.png --mask Mask_00_00.bmp \
                         --json 0000.json --out outputs/case1 [--name case1]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

# ------------------------------------------------------------------ parameters
WORK_LONG_SIDE = 2000        # processing resolution (long image side, px)
N_BINS = 8                   # edge-orientation bins over 180 deg
CANNY_LO, CANNY_HI = 20, 60  # edge detector thresholds
TOL = 3.0                    # chamfer tolerance, px (+1% of part size)
SHIFT = 8                    # minimum translation slack searched, px
SMALL_SCALES = (0.92, 1.0, 1.08, 1.17, 1.26, 1.36, 1.47)
SMALL_ROTS = (-20.0, -10.0, 0.0, 10.0, 20.0)
SMALL_PART = 0.15            # part extent < 15% of the image side -> "small part"

MIN_VISIBLE_PX = 250         # (work res) less visible area -> not verifiable
MIN_OUTLINE_PX = 40
MIN_THICKNESS = 10           # px at work res; thinner visible slivers are not verifiable
SLIVER_THICKNESS = 20        # px at work res; thinner parts are judged on their background-facing edge only
SEE_THROUGH_DIST = 0.30      # sliver this close to the background next to it = background visible

ABS_THRESH = 0.60            # min outline support
MARGIN = 0.20                # min outline support above local chance level
MIN_CONTRAST = 9.0           # Lab distance part-vs-surroundings ("clearly there")
SIBLING_DIST = 0.30          # max histogram distance to a confirmed sibling

STATUS_COLORS = {            # BGR
    "present": (96, 190, 46),
    "absent": (60, 60, 230),
    "uncertain": (18, 156, 243),
    "not_verifiable": (150, 150, 150),
    "extra": (200, 40, 170),         # unexpected object, not in CAD (purple)
}


@dataclass
class PartResult:
    name: str
    stencil: int
    status: str                      # present | absent | uncertain | not_verifiable
    visible_px: int                  # visible pixels in the CAD view (full res)
    bbox: tuple                      # x, y, w, h (full res)
    outline_support: float = 0.0     # 0..1
    chance_support: float = 0.0      # 0..1
    contrast: float = 0.0            # Lab distance to surroundings
    sibling_dist: float | None = None
    found_offset_px: tuple = (0.0, 0.0)  # where the outline matched best (full res)
    found_scale: float = 1.0
    found_rot_deg: float = 0.0
    turned_deg: float | None = None   # set when the part is clearly turned vs the CAD
    reason: str = ""
    # internal (not serialised)
    _mask_full: np.ndarray | None = field(default=None, repr=False)
    _mask_found: np.ndarray | None = field(default=None, repr=False)
    _desc: list | None = field(default=None, repr=False)
    _fit: tuple | None = field(default=None, repr=False)

    def to_json(self):
        d = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        d["found_offset_px"] = [round(float(v), 1) for v in self.found_offset_px]
        return d


# ------------------------------------------------------------------------- io
def load_bgr(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:  # composite alpha over white
        a = im[..., 3:4].astype(np.float32) / 255.0
        im = (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    return im


def load_parts(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    parts = next(iter(data.values())) if isinstance(data, dict) else data
    return [{"name": p["Name"], "stencil": int(p["StencilValue"])} for p in parts]


def load_stencil(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        # the id is stored in the red channel (BGR index 2); other channels are 0
        m = m[..., 2] if m[..., 2].any() else m.max(axis=2)
    return m


# --------------------------------------------------------------- mask helpers
def clean_part_mask(m: np.ndarray) -> np.ndarray:
    """Remove the renderer's anti-aliasing residue (thin lines carrying this id along
    the borders of other parts) and tiny leftover specks."""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= max(60, 0.05 * areas.max())
    return keep[lab].astype(np.uint8)


def hull_fill(m: np.ndarray) -> np.ndarray:
    """Filled convex hull per component (closes holes and C-shapes, e.g. a washer
    partly hidden by its bolt head)."""
    out = np.zeros(m.shape, np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        cv2.fillConvexPoly(out, cv2.convexHull(c), 1)
    return out


def part_outline(mask_p: np.ndarray):
    """The part's *own* silhouette pixels and their normal direction (deg mod 180).
    Border pixels facing something that lies inside the part's hull (a bolt head on a
    washer, a hole in a plate) belong to that other part and are left out."""
    k = np.ones((3, 3), np.uint8)
    inside = ((hull_fill(mask_p) > 0) & (mask_p == 0)).astype(np.uint8)
    inside = cv2.morphologyEx(inside, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    near_inside = cv2.dilate(inside, np.ones((5, 5), np.uint8)) > 0
    border = (cv2.morphologyEx(mask_p, cv2.MORPH_GRADIENT, k) > 0) & (mask_p > 0) & ~near_inside
    f = cv2.GaussianBlur(mask_p.astype(np.float32), (7, 7), 2.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    ys, xs = np.nonzero(border)
    ang = np.degrees(np.arctan2(gy[ys, xs], gx[ys, xs])) % 180.0
    return xs.astype(np.float32), ys.astype(np.float32), ang.astype(np.float32)


def family(name: str) -> str:
    """'large_washer_5' -> 'large_washer', 'Bolts_M8_2' -> 'bolts_m8'."""
    return re.sub(r"[\s_\-.]*[\d.]+$", "", name.strip().lower())


# ------------------------------------------------------------ outline matching
def oriented_edge_dts(gray: np.ndarray) -> np.ndarray:
    """Distance to the nearest photo edge, one map per edge-orientation bin
    (each bin also accepts its two neighbours: +-1.5 bins = +-34 deg)."""
    g = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(g, CANNY_LO, CANNY_HI, L2gradient=True) > 0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    bins = ((np.degrees(np.arctan2(gy, gx)) % 180.0) / (180.0 / N_BINS)).astype(np.int32) % N_BINS
    dts = np.empty((N_BINS,) + gray.shape, np.float32)
    for b in range(N_BINS):
        sel = edges & np.isin(bins, [(b - 1) % N_BINS, b, (b + 1) % N_BINS])
        dts[b] = cv2.distanceTransform(np.where(sel, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
    return dts


def _support_for_shifts(dts, X, Y, bins, dxs, dys, tol):
    H, W = dts.shape[1:]
    Xi = np.rint(X).astype(np.int32)[:, None] + dxs[None, :]
    Yi = np.rint(Y).astype(np.int32)[:, None] + dys[None, :]
    ok = (Xi >= 0) & (Xi < W) & (Yi >= 0) & (Yi < H)
    d = dts[np.broadcast_to(bins[:, None], Xi.shape), np.clip(Yi, 0, H - 1), np.clip(Xi, 0, W - 1)]
    return ((d <= tol) & ok).mean(axis=0)


def pose_search(dts, xs, ys, ang, shift, scales, rots, tol, step=None):
    """Best oriented-chamfer support over translation (+-shift), scale and rotation
    about the outline centroid. Returns (support, dx, dy, scale, rot_deg)."""
    cx, cy = xs.mean(), ys.mean()
    step = step or max(2, shift // 8)
    rng = np.arange(-shift, shift + 1, step)
    gdx, gdy = [a.ravel() for a in np.meshgrid(rng, rng)]
    binw = 180.0 / N_BINS
    best = (-1.0, 0, 0, 1.0, 0.0)
    for sc in scales:
        for r in rots:
            t = np.radians(r)
            c, s = np.cos(t), np.sin(t)
            X = cx + sc * (c * (xs - cx) - s * (ys - cy))
            Y = cy + sc * (s * (xs - cx) + c * (ys - cy))
            bins = (((ang + r) % 180.0) / binw).astype(np.int32) % N_BINS
            v = _support_for_shifts(dts, X, Y, bins, gdx, gdy, tol)
            i = int(v.argmax())
            if v[i] > best[0]:
                fr = np.arange(-step + 1, step)  # 1-px refinement around the optimum
                fdx, fdy = [a.ravel() for a in np.meshgrid(gdx[i] + fr, gdy[i] + fr)]
                vf = _support_for_shifts(dts, X, Y, bins, fdx, fdy, tol)
                j = int(vf.argmax())
                best = (float(vf[j]), int(fdx[j]), int(fdy[j]), float(sc), float(r))
    return best


def chance_support(dts, xs, ys, ang, size, shift, scales, rots, tol) -> float:
    """Support the same outline gets at 8 displaced positions around the part: the
    level explained by local clutter alone (robust middle of the 8 values)."""
    off = max(1.5 * size, 4 * SHIFT)
    vals = sorted(
        pose_search(dts, xs + off * np.cos(a), ys + off * np.sin(a), ang, shift, scales, rots,
                    tol, step=max(3, shift // 5))[0]
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False))
    return float(np.mean(vals[3:6]))


def warp_mask(mask, dx, dy, sc, rot, center):
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), -rot, sc)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)


# ------------------------------------------------------------ appearance cues
def contrast_to_surroundings(real_lab, mask, others) -> float:
    """Lab distance between the part region and the surface just outside it."""
    size = int(np.sqrt(mask.sum())) + 1
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    filled = hull_fill(mask)
    ring = (cv2.dilate(filled, np.ones((size // 3 + 3,) * 2, np.uint8)) > 0) & (filled == 0) & others
    if inner.sum() < 10 or ring.sum() < 10:
        return 0.0
    return float(np.linalg.norm(real_lab[inner].mean(0) - real_lab[ring].mean(0)))


def descriptor(real_lab, grad, mask):
    """Rotation-invariant appearance signature: L, a, b and gradient histograms."""
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    if inner.sum() < 10:
        return None
    L, A, B = (real_lab[..., i][inner] for i in range(3))
    G = np.log1p(grad[inner])
    hs = [np.histogram(L, 16, (0, 255))[0], np.histogram(A, 8, (108, 148))[0],
          np.histogram(B, 8, (108, 148))[0], np.histogram(G, 10, (0, 6))[0]]
    return [(h / max(1, h.sum())).astype(np.float32) for h in hs]


def background_shows_through(real_lab, grad, mask, st_w, sid) -> bool:
    """Occlusion test for slivers: a part that is really there hides the background.
    If the sliver's pixels look like the background right next to it, and clearly not
    like the part it is attached to, the background is showing through -> part missing."""
    ring = (cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0) & (mask == 0)
    bg = (ring & (st_w == 0)).astype(np.uint8)
    other = (ring & (st_w != 0) & (st_w != sid)).astype(np.uint8)
    d_part = descriptor(real_lab, grad, mask)
    if d_part is None or bg.sum() < 30 or other.sum() < 30:
        return False
    d_bg = descriptor_dist(d_part, descriptor(real_lab, grad, bg))
    d_other = descriptor_dist(d_part, descriptor(real_lab, grad, other))
    return d_bg <= SEE_THROUGH_DIST and d_other - d_bg >= 0.15


def descriptor_dist(d1, d2) -> float:
    return float(np.mean([cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA) for a, b in zip(d1, d2)]))


# -------------------------------------------------------------------- analyse
def analyse(real_path, cad_path, mask_path, json_path):
    real = load_bgr(real_path)
    cad = load_bgr(cad_path)
    stencil = load_stencil(mask_path)
    parts = load_parts(json_path)
    H0, W0 = stencil.shape[:2]
    if real.shape[:2] != (H0, W0):
        real = cv2.resize(real, (W0, H0), interpolation=cv2.INTER_AREA)
    if cad.shape[:2] != (H0, W0):
        cad = cv2.resize(cad, (W0, H0), interpolation=cv2.INTER_AREA)

    s = WORK_LONG_SIDE / max(H0, W0)
    W, H = int(round(W0 * s)), int(round(H0 * s))
    real_w = cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA)
    st_w = cv2.resize(stencil, (W, H), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(real_w, cv2.COLOR_BGR2GRAY)
    dts = oriented_edge_dts(gray)
    real_lab = cv2.cvtColor(real_w, cv2.COLOR_BGR2LAB).astype(np.float32)
    g32 = gray.astype(np.float32)
    grad = np.hypot(cv2.Sobel(g32, cv2.CV_32F, 1, 0), cv2.Sobel(g32, cv2.CV_32F, 0, 1))

    results: list[PartResult] = []
    for p in parts:
        m_full = clean_part_mask(stencil == p["stencil"])
        mp = cv2.resize(m_full, (W, H), interpolation=cv2.INTER_NEAREST)
        vis = int(mp.sum())
        bbox = (0, 0, 0, 0)
        if m_full.any():
            x, y, w, h = cv2.boundingRect(m_full)
            bbox = (int(x), int(y), int(w), int(h))
        r = PartResult(p["name"], p["stencil"], "not_verifiable", int(m_full.sum()), bbox,
                       _mask_full=m_full)
        results.append(r)

        xs, ys, ang = part_outline(mp) if vis else (np.array([]),) * 3
        thick = cv2.distanceTransform(mp, cv2.DIST_L2, 3).max() * 2 if vis else 0
        if vis < MIN_VISIBLE_PX or len(xs) < MIN_OUTLINE_PX or thick < MIN_THICKNESS:
            r.reason = "hidden in this view" if vis == 0 else "too little of it visible in this view"
            continue

        size = int(max(np.ptp(xs), np.ptp(ys)) + 1)
        small = size < SMALL_PART * max(W, H)
        scales = SMALL_SCALES if small else (0.97, 1.0, 1.03)
        rots = SMALL_ROTS if small else (0.0,)
        shift = int(max(SHIFT, 0.15 * size)) if small else int(max(SHIFT, 0.02 * size))
        tol = TOL + 0.01 * size

        sliver = thick < SLIVER_THICKNESS
        if sliver:
            # A thin sliver (e.g. a bolt head seen edge-on, sticking out of the box side):
            # most of its outline coincides with the edge of the part behind it, which
            # exists whether or not the bolt does. Only its edge against the BACKGROUND is
            # evidence (the "bump" it adds to the silhouette), matched with a search window
            # smaller than the sliver so it cannot slide onto the neighbouring edge.
            bg = cv2.dilate((st_w == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            keep = bg[ys.astype(int), xs.astype(int)]
            if keep.sum() >= MIN_OUTLINE_PX // 2:
                xs, ys, ang = xs[keep], ys[keep], ang[keep]
            shift = max(2, int(thick // 4))
            scales, rots, tol = (1.0,), (0.0,), TOL

        sup, dx, dy, sc, rot = pose_search(dts, xs, ys, ang, shift, scales, rots, tol)
        ch = chance_support(dts, xs, ys, ang, size, shift, scales, rots, tol)
        mw = warp_mask(mp, dx, dy, sc, rot, (xs.mean(), ys.mean()))
        r.outline_support, r.chance_support = round(sup, 3), round(ch, 3)
        r.contrast = round(contrast_to_surroundings(real_lab, mw, st_w != p["stencil"]), 1)
        r.found_offset_px, r.found_scale, r.found_rot_deg = (dx / s, dy / s), sc, rot
        r._mask_found = cv2.resize(mw, (W0, H0), interpolation=cv2.INTER_NEAREST)
        r._desc = descriptor(real_lab, grad, mw)
        r._fit = None if (sliver or not small) else (mp, xs, ys, ang, tol)

        see_through = sliver and background_shows_through(real_lab, grad, mp, st_w, p["stencil"])
        if see_through:
            r.status = "absent"
            r.reason = "the background shows through where the part should stick out"
        elif sup < ABS_THRESH or sup - ch < MARGIN:
            r.status = "absent"
            r.reason = "its outline is not found in the photo"
        elif not small:
            r.status, r.reason = "present", "outline found"
        elif r.contrast >= MIN_CONTRAST:
            r.status, r.reason = "present", "outline found and part stands out from its surroundings"
        else:
            r.status = "_check_siblings"

    # low-contrast small parts: compare with confirmed instances of the same family
    for r in results:
        if r.status != "_check_siblings":
            continue
        sibs = [q for q in results if q is not r and q.status == "present"
                and family(q.name) == family(r.name) and q._desc is not None]
        dists = [descriptor_dist(r._desc, q._desc) for q in sibs] if r._desc else []
        if not dists:
            r.status = "uncertain"
            r.reason = "outline found but low contrast and no confirmed sibling to compare with"
            continue
        r.sibling_dist = round(min(dists), 3)
        if r.sibling_dist <= SIBLING_DIST:
            r.status, r.reason = "present", "outline found; looks like the other instances"
        else:
            r.status, r.reason = "absent", "edges there, but it does not look like the other instances"

    # Drawn position of each present fastener. A bolt head and the washer under it are
    # one rigid stack, so they are fitted together with one pose (both outlines at once):
    # the strong washer circle fixes the position and the hex edges fix the rotation.
    fit = [r for r in results if r.status == "present" and r._fit is not None]
    def centre(r):
        return np.array([r._fit[1].mean(), r._fit[2].mean()])
    def span(r):
        return max(np.ptp(r._fit[1]), np.ptp(r._fit[2]))
    used = set()
    for n in fit:
        if "washer" in n.name.lower() or id(n) in used:
            continue
        group = [n] + [w for w in fit if "washer" in w.name.lower() and id(w) not in used
                       and np.linalg.norm(centre(w) - centre(n)) < 0.5 * max(span(w), span(n))]
        xs = np.concatenate([g._fit[1] for g in group])
        ys = np.concatenate([g._fit[2] for g in group])
        ang = np.concatenate([g._fit[3] for g in group])
        tol = max(g._fit[4] for g in group)
        size = int(max(np.ptp(xs), np.ptp(ys)) + 1)
        shift = int(max(SHIFT, 0.15 * size))
        scales = tuple(np.arange(0.90, 1.51, 0.06))
        near = pose_search(dts, xs, ys, ang, shift, scales, tuple(np.arange(-30.0, 30.1, 7.5)), tol)
        # A lone hex head repeats every 60 deg, so +-30 deg covers it. A bolt + washer stack
        # seen in perspective does not repeat (the washer is an ellipse, the head sits off
        # its centre), so if the whole stack was turned further (or the photo edited) the
        # full circle is searched too, and used only if it fits clearly better.
        sup, dx, dy, sc, rot = near
        turned = False
        if len(group) > 1:
            far = pose_search(dts, xs, ys, ang, shift, scales, tuple(np.arange(-180.0, 180.0, 10.0)), tol)
            if far[0] - near[0] >= 0.015:
                sup, dx, dy, sc, rot = far
                turned = True
        rots = tuple(np.arange(rot - 4, rot + 4.1, 1.0))
        scales = tuple(np.arange(sc - 0.04, sc + 0.041, 0.01))
        sup2, dx2, dy2, sc, rot = pose_search(dts, xs + dx, ys + dy, ang, 4, scales, rots, tol, step=1)
        if max(sup, sup2) < ABS_THRESH:
            continue
        if sup2 >= sup:
            dx, dy = dx + dx2, dy + dy2
        c = (xs.mean(), ys.mean())
        for g in group:
            used.add(id(g))
            mw = warp_mask(g._fit[0], dx, dy, sc, rot, c)
            g.found_offset_px, g.found_scale, g.found_rot_deg = (dx / s, dy / s), round(float(sc), 3), round(float(rot), 1)
            g._mask_found = cv2.resize(mw, (W0, H0), interpolation=cv2.INTER_NEAREST)
            if turned and abs(rot) > 30:
                g.turned_deg = round(float(rot))
        if turned and abs(rot) > 30:   # one tag per stack, under its biggest member
            max(group, key=lambda g: int(g._mask_found.sum()))._tag = True

    cad_w = cv2.resize(cad, (W, H), interpolation=cv2.INTER_AREA)
    extras = find_unexpected_objects(real_w, cad_w, st_w, results, real_lab, grad, s) if FIND_EXTRAS else []
    return results, dict(real=real, cad=cad, extras=extras)


# ------------------------------------------------- unexpected (extra) objects
FIND_EXTRAS = False        # optional: flag objects in the photo that are not in the CAD (--extras)
EXTRA_MIN_EDGES = 100        # edge pixels (work res) a candidate must contain
EXTRA_MAX_ASPECT = 3.0       # long thin candidates are scratches / dents / edges
EXTRA_SIMILAR_DIST = 0.35    # "resembles <part>" only if this close to a confirmed part


def find_unexpected_objects(real_w, cad_w, st_w, results, real_lab, grad, s):
    """Objects in the photo that NO CAD part explains, e.g. a fastener fitted where the
    CAD model has none. Looks only on the large body parts (box / covers), away from
    their borders and from every small CAD part, for photo edges that are not explained
    by an edge of the CAD render or of the stencil. Clusters of such edges that are
    compact and at least half the size of the CAD fasteners in this view are reported.
    Returns a list of dicts with bbox in full-resolution pixels."""
    H, W = st_w.shape
    body = np.zeros((H, W), np.uint8)
    small = np.zeros((H, W), np.uint8)
    sizes = []
    for r in results:
        if r._mask_full is None or not r._mask_full.any():
            continue
        m = cv2.resize(r._mask_full, (W, H), interpolation=cv2.INTER_NEAREST)
        if m.sum() > 0.03 * W * H:
            body |= m
            continue
        ext = int(np.sqrt(m.sum()) * 0.6) + 15  # generous margin: parts may sit off-nominal
        small |= cv2.dilate(m, np.ones((ext, ext), np.uint8))
        if r._mask_found is not None:
            mf = cv2.resize(r._mask_found, (W, H), interpolation=cv2.INTER_NEAREST)
            small |= cv2.dilate(mf, np.ones((ext, ext), np.uint8))
        if r.status != "not_verifiable":
            x, y, w, h = cv2.boundingRect(m)
            sizes.append(max(w, h))
    if not body.any():
        return []
    body = cv2.erode(body, np.ones((25, 25), np.uint8))  # stay off silhouette borders

    real_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(real_w, cv2.COLOR_BGR2GRAY), (5, 5), 1.2),
                           CANNY_LO, CANNY_HI, L2gradient=True) > 0
    cad_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(cad_w, cv2.COLOR_BGR2GRAY), (5, 5), 1.2),
                          10, 30, L2gradient=True) > 0
    label_edges = cv2.morphologyEx(st_w, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    explained = cv2.dilate((cad_edges | label_edges).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    resid = real_edges & (body > 0) & ~explained & (small == 0)

    min_side = max(25, 0.4 * float(np.median(sizes))) if sizes else 25
    blobs = cv2.morphologyEx(resid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blobs, 8)
    confirmed = [r for r in results if r.status == "present" and r._desc is not None
                 and r._mask_full.sum() < 0.03 * r._mask_full.size]
    extras = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        edges = int(resid[lab == i].sum())
        if edges < EXTRA_MIN_EDGES or min(w, h) < min_side or max(w, h) / max(1, min(w, h)) > EXTRA_MAX_ASPECT:
            continue
        region = np.zeros((H, W), np.uint8)
        cv2.rectangle(region, (int(x), int(y)), (int(x + w), int(y + h)), 1, -1)
        region &= cv2.dilate((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8))
        desc = descriptor(real_lab, grad, region)
        best = None
        if desc is not None and confirmed:
            best = min(((descriptor_dist(desc, q._desc), q.name) for q in confirmed))
        extras.append({
            "bbox": [int(x / s), int(y / s), int(w / s), int(h / s)],
            "edge_px": edges,
            "resembles": best[1] if best and best[0] <= EXTRA_SIMILAR_DIST else None,
            "resemblance_dist": round(best[0], 3) if best else None,
        })
    return extras


# ------------------------------------------------------------- visualisation
def _font(size, bold=False):
    from PIL import ImageFont
    for f in (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]):
        for d in ("C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/", ""):
            try:
                return ImageFont.truetype(d + f, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _overlay(img, results, which, use_found_pose, scale, label_absent=False):
    """Tint + outline the selected parts. Large parts get a light tint only."""
    out = img.copy()
    tint = out.copy()
    big_area = 0.05 * img.shape[0] * img.shape[1]
    for r in results:
        if r.status not in which or r._mask_full is None or not r._mask_full.any():
            continue
        m_full = r._mask_found if (use_found_pose and r._mask_found is not None
                                   and r.status == "present") else r._mask_full
        m = cv2.resize(m_full, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        col = STATUS_COLORS[r.status]
        if m.sum() < big_area:
            tint[m > 0] = col
    out = cv2.addWeighted(tint, 0.45, out, 0.55, 0)
    for r in results:
        if r.status not in which or r._mask_full is None or not r._mask_full.any():
            continue
        m_full = r._mask_found if (use_found_pose and r._mask_found is not None
                                   and r.status == "present") else r._mask_full
        m = cv2.resize(m_full, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thick = 2 if m.sum() < big_area else 3
        cv2.drawContours(out, cnts, -1, STATUS_COLORS[r.status], thick, cv2.LINE_AA)
    return out


def _put_labels(pil_img, results, which, scale, numbering):
    from PIL import ImageDraw
    d = ImageDraw.Draw(pil_img)
    f = _font(15, bold=True)
    placed = []
    for r in results:
        if r.status not in which or not r.bbox[2]:
            continue
        x, y, w, h = [v * scale for v in r.bbox]
        if w * h > 0.05 * pil_img.size[0] * pil_img.size[1]:
            continue  # do not number the big body parts on the image itself
        txt = str(numbering[r.stencil])
        col = STATUS_COLORS[r.status][::-1]
        tx, ty = x + w + 3, y - 4
        tb = d.textbbox((tx, ty), txt, font=f)
        while any(not (tb[2] + 3 < q[0] or tb[0] - 3 > q[2] or tb[3] + 2 < q[1] or tb[1] - 2 > q[3])
                  for q in placed):  # avoid overlapping labels: move down
            ty += tb[3] - tb[1] + 6
            tb = d.textbbox((tx, ty), txt, font=f)
        placed.append(tb)
        d.rectangle((tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2), fill=col)
        d.text((tx, ty), txt, fill=(255, 255, 255), font=f)


def _draw_turned(pil_img, results, scale):
    """Tag fastener stacks that sit clearly turned compared with the CAD (one tag per
    stack, below it): 'rotated N deg clockwise' (or anticlockwise)."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(pil_img)
    f = _font(17, bold=True)
    col = (255, 150, 0)
    for r in results:
        if not getattr(r, "_tag", False):
            continue
        ys, xs = np.nonzero(r._mask_found)
        x0, x1, y1 = xs.min() * scale, xs.max() * scale, ys.max() * scale
        way = "clockwise" if r.turned_deg > 0 else "anticlockwise"
        txt = f"rotated {abs(r.turned_deg):.0f}° {way}"
        tb = d.textbbox((0, 0), txt, font=f)
        tx = min(max(2, (x0 + x1) / 2 - (tb[2] - tb[0]) / 2), pil_img.size[0] - (tb[2] - tb[0]) - 6)
        ty = y1 + 6
        d.rectangle((tx - 4, ty - 3, tx + tb[2] - tb[0] + 4, ty + tb[3] - tb[1] + 6), fill=col)
        d.text((tx, ty), txt, fill=(0, 0, 0), font=f)


def _draw_extras(pil_img, extras, scale, text):
    from PIL import ImageDraw
    d = ImageDraw.Draw(pil_img)
    col = STATUS_COLORS["extra"][::-1]
    f = _font(15, bold=True)
    for k, e in enumerate(extras):
        x, y, w, h = [v * scale for v in e["bbox"]]
        pad = 6
        box = (x - pad, y - pad, x + w + pad, y + h + pad)
        # dashed rectangle
        for (a, b) in [((box[0], box[1]), (box[2], box[1])), ((box[2], box[1]), (box[2], box[3])),
                       ((box[2], box[3]), (box[0], box[3])), ((box[0], box[3]), (box[0], box[1]))]:
            L = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
            for t in range(0, int(L), 10):
                t2 = min(L, t + 6)
                d.line((a[0] + (b[0] - a[0]) * t / L, a[1] + (b[1] - a[1]) * t / L,
                        a[0] + (b[0] - a[0]) * t2 / L, a[1] + (b[1] - a[1]) * t2 / L), fill=col, width=3)
        label = f"E{k + 1} {text}"
        tb = d.textbbox((box[0], box[1] - 22), label, font=f)
        d.rectangle((tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2), fill=col)
        d.text((box[0], box[1] - 22), label, fill=(255, 255, 255), font=f)


def render_report(results, ctx, out_dir, name, panel_w=1000):
    from PIL import Image, ImageDraw
    os.makedirs(out_dir, exist_ok=True)
    real, cad = ctx["real"], ctx["cad"]
    sc = panel_w / real.shape[1]
    ph = int(round(real.shape[0] * sc))
    real_s = cv2.resize(real, (panel_w, ph), interpolation=cv2.INTER_AREA)
    cad_s = cv2.resize(cad, (panel_w, ph), interpolation=cv2.INTER_AREA)
    numbering = {r.stencil: i + 1 for i, r in enumerate(results)}

    cad_present = _overlay(cad_s, results, {"present", "absent", "uncertain"}, False, sc)
    real_present = _overlay(real_s, results, {"present"}, True, sc)
    real_absent = _overlay(real_s, results, {"absent", "uncertain"}, False, sc)

    def to_pil(a):
        return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))

    p_cad, p_real, p_abs = to_pil(cad_present), to_pil(real_present), to_pil(real_absent)
    _put_labels(p_cad, results, {"present", "absent", "uncertain"}, sc, numbering)
    _put_labels(p_real, results, {"present"}, sc, numbering)
    _put_labels(p_abs, results, {"absent", "uncertain"}, sc, numbering)
    _draw_turned(p_real, results, sc)
    extras = ctx.get("extras", [])
    _draw_extras(p_cad, extras, sc, "not in CAD")
    _draw_extras(p_abs, extras, sc, "EXTRA - not in CAD")
    p_cad.save(os.path.join(out_dir, f"{name}_cad_present.png"))
    p_real.save(os.path.join(out_dir, f"{name}_real_present.png"))
    p_abs.save(os.path.join(out_dir, f"{name}_real_absent.png"))

    # ---- combined report: 2x2 grid + header
    gap, head, cap = 16, 86, 34
    Wt = 2 * panel_w + 3 * gap
    Ht = head + 2 * (ph + cap) + 3 * gap
    canvas = Image.new("RGB", (Wt, Ht), (247, 247, 245))
    d = ImageDraw.Draw(canvas)
    counts = {k: sum(r.status == k for r in results) for k in STATUS_COLORS}
    d.text((gap, 14), f"CAD vs Real part check  -  {name}", fill=(30, 30, 30), font=_font(30, True))
    summary = (f"{counts['present']} present   {counts['absent']} absent   "
               f"{counts['uncertain']} uncertain   {counts['not_verifiable']} not visible in this view"
               f"   (of {len(results)} parts in the JSON)"
               + (f"   +  {len(extras)} unexpected object(s) not in CAD" if FIND_EXTRAS else ""))
    d.text((gap, 54), summary, fill=(80, 80, 80), font=_font(18))

    def cell(i, j):
        return gap + j * (panel_w + gap), head + gap + i * (ph + cap + gap)

    panels = [(p_cad, "1a  CAD render - present in real (green) / missing in real (red)"),
              (p_real, "1b  Real photo - parts present (green, at the matched position)"),
              (p_abs, "2   Real photo - ABSENT (red) / uncertain (amber)"
                      + (" / EXTRA, not in CAD (purple)" if FIND_EXTRAS else "")),
              (None, "Per-part result")]
    for k, (img, title) in enumerate(panels):
        x, y = cell(k // 2, k % 2)
        d.text((x, y + 4), title, fill=(30, 30, 30), font=_font(19, True))
        if img is not None:
            canvas.paste(img, (x, y + cap))
    # table
    x0, y0 = cell(1, 1)
    y = y0 + cap
    rows = [r for r in results]
    fs = 15 if len(rows) <= 34 else 12
    rh = min(22, max(13, (ph - 40) // max(1, len(rows) + len(extras) + 1)))
    f, fb = _font(fs), _font(fs, True)
    d.text((x0, y), "#", fill=(90, 90, 90), font=fb)
    d.text((x0 + 34, y), "part (JSON name)", fill=(90, 90, 90), font=fb)
    d.text((x0 + 470, y), "status", fill=(90, 90, 90), font=fb)
    d.text((x0 + 610, y), "outline / chance / contrast", fill=(90, 90, 90), font=fb)
    y += rh + 4
    for r in rows:
        col = STATUS_COLORS[r.status][::-1]
        d.rectangle((x0, y + 2, x0 + 22, y + rh - 4), fill=col)
        d.text((x0 + 3, y + 1), f"{numbering[r.stencil]:>2}", fill=(255, 255, 255), font=_font(fs - 2, True))
        d.text((x0 + 34, y), r.name[:44], fill=(30, 30, 30), font=f)
        label = {"not_verifiable": "not visible"}.get(r.status, r.status)
        d.text((x0 + 470, y), label, fill=col, font=fb)
        if r.status != "not_verifiable":
            d.text((x0 + 610, y), f"{r.outline_support:.2f} / {r.chance_support:.2f} / {r.contrast:4.1f}",
                   fill=(60, 60, 60), font=f)
        y += rh
    xcol = STATUS_COLORS["extra"][::-1]
    for k, e in enumerate(extras):
        d.rectangle((x0, y + 2, x0 + 22, y + rh - 4), fill=xcol)
        d.text((x0 + 4, y + 1), f"E{k + 1}", fill=(255, 255, 255), font=_font(fs - 4, True))
        what = f"unexpected object at x={e['bbox'][0]}, y={e['bbox'][1]}"
        if e["resembles"]:
            kind = " ".join(e["resembles"].split()[:2]) if " " in e["resembles"] else family(e["resembles"])
            what += f" - looks like a {kind}"
        d.text((x0 + 34, y), what, fill=(30, 30, 30), font=f)
        d.text((x0 + 470, y), "extra", fill=xcol, font=fb)
        d.text((x0 + 610, y), "not in CAD at this position", fill=(60, 60, 60), font=f)
        y += rh
    path = os.path.join(out_dir, f"{name}_report.png")
    canvas.save(path)
    with open(os.path.join(out_dir, f"{name}_result.json"), "w", encoding="utf-8") as fh:
        json.dump({"case": name, "counts": counts, "parts": [r.to_json() for r in results],
                   "unexpected_objects": extras}, fh, indent=2)
    return path


def print_table(results):
    for r in results:
        extra = "" if r.status == "not_verifiable" else (
            f"outline={r.outline_support:.2f} chance={r.chance_support:.2f} contrast={r.contrast:5.1f}"
            + (f" sibling={r.sibling_dist:.2f}" if r.sibling_dist is not None else ""))
        print(f"{r.stencil:3d}  {r.name[:40]:40s} {r.status:15s} {extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check which CAD parts are present in a real photo.")
    ap.add_argument("--real", required=True, help="photo of the physical part")
    ap.add_argument("--cad", required=True, help="CAD render from the same viewpoint")
    ap.add_argument("--mask", required=True, help="stencil mask rendered from the CAD model")
    ap.add_argument("--json", required=True, help="part name -> stencil value map")
    ap.add_argument("--out", default="outputs", help="output folder")
    ap.add_argument("--name", default=None, help="case name used in output file names")
    ap.add_argument("--extras", action="store_true", help="also flag objects in the photo that are not in the CAD")
    a = ap.parse_args()
    FIND_EXTRAS = a.extras
    name = a.name or os.path.splitext(os.path.basename(a.real))[0]
    res, ctx = analyse(a.real, a.cad, a.mask, a.json)
    print_table(res)
    for e in ctx["extras"]:
        print("unexpected object (not in CAD):", e)
    print("report:", render_report(res, ctx, a.out, name))
