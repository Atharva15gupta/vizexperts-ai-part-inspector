"""Combine the outputs into ONE PDF (< 1 MB) for the submission form:
summary page, the 5 result reports (Problem 1) and an architecture page (Problem 2).

    python make_submission.py   ->  submission/VizExperts_Assignment.pdf
"""
import json
import os
import re

from PIL import Image, ImageDraw

from part_check import _font

OUT = os.path.join("submission", "VizExperts_Assignment.pdf")
PAGE_W, PAGE_H = 1600, 1250        # landscape pages
BG, INK, MUTED = (255, 255, 255), (25, 25, 25), (95, 95, 95)
GREEN, RED, BLUE = (46, 160, 67), (215, 58, 50), (60, 90, 200)

CASES = [
    ("case1_BG_00", "Case 1 - original photo: left-side bolt (#27) missing + 1 extra nut not in CAD"),
    ("case1_TestImage", "Case 1 - TestImage: top-right bolt + washer removed -> detected ABSENT"),
    ("case1_TestImage2", "Case 1 - TestImage2: top-right bolt moved/enlarged -> still PRESENT"),
    ("case1_TestImage3", "Case 1 - TestImage3: top-left bolt head replaced by texture -> ABSENT"),
    ("case2_BG_00", "Case 2 - real photo missing the two top M8 bolts -> detected ABSENT"),
]


def page():
    im = Image.new("RGB", (PAGE_W, PAGE_H), BG)
    return im, ImageDraw.Draw(im)


def wrap(d, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def text_block(d, x, y, text, size=24, color=INK, bold=False, width=1450, gap=8):
    f = _font(size, bold)
    for para in text.split("\n"):
        for line in wrap(d, para, f, width) if para else [""]:
            d.text((x, y), line, fill=color, font=f)
            y += size + gap
    return y


LABELS = {"case1_BG_00": "Case 1 original", "case1_TestImage": "Case 1 TestImage",
          "case1_TestImage2": "Case 1 TestImage2", "case1_TestImage3": "Case 1 TestImage3",
          "case2_BG_00": "Case 2"}


def short(name):
    m = re.search(r"BRep_1\.(\d+)$", name)
    return f"hex nut ..{m.group(1)}" if m else name


def result_rows():
    """Summary table rows straight from outputs/<case>_result.json (never typed by hand)."""
    rows = []
    for case, _ in CASES:
        with open(os.path.join("outputs", f"{case}_result.json"), encoding="utf-8") as f:
            res = json.load(f)
        parts = res["parts"]
        absent = [short(p["name"]) for p in parts if p["status"] == "absent"]
        rows.append((LABELS[case], str(sum(p["status"] == "present" for p in parts)), str(len(absent)),
                     str(len(res.get("unexpected_objects", []))), ", ".join(absent) or "-"))
    return rows


def summary_page():
    im, d = page()
    y = 60
    d.text((70, y), "VizExperts - AI Developer Intern Assignment", fill=INK, font=_font(44, True))
    y += 66
    # author line is read from a local, git-ignored file so contact details stay out of the repo
    author = "Atharva Gupta   |   Reg. No. 23BAI11076"
    if os.path.exists("author.txt"):
        author = open("author.txt", encoding="utf-8").read().strip()
    d.text((70, y), author, fill=INK, font=_font(25, True))
    y += 40
    d.text((70, y), "Code: github.com/Atharva15gupta/vizexperts-ai-part-inspector", fill=BLUE, font=_font(25, True))
    y += 46
    d.text((70, y), "CAD vs Real image: part presence check (Problem 1) + position/dimension architecture (Problem 2)",
           fill=MUTED, font=_font(24))
    y += 60
    y = text_block(d, 70, y, "Problem 1 - method (working Python code, OpenCV)", 30, bold=True)
    y = text_block(d, 70, y + 6, (
        "For every part in the JSON the stencil mask says where it must appear and what its outline looks like. "
        "Each part is classified PRESENT / ABSENT / UNCERTAIN / NOT VISIBLE using:\n"
        "1. Visibility - mask cleaned of anti-aliasing residue; parts hidden in this camera view are reported, not guessed.\n"
        "2. Outline evidence - oriented chamfer matching of the part's silhouette against photo edges, searched over a "
        "small shift / scale / rotation window (real parts differ slightly from CAD), compared with the score the same "
        "outline gets from background clutter nearby.\n"
        "3. Appearance evidence - a fastener must stand out from the surface it sits on (a missing bolt leaves paint, "
        "an empty hole or other texture).\n"
        "4. Sibling consistency - low-contrast parts are compared with confirmed instances of the same part family "
        "(e.g. the other washers).\n"
        "5. Unexpected objects - photo edges on the box that no CAD part explains are clustered; compact, "
        "fastener-sized clusters are reported as EXTRA (not in CAD). In case 1 this finds the nut-and-bolt on the "
        "inner left wall that the CAD model does not have.\n"
        "6. Thin slivers (a bolt head seen edge-on at the box side) - judged by occlusion: if the background shows "
        "through where the part should stick out, it is absent. Finds the missing left-side bolt (#27) in case 1."), 23)
    y += 30
    y = text_block(d, 70, y, "Results on the provided data", 30, bold=True)
    rows = [("Image", "Present", "Absent", "Extra", "Absent parts found")] + result_rows()
    xs = [70, 360, 480, 600, 700]
    y += 10
    for i, r in enumerate(rows):
        f = _font(23, i == 0)
        for j, c in enumerate(r):
            col = RED if (j == 2 and c not in ("0", "Absent")) else (
                (170, 40, 160) if (j == 3 and c not in ("0", "Extra")) else INK)
            d.text((xs[j], y), c, fill=col, font=f)
        y += 38
        if i == 0:
            d.line((70, y - 4, 1530, y - 4), fill=(200, 200, 200), width=2)
    y += 30
    y = text_block(d, 70, y, "Legend on the following pages: green = present, red = absent, amber = uncertain, "
                   "grey = not visible in this view, purple dashed box = extra object not in CAD. Pages 2-6: Problem 1 outputs. Page 7: Problem 2 architecture.",
                   22, MUTED)
    return im


def report_page(name, caption):
    im, d = page()
    d.text((50, 30), caption, fill=INK, font=_font(30, True))
    rep = Image.open(os.path.join("outputs", f"{name}_report.png")).convert("RGB")
    s = min((PAGE_W - 60) / rep.width, (PAGE_H - 100) / rep.height)
    rep = rep.resize((int(rep.width * s), int(rep.height * s)), Image.LANCZOS)
    im.paste(rep, ((PAGE_W - rep.width) // 2, 85))
    return im


def box(d, x, y, w, h, title, body, color):
    d.rounded_rectangle((x, y, x + w, y + h), 14, fill=(248, 249, 252), outline=color, width=3)
    d.text((x + 16, y + 12), title, fill=color, font=_font(22, True))
    text_block(d, x + 16, y + 46, body, 17, INK, width=w - 32, gap=5)


def arrow(d, x1, y1, x2, y2, color=MUTED):
    d.line((x1, y1, x2, y2), fill=color, width=4)
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    p = [(x2, y2), (x2 - 18 * math.cos(a - 0.4), y2 - 18 * math.sin(a - 0.4)),
         (x2 - 18 * math.cos(a + 0.4), y2 - 18 * math.sin(a + 0.4))]
    d.polygon(p, fill=color)


def architecture_page():
    im, d = page()
    d.text((50, 30), "Problem 2 - Architecture: is each present part at the correct position and of correct dimensions?",
           fill=INK, font=_font(30, True))
    W, H = 330, 215
    X = [50, 430, 810, 1190]
    Y1, Y2 = 110, 420
    box(d, X[0], Y1, W, H, "Inputs", "CAD assembly (STEP/mesh, part tree, nominal poses, dimensions, tolerances / PMI). "
        "Real image(s) from a calibrated camera; optional depth or 2nd view. Fixture fiducials (ArUco) give metric scale.", BLUE)
    box(d, X[1], Y1, W, H, "S1 Render engine", "Render CAD from any camera pose: RGB, part-ID stencil, depth, edges; "
        "per-part 3D features (hole axes, hex across-flats, washer OD/ID).", BLUE)
    box(d, X[2], Y1, W, H, "S2 Assembly pose", "Coarse: 2D-3D keypoint matches (SuperPoint+LightGlue / DINOv2) + PnP-RANSAC "
        "or fiducials. Fine: render-and-compare edge alignment, anchored on large rigid parts.", BLUE)
    box(d, X[3], Y1, W, H, "S3 Presence check", "Re-render the expected masks at the refined pose and run the "
        "Problem 1 module. Only present parts go on to measurement.", GREEN)
    box(d, X[3], Y2, W, H, "S4 Per-part localisation", "Per-part 2D/6D pose refinement (render-and-compare); "
        "instance segmentation (YOLOv8-seg / SAM) trained on CAD-synthetic images; ICP if depth is available.", BLUE)
    box(d, X[2], Y2, W, H, "S5 Metrology (mm)", "Rectify the part's plane to metric. Sub-pixel edges + RANSAC fits: "
        "circle (washer, hole), hexagon (nut), lines (plate). Position, orientation, size.", BLUE)
    box(d, X[1], Y2, W, H, "S6 Tolerance check", "Deviation = measured - nominal (dx, dy, dtheta, dsize) with propagated "
        "uncertainty. Pass / Fail / Review against tolerances from CAD PMI or a part-class table.", RED)
    box(d, X[0], Y2, W, H, "S7 Report & feedback", "Overlay of nominal vs measured outline + displacement arrows, "
        "deviation table, JSON to QA/MES database; operator review used for retraining.", BLUE)
    for i in range(3):
        arrow(d, X[i] + W, Y1 + H // 2, X[i + 1] - 6, Y1 + H // 2)
    arrow(d, X[3] + W // 2, Y1 + H, X[3] + W // 2, Y2 - 6)
    for i in (3, 2, 1):
        arrow(d, X[i], Y2 + H // 2, X[i - 1] + W + 6, Y2 + H // 2)
    y = Y2 + H + 50
    d.text((50, y), "Key design decisions", fill=INK, font=_font(26, True))
    y += 45
    y = text_block(d, 50, y, (
        "- CAD-driven, not golden-photo-driven: expectations are rendered for whatever camera pose is observed, so new "
        "products / viewpoints need no reference photos.\n"
        "- Coarse-to-fine: assembly pose from parts that cannot be wrong, then each small part relative to it, so one "
        "misplaced bolt shows up as a local deviation instead of skewing everything.\n"
        "- Learning finds and segments parts under real lighting; the reported number comes from explicit geometric "
        "fitting with a known uncertainty.\n"
        "- Accuracy budget: in this data about 0.1 mm/px, so roughly +-0.2-0.3 mm from one view; tighter tolerances need "
        "a closer camera or telecentric lens. Multiple views cover parts hidden from a single camera "
        "(19 of 32 parts are hidden in case 1)."), 20, INK, width=1500)
    return im


if __name__ == "__main__":
    os.makedirs("submission", exist_ok=True)
    pages = [summary_page()] + [report_page(n, c) for n, c in CASES] + [architecture_page()]
    full = pages
    for q, sc in ((75, 1.0), (70, 0.85), (65, 0.75), (60, 0.7), (55, 0.62)):
        pages = [p.resize((int(PAGE_W * sc), int(PAGE_H * sc)), Image.LANCZOS) for p in full]
        # recompress every page as JPEG so the whole PDF stays under 1 MB
        pages[0].save(OUT, "PDF", save_all=True, append_images=pages[1:], resolution=150, quality=q)
        size = os.path.getsize(OUT)
        print(f"quality {q}, scale {sc}: {size / 1024:.0f} KB")
        if size < 980 * 1024:
            break
    # single image version (the form takes ONE file <= 1 MB)
    tiles = full[1:]                      # 5 case reports + architecture
    tw = 1150
    th = int(PAGE_H * tw / PAGE_W)
    head = full[0].crop((0, 0, PAGE_W, 265)).resize((2 * tw, int(265 * 2 * tw / PAGE_W)), Image.LANCZOS)
    combo = Image.new("RGB", (2 * tw, head.height + 3 * th), BG)
    combo.paste(head, (0, 0))
    for k, t in enumerate(tiles):
        combo.paste(t.resize((tw, th), Image.LANCZOS), ((k % 2) * tw, head.height + (k // 2) * th))
    img_out = os.path.join("submission", "VizExperts_Outputs.jpg")
    for q in (85, 80, 75, 70, 65, 60, 55, 50):
        combo.save(img_out, "JPEG", quality=q, optimize=True, subsampling=0 if q >= 80 else 2)
        if os.path.getsize(img_out) < 990 * 1024:
            break
    print(f"written {img_out}: {combo.size[0]}x{combo.size[1]}, quality {q}, "
          f"{os.path.getsize(img_out) / 1024:.0f} KB")
    for i, p in enumerate(full):
        p.save(os.path.join("submission", f"page{i + 1}.jpg"), quality=60)
    print("written", OUT)
