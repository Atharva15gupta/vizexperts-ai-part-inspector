"""Run the part checker on every test image shipped with the assignment data.

    python run_all.py            # writes outputs/<case>_*.png|json and outputs/summary.md
"""
import os
import time

import part_check as pc

D = os.path.join("data", "AI_sample_CAD")
T2 = os.path.join(D, "TestCase2")
CASES = [
    # name,                        real photo,                                 CAD,       mask,                 json
    ("case1_BG_00",       os.path.join(D, "BG_00.png"),            D, "FG_00.png", "Mask_00_00.bmp", "0000.json"),
    ("case1_TestImage",   os.path.join(D, "BG_00_TestImage.png"),  D, "FG_00.png", "Mask_00_00.bmp", "0000.json"),
    ("case1_TestImage2",  os.path.join(D, "BG_00_TestImage2.png"), D, "FG_00.png", "Mask_00_00.bmp", "0000.json"),
    ("case1_TestImage3",  os.path.join(D, "BG_00_TestImage3.png"), D, "FG_00.png", "Mask_00_00.bmp", "0000.json"),
    ("case2_BG_00",       os.path.join(T2, "BG_00.png"),           T2, "FG_00.png", "Mask_00_00.bmp", "0000.json"),
]

if __name__ == "__main__":
    lines = ["| case | present | absent | uncertain | not visible | extra (not in CAD) | absent parts |",
             "|---|---|---|---|---|---|---|"]
    for name, real, d, cad, mask, js in CASES:
        t = time.time()
        res, ctx = pc.analyse(real, os.path.join(d, cad), os.path.join(d, mask), os.path.join(d, js))
        path = pc.render_report(res, ctx, "outputs", name)
        c = {k: sum(r.status == k for r in res) for k in pc.STATUS_COLORS}
        absent = ", ".join(r.name for r in res if r.status == "absent") or "-"
        print(f"\n=== {name}  ({time.time() - t:.0f}s) -> {path}")
        pc.print_table(res)
        for e in ctx["extras"]:
            print("  unexpected object (not in CAD):", e)
        lines.append(f"| {name} | {c['present']} | {c['absent']} | {c['uncertain']} | {c['not_verifiable']} "
                     f"| {len(ctx['extras'])} | {absent} |")
    with open(os.path.join("outputs", "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
