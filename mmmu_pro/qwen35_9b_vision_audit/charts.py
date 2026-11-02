#!/usr/bin/env python
"""Charts for RESULT.md (Qwen3.5-9B, MMMU-Pro vision vs standard), in the style of ../qwen25vl_7b_audit/charts.py.
  python charts.py   (after report.py)  -> charts/*.png and charts/values.csv (every plotted number)
1: how often the correct answer appears in the vision vote losses (primary vote: maj@16 once 16 samples exist), pass@1
   and pass@k, by audited root cause, with the standard setting's perception losses (8 samples) as a reference row;
2: how concentrated their wrong answers are (votes of the leading wrong answer, as a share of the samples);
3: pass@1 -> majority vote -> pass@k for both settings at 8 samples, and for vision at 16."""
import collections, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report import final_labels, primary

# reference palette (dataviz skill, light mode); validated with validate_palette.js
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#104281", "#2a78d6", "#86b6ef"]                  # ordinal: >=5/8 (darkest), 3-4/8, <=2/8
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
DPI = 100                                                 # 1 px = 1 figure pixel at this dpi; saved at 2x

def frame(ax, xmax=1.0):
    ax.set_xlim(0, xmax); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=0)

def px(ax):
    """data units per pixel, (x, y)"""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); bb = ax.get_window_extent()
    return (x1 - x0) / bb.width, abs(y1 - y0) / bb.height

def bar(ax, y, w, h_px, color, x0=0.0, round_start=False, r_px=4):
    """horizontal bar of h_px pixels: 4px rounded data-end, square at the baseline (or rounded both ends for a block)"""
    ux, uy = px(ax); h = h_px * uy; r = r_px * ux
    if w <= 0: return
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={min(r, w / 2)}",
                                mutation_aspect=uy / ux, facecolor=color, edgecolor="none", zorder=3))
    if not round_start: ax.add_patch(Rectangle((x0, y - h / 2), min(w, 2 * r), h, facecolor=color, edgecolor="none", zorder=3))

def title(fig, t, sub):
    h = fig.get_figheight()                           # fixed offsets in inches, whatever the figure height
    fig.text(0.02, 1 - 0.18 / h, t, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.49 / h, sub, fontsize=10, color=INK2, va="top")

def legend(fig, items, y=0.83):
    x = 0.02; r = fig.canvas.get_renderer()
    for color, label in items:
        fig.patches.append(FancyBboxPatch((x, y - 0.012), 0.012, 0.024, boxstyle="round,pad=0,rounding_size=0.003",
                                          transform=fig.transFigure, facecolor=color, edgecolor="none"))
        t = fig.text(x + 0.018, y, label, fontsize=10, color=INK2, va="center")
        x += 0.018 + t.get_window_extent(r).width / fig.bbox.width + 0.03

def main():
    P = json.load(open(HERE / "outputs" / "questions.json")); F, _ = final_labels(); key, K = primary(P)
    out = HERE / "charts"; out.mkdir(exist_ok=True); rows_csv = []
    loss = [q for q in P if P[q][key]["cat"] in "CDE"]
    causes = [("perception", "Perception"), ("reasoning", "Reasoning"), ("knowledge", "Knowledge"), ("ambiguous", "Ambiguous label")]
    R = []                                           # (label, correct samples, leading wrong answer's votes, samples per question)
    for c, name in causes:
        sub = [q for q in loss if F.get(q, {}).get("final") == c]
        if sub: R.append((f"{name}  (n={len(sub)})", np.array([P[q][key]["k_correct"] for q in sub]), np.array([P[q][key]["top_wrong_n"] for q in sub]), K))
    s9 = [q for q in P if "standard8" in P[q] and P[q]["standard8"]["cat"] in "CDE" and P[q].get("standard_root_cause") == "perception"]
    ref = bool(s9)                                   # the standard setting's perception losses, as a reference row
    if ref: R.append((f"Standard: perception  (n={len(s9)})", np.array([P[q]["standard8"]["k_correct"] for q in s9]),
                      np.array([P[q]["standard8"]["top_wrong_n"] for q in s9]), 8))
    ys = [1.0 * (len(R) - 1 - i) + (0.4 if ref and i < len(R) - 1 else 0) for i in range(len(R))]
    def rows_axis(ax):
        ax.set_ylim(-0.6, max(ys) + 0.6); frame(ax); ax.set_yticks(ys, [r[0] for r in R])
        if ref: ax.get_yticklabels()[-1].set_color(MUTED); ax.axhline(0.7, color=GRID, linewidth=1, zorder=1)

    fig = plt.figure(figsize=(8.4, 5.2), dpi=DPI); ax = fig.add_axes([0.27, 0.1, 0.66, 0.64]); rows_axis(ax)
    for y, (name, kc, top, k) in zip(ys, R):
        p1, pk = kc.mean() / k, (kc > 0).mean()
        for dy, v, col in ((0.16, p1, BLUE), (-0.16, pk, ORANGE)):
            bar(ax, y + dy, v, 16, col); ax.text(v + 0.012, y + dy, f"{100 * v:.0f}%", va="center", fontsize=10, color=INK2)
        rows_csv += [("1 correct answer, vote losses", name, "pass@1", round(p1, 4)), ("1 correct answer, vote losses", name, f"pass@{k}", round(pk, 4))]
    ax.set_xlabel("share of questions", color=MUTED, fontsize=10)
    title(fig, f"Vision losses at maj@{K}: how often the right answer is in the samples",
          f"Qwen3.5-9B, MMMU-Pro vision, {K} samples at the model-card defaults, by audited root cause")
    legend(fig, [(BLUE, "pass@1 (a single sample is right)"), (ORANGE, f"pass@{K} (any sample right; reference row: pass@8)" if ref and K != 8 else f"pass@{K} (any sample right)")])
    fig.savefig(out / "1_correct_answer_vote_losses.png", dpi=2 * DPI); plt.close(fig)

    fig = plt.figure(figsize=(8.4, 5.2), dpi=DPI); ax = fig.add_axes([0.27, 0.1, 0.66, 0.64]); rows_axis(ax); ux, _ = px(ax)
    for y, (name, kc, top, k) in zip(ys, R):
        t = top / k; parts = [(t >= 5 / 8).mean(), ((t >= 3 / 8) & (t < 5 / 8)).mean(), (t < 3 / 8).mean()]; x = 0.0
        for share, col, lab in zip(parts, RAMP, (">=5/8", "3/8-<5/8", "<3/8")):
            if share > 0:
                g = 1 * ux; bar(ax, y, share - 2 * g, 28, col, x0=x + g, round_start=True)
                if share >= 0.09:
                    ax.text(x + g + 6 * ux, y, f"{100 * share:.0f}%", va="center", fontsize=10, color="#0b0b0b" if col == RAMP[2] else "#ffffff", zorder=4)
            x += share; rows_csv.append(("2 leading wrong answer's share of the samples, vote losses", name, lab, round(share, 4)))
    ax.set_xlabel("share of the vote losses", color=MUTED, fontsize=10)
    title(fig, f"Vision losses at maj@{K}: how concentrated the wrong answers are",
          "Votes for the most common wrong answer, as a share of the samples, on the questions the vote gets wrong")
    legend(fig, [(RAMP[0], "5/8 or more (concentrated)"), (RAMP[1], "3/8 to under 5/8"), (RAMP[2], "under 3/8 (scattered)")])
    fig.savefig(out / "2_error_concentration_vote_losses.png", dpi=2 * DPI); plt.close(fig)

    both = [q for q in P if "standard8" in P[q]]
    rows = [("Vision, 8 samples", "vision8", 8), ("Standard, 8 samples", "standard8", 8)]
    if all("vision16" in P[q] for q in both): rows.insert(0, ("Vision, 16 samples", "vision16", 16))
    ys3 = [float(len(rows) - 1 - i) for i in range(len(rows))]
    H = 2.1 + 0.75 * len(rows)                       # inches: 1.35 for title + legend, 0.75 for the axis, 0.75 per row
    fig = plt.figure(figsize=(8.4, H), dpi=DPI); ax = fig.add_axes([0.34, 0.75 / H, 0.6, (H - 2.1) / H])
    ax.set_ylim(-0.75, len(rows) - 0.25); frame(ax); ax.set_yticks(ys3, [f"{r[0]}  (n={len(both)})" for r in rows])
    for y, (name, k_, k) in zip(ys3, rows):
        p1 = np.mean([P[q][k_]["pass1"] for q in both]); mk = np.mean([P[q][k_]["vote"] for q in both]); pk = np.mean([P[q][k_]["pass_k"] for q in both])
        lo = min(p1, mk); ax.plot([lo, pk], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=2)
        for v, col in ((p1, BLUE), (mk, ORANGE), (pk, AQUA)):
            ax.scatter([v], [y], s=90, color=col, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.text(p1, y - 0.3, f"{100 * p1:.0f}%", ha="center", va="top", fontsize=9, color=MUTED)
        ax.text(pk + 0.012, y, f"{100 * pk:.0f}%", ha="left", va="center", fontsize=10, color=INK2)
        ax.text(mk, y + 0.3, f"{100 * mk:.0f}%", ha="center", va="bottom", fontsize=9, color=MUTED)
        rows_csv += [("3 accuracy ladder", name, s_, round(v, 4)) for s_, v in (("pass@1", p1), (f"maj@{k}", mk), (f"pass@{k}", pk))]
    ax.set_xlabel("accuracy (pass@1 labelled below, majority vote above, pass@k right)", color=MUTED, fontsize=10)
    title(fig, "Same model, same questions: the screenshot setting vs typed text", "Qwen3.5-9B, MMMU-Pro, model-card sampling")
    legend(fig, [(BLUE, "pass@1"), (ORANGE, "majority vote (maj@k)"), (AQUA, "pass@k (any sample right)")], y=1 - 0.95 / H)
    fig.savefig(out / "3_pass1_majk_passk_vision_vs_standard.png", dpi=2 * DPI); plt.close(fig)

    with open(out / "values.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["chart", "row", "series", "value"]); w.writerows(rows_csv)
    print("wrote", ", ".join(sorted(p.name for p in out.iterdir())))

if __name__ == "__main__":
    main()
