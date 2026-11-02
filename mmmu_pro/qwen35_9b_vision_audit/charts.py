#!/usr/bin/env python
"""Charts for RESULT.md (Qwen3.5-9B, MMMU-Pro vision vs standard), in the style of ../qwen25vl_7b_audit/charts.py.
  python charts.py   (after report.py)  -> charts/*.png and charts/values.csv (every plotted number)
1: how often the correct answer appears in the vision vote losses (pass@1, pass@8), by audited root cause, with the
   standard setting's perception losses as a reference row; 2: how concentrated their wrong answers are;
3: pass@1 -> maj@8 -> pass@8 for both settings on all questions."""
import collections, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report import final_labels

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
    fig.text(0.02, 0.965, t, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, sub, fontsize=10, color=INK2, va="top")

def legend(fig, items, y=0.83):
    x = 0.02; r = fig.canvas.get_renderer()
    for color, label in items:
        fig.patches.append(FancyBboxPatch((x, y - 0.012), 0.012, 0.024, boxstyle="round,pad=0,rounding_size=0.003",
                                          transform=fig.transFigure, facecolor=color, edgecolor="none"))
        t = fig.text(x + 0.018, y, label, fontsize=10, color=INK2, va="center")
        x += 0.018 + t.get_window_extent(r).width / fig.bbox.width + 0.03

def main():
    P = json.load(open(HERE / "outputs" / "questions.json")); F, _ = final_labels()
    out = HERE / "charts"; out.mkdir(exist_ok=True); rows_csv = []
    loss = [q for q in P if P[q]["vision"]["cat"] in "CDE"]
    causes = [("perception", "Perception"), ("reasoning", "Reasoning"), ("knowledge", "Knowledge"), ("ambiguous", "Ambiguous label")]
    R = []
    for c, name in causes:
        sub = [q for q in loss if F.get(q, {}).get("final") == c]
        if sub: R.append((f"{name}  (n={len(sub)})", np.array([P[q]["vision"]["k_correct"] for q in sub]), np.array([P[q]["vision"]["top_wrong_n"] for q in sub])))
    s9 = [q for q in P if "standard" in P[q] and P[q]["standard"]["cat"] in "CDE" and P[q].get("standard_root_cause") == "perception"]
    ref = bool(s9)                                   # the standard setting's perception losses, as a reference row
    if ref: R.append((f"Standard: perception  (n={len(s9)})", np.array([P[q]["standard"]["k_correct"] for q in s9]),
                      np.array([P[q]["standard"]["top_wrong_n"] for q in s9])))
    ys = [1.0 * (len(R) - 1 - i) + (0.4 if ref and i < len(R) - 1 else 0) for i in range(len(R))]
    def rows_axis(ax):
        ax.set_ylim(-0.6, max(ys) + 0.6); frame(ax); ax.set_yticks(ys, [r[0] for r in R])
        if ref: ax.get_yticklabels()[-1].set_color(MUTED); ax.axhline(0.7, color=GRID, linewidth=1, zorder=1)

    fig = plt.figure(figsize=(8.4, 5.2), dpi=DPI); ax = fig.add_axes([0.27, 0.1, 0.66, 0.64])
    rows_axis(ax)
    for y, (name, kc, top) in zip(ys, R):
        p1, p8 = kc.mean() / 8, (kc > 0).mean()
        for dy, v, col in ((0.16, p1, BLUE), (-0.16, p8, ORANGE)):
            bar(ax, y + dy, v, 16, col); ax.text(v + 0.012, y + dy, f"{100 * v:.0f}%", va="center", fontsize=10, color=INK2)
        rows_csv += [("1 correct answer, vote losses", name, "pass@1", round(p1, 4)), ("1 correct answer, vote losses", name, "pass@8", round(p8, 4))]
    ax.set_xlabel("share of questions", color=MUTED, fontsize=10)
    title(fig, "Vision vote losses: how often the right answer is in the 8 samples",
          "Qwen3.5-9B, MMMU-Pro vision, 8 samples at the model-card defaults, by audited root cause")
    legend(fig, [(BLUE, "pass@1 (a single sample is right)"), (ORANGE, "pass@8 (at least one of 8 is right)")])
    fig.savefig(out / "1_correct_answer_vote_losses.png", dpi=2 * DPI); plt.close(fig)

    fig = plt.figure(figsize=(8.4, 5.2), dpi=DPI); ax = fig.add_axes([0.27, 0.1, 0.66, 0.64])
    rows_axis(ax); ux, _ = px(ax)
    for y, (name, kc, top) in zip(ys, R):
        parts = [(top >= 5).mean(), ((top >= 3) & (top <= 4)).mean(), (top <= 2).mean()]; x = 0.0
        for share, col, lab in zip(parts, RAMP, (">=5/8", "3-4/8", "<=2/8")):
            if share > 0:
                g = 1 * ux; bar(ax, y, share - 2 * g, 28, col, x0=x + g, round_start=True)
                if share >= 0.09:
                    ax.text(x + g + 6 * ux, y, f"{100 * share:.0f}%", va="center", fontsize=10, color="#0b0b0b" if col == RAMP[2] else "#ffffff", zorder=4)
            x += share; rows_csv.append(("2 leading wrong answer's votes, vote losses", name, lab, round(share, 4)))
    ax.set_xlabel("share of the vote losses", color=MUTED, fontsize=10)
    title(fig, "Vision vote losses: how concentrated the wrong answers are",
          "Votes for the most common wrong answer among the 8 samples, on the questions the vote gets wrong")
    legend(fig, [(RAMP[0], "5 or more of 8 (concentrated)"), (RAMP[1], "3-4 of 8"), (RAMP[2], "2 or fewer (scattered)")])
    fig.savefig(out / "2_error_concentration_vote_losses.png", dpi=2 * DPI); plt.close(fig)

    both = [q for q in P if "standard" in P[q]]
    rows = [(f"Vision  (n={len(both)})", "vision"), (f"Standard  (n={len(both)})", "standard")]
    fig = plt.figure(figsize=(8.4, 3.4), dpi=DPI); ax = fig.add_axes([0.24, 0.17, 0.7, 0.42])
    ys3 = [1.0, 0.0]; ax.set_ylim(-0.75, 1.75); frame(ax); ax.set_yticks(ys3, [r[0] for r in rows])
    for y, (name, key) in zip(ys3, rows):
        p1 = np.mean([P[q][key]["pass1"] for q in both]); m8 = np.mean([P[q][key]["vote"] for q in both]); p8 = np.mean([P[q][key]["pass_k"] for q in both])
        lo = min(p1, m8); ax.plot([lo, p8], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=2)
        for v, col in ((p1, BLUE), (m8, ORANGE), (p8, AQUA)):
            ax.scatter([v], [y], s=90, color=col, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.text(p1, y - 0.3, f"{100 * p1:.0f}%", ha="center", va="top", fontsize=9, color=MUTED)
        ax.text(p8 + 0.012, y, f"{100 * p8:.0f}%", ha="left", va="center", fontsize=10, color=INK2)
        ax.text(m8, y + 0.3, f"{100 * m8:.0f}%", ha="center", va="bottom", fontsize=9, color=MUTED)
        rows_csv += [("3 accuracy ladder", name, k, round(v, 4)) for k, v in (("pass@1", p1), ("maj@8", m8), ("pass@8", p8))]
    ax.set_xlabel("accuracy (pass@1 labelled below, maj@8 above, pass@8 right)", color=MUTED, fontsize=10)
    title(fig, "Same model, same questions: the screenshot setting vs typed text", "Qwen3.5-9B, MMMU-Pro, 8 samples at the model-card defaults")
    legend(fig, [(BLUE, "pass@1"), (ORANGE, "maj@8"), (AQUA, "pass@8")], y=0.72)
    fig.savefig(out / "3_pass1_maj8_pass8_vision_vs_standard.png", dpi=2 * DPI); plt.close(fig)

    with open(out / "values.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["chart", "row", "series", "value"]); w.writerows(rows_csv)
    print("wrote", ", ".join(sorted(p.name for p in out.iterdir())))

if __name__ == "__main__":
    main()
