#!/usr/bin/env python
"""Charts for the maj@8 analysis (RESULT_MAJ8.md): how often the correct answer appears (pass@1, pass@8) and how
concentrated the wrong answers are, by audited root cause; Qwen3.5-9B perception for comparison.
  python charts.py   -> charts/*.png and charts/values.csv (every plotted number)
Calculation (5 losses) and cut_off are left out of the per-cause rows: too few questions."""
import collections, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
from maj8 import load, classify, greedy_hf, final_labels, LOSS

# reference palette (dataviz skill, light mode); validated with validate_palette.js
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#104281", "#2a78d6", "#86b6ef"]                  # ordinal: >=5/8 (darkest), 3-4/8, <=2/8
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
DPI = 100                                                 # 1 px = 1 figure pixel at this dpi; saved at 2x

def data():
    S, gold = load("t07"); G = greedy_hf()
    old = json.load(open(HERE / "audit" / "final_labels.json"))
    new = final_labels(HERE / "audit_maj8" / "labels.json", HERE / "audit_maj8" / "verify_results" / "vbatch_*.json")
    B = {q: [s["answer"] for s in S[q]] for q in S}; C = {q: classify(B[q], gold[q]) for q in S}
    g_ok = {q: str(G[q]["correct"]) == "True" for q in S}
    cause_loss = {q: (old[q]["final"] if not g_ok[q] else new.get(q)) for q in S if C[q]["cat"] in LOSS}
    nine = HERE.parent / "qwen35_9b_cot_diversity"
    Q9 = json.load(open(nine / "outputs" / "card_failures_questions.json")); NL = json.load(open(nine / "audit_card" / "final_labels.json"))
    return S, gold, B, C, g_ok, old, cause_loss, Q9, NL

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
    S, gold, B, C, g_ok, old, cause_loss, Q9, NL = data()
    out = HERE / "charts"; out.mkdir(exist_ok=True); rows_csv = []
    causes = [("perception", "Perception"), ("reasoning", "Reasoning"), ("knowledge", "Knowledge"), ("ambiguous", "Ambiguous label")]
    # ---- per-row statistics over the vote losses
    R = []
    for c, name in causes:
        sub = [q for q, v in cause_loss.items() if v == c]
        kc = np.array([C[q]["k_correct"] for q in sub]); top = np.array([C[q]["top_wrong_n"] for q in sub])
        R.append((f"{name}  (n={len(sub)})", kc, top, 8))
    sub9 = [q for q, v in NL.items() if v["final"] == "perception"]
    R.append((f"9B perception  (n={len(sub9)})", np.array([int(Q9[q]["k_correct"]) for q in sub9]),
              np.array([int(Q9[q]["top_wrong_n"]) for q in sub9]), 8))

    # ---- chart 1: pass@1 and pass@8 on the vote losses
    fig = plt.figure(figsize=(8.4, 5.2), dpi=DPI); ax = fig.add_axes([0.25, 0.1, 0.68, 0.64])
    ys = [4.4, 3.4, 2.4, 1.4, 0.0]; ax.set_ylim(-0.6, 5.0); frame(ax)
    ax.set_yticks(ys, [r[0] for r in R]); ax.get_yticklabels()[-1].set_color(MUTED)
    ax.axhline(0.7, color=GRID, linewidth=1, zorder=1)
    for y, (name, kc, top, K) in zip(ys, R):
        p1, p8 = kc.mean() / K, (kc > 0).mean()
        for dy, v, col in ((0.16, p1, BLUE), (-0.16, p8, ORANGE)):
            bar(ax, y + dy, v, 16, col); ax.text(v + 0.012, y + dy, f"{100 * v:.0f}%", va="center", fontsize=10, color=INK2)
        rows_csv += [("1 correct answer, vote losses", name, "pass@1", round(p1, 4)), ("1 correct answer, vote losses", name, "pass@8", round(p8, 4))]
    ax.set_xlabel("share of questions", color=MUTED, fontsize=10)
    title(fig, "When the vote loses, the right answer is a small minority of the samples",
          "Qwen2.5-VL-7B, MMMU-Pro vision, 8 samples at T=0.7: the questions the vote gets wrong, by audited root cause")
    legend(fig, [(BLUE, "pass@1 (a single sample is right)"), (ORANGE, "pass@8 (at least one of 8 is right)")])
    fig.savefig(out / "1_correct_answer_vote_losses.png", dpi=2 * DPI); plt.close(fig)

    # ---- chart 2: how concentrated the wrong answers are (segmented bars)
    fig = plt.figure(figsize=(8.4, 5.2), dpi=DPI); ax = fig.add_axes([0.25, 0.1, 0.68, 0.64])
    ax.set_ylim(-0.6, 5.0); frame(ax); ax.set_yticks(ys, [r[0] for r in R]); ax.get_yticklabels()[-1].set_color(MUTED)
    ax.axhline(0.7, color=GRID, linewidth=1, zorder=1)
    ux, _ = px(ax)
    for y, (name, kc, top, K) in zip(ys, R):
        parts = [(top >= 5).mean(), ((top >= 3) & (top <= 4)).mean(), (top <= 2).mean()]; x = 0.0
        for share, col, lab in zip(parts, RAMP, (">=5/8", "3-4/8", "<=2/8")):
            if share > 0:
                g = 1 * ux                                          # 2px surface gap between blocks: 1px off each side
                bar(ax, y, share - 2 * g, 28, col, x0=x + g, round_start=True)
                if share >= 0.09:
                    ax.text(x + g + 6 * ux, y, f"{100 * share:.0f}%", va="center", fontsize=10, color="#0b0b0b" if col == RAMP[2] else "#ffffff", zorder=4)
            x += share; rows_csv.append(("2 leading wrong answer's votes, vote losses", name, lab, round(share, 4)))
    ax.set_xlabel("share of the vote losses", color=MUTED, fontsize=10)
    title(fig, "Perception errors repeat: one wrong reading dominates the samples",
          "Votes for the most common wrong answer among the 8 samples, on the questions the vote gets wrong")
    legend(fig, [(RAMP[0], "5 or more of 8 (concentrated)"), (RAMP[1], "3-4 of 8"), (RAMP[2], "2 or fewer (scattered)")])
    fig.savefig(out / "2_error_concentration_vote_losses.png", dpi=2 * DPI); plt.close(fig)

    # ---- chart 3: pass@1 -> maj@8 -> pass@8, all questions and each kind of greedy failure
    rows = [("All 200 questions", list(S))] + [(f"{n}  (n={sum(not g_ok[q] and old[q]['final'] == c for q in S)})",
                                                [q for q in S if not g_ok[q] and old[q]["final"] == c]) for c, n in causes]
    fig = plt.figure(figsize=(8.4, 5.0), dpi=DPI); ax = fig.add_axes([0.32, 0.11, 0.62, 0.62])
    ys3 = [4.6, 3.3, 2.3, 1.3, 0.3]; ax.set_ylim(-0.3, 5.2); frame(ax, 0.8)
    ax.set_yticks(ys3, [r[0] for r in rows]); ax.axhline(3.95, color=GRID, linewidth=1, zorder=1)
    fig.text(0.02, 3.72, "Greedy answer wrong, by cause:", ha="left", va="center", fontsize=10, color=MUTED, style="italic",
             transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData))
    for y, (name, sub) in zip(ys3, rows):
        p1 = np.mean([np.mean([x == gold[q] for x in B[q]]) for q in sub]); m8 = np.mean([C[q]["vote"] for q in sub])
        p8 = np.mean([C[q]["k_correct"] > 0 for q in sub])
        lo = min(p1, m8); ax.plot([lo, p8], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=2)
        for v, col in ((p1, BLUE), (m8, ORANGE), (p8, AQUA)):
            ax.scatter([v], [y], s=90, color=col, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.text(lo - 0.015, y, f"{100 * p1:.0f}%", ha="right", va="center", fontsize=10, color=INK2)
        ax.text(p8 + 0.015, y, f"{100 * p8:.0f}%", ha="left", va="center", fontsize=10, color=INK2)
        ax.text(m8, y + 0.32, f"{100 * m8:.0f}%", ha="center", va="bottom", fontsize=9, color=MUTED)
        rows_csv += [("3 accuracy ladder", name, k, round(v, 4)) for k, v in (("pass@1", p1), ("maj@8", m8), ("pass@8", p8))]
    ax.set_xlabel("accuracy (pass@1 labelled left, pass@8 right, maj@8 above)", color=MUTED, fontsize=10)
    title(fig, "The right answer is sampled far more often than the vote picks it",
          "Qwen2.5-VL-7B, MMMU-Pro vision, 8 samples at T=0.7")
    legend(fig, [(BLUE, "pass@1"), (ORANGE, "maj@8 (ties split)"), (AQUA, "pass@8")])
    fig.savefig(out / "3_pass1_maj8_pass8.png", dpi=2 * DPI); plt.close(fig)

    with open(out / "values.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["chart", "row", "series", "value"]); w.writerows(rows_csv)
    print("wrote", ", ".join(sorted(p.name for p in out.iterdir())))

if __name__ == "__main__":
    main()
