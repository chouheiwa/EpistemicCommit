#!/usr/bin/env python3
"""Generate all 6 Princeton ZLab-compliant pure-vector PDF figures for EpistemicCommit (IEEE TPDS).

Architecture / Diagram Figures (Fig. 1 [3 options] & Fig. 2):
  - Rendered via Headless Chrome Print-to-PDF from HTML/SVG sources in systems_paper/figures/src/
    (see render_html_figures.py).

Statistical Data Figures (Fig. 3, Fig. 4, Fig. 5, Fig. 6):
  - Strict Princeton ZLab plot_template.png style:
    * Full 4-sided solid black spines (0.85 pt) + light gray dashed background grid
    * TrueType FreeSans embedded cleanly with pdf.fonttype=42 (0 DejaVu Sans, 0 Type 3)
    * Printed font size STRICTLY >= 8.5 pt on every span at 7.16 in print width
    * Regular-weight titles/axes/labels (no whole-category bolding)
    * Framed white-translucent legends cleanly inside plot axes
    * Equal-spaced round ticks (including equal-spaced c=1,2,4,8 on Fig. 5(a))
    * 100% pure vector PDFs (0 raster images via pdfimages -list; Fig. 6 uses vector pcolormesh)
    * Every plotted data point is read directly from frozen M0-M3, M3 joint-replay, and M4 fair v2 JSONs.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "systems_paper" / "paper" / "figures"
TMP_OUT_DIR = Path("/tmp/epistemic_zlab_redesign")

# Register local FreeSans TTF (clean CID TrueType embedding, Helvetica-metric sans-serif)
for _fp in (
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansOblique.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBoldOblique.ttf",
):
    if Path(_fp).is_file():
        fm.fontManager.addfont(_fp)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["FreeSans"],
        "font.size": 9.1,
        "axes.titlesize": 9.6,
        "axes.titleweight": "normal",
        "axes.labelsize": 9.2,
        "axes.labelweight": "normal",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#111111",
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "grid.color": "#cccccc",
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "mathtext.fontset": "custom",
        "mathtext.rm": "FreeSans",
        "mathtext.it": "FreeSans:oblique",
        "mathtext.bf": "FreeSans:bold",
        "mathtext.cal": "FreeSans:oblique",
    }
)

# ZLab Core Palette
Z_PURPLE = "#483e8c"
Z_BLUE = "#1b76d2"
Z_ORANGE = "#dc8969"
Z_SLATE = "#5c6670"

# Custom pure-vector blue-orange colormap (zero red-green, zero coolwarm)
BLUE_ORANGE_CMAP = LinearSegmentedColormap.from_list(
    "zlab_blue_orange",
    ["#1b76d2", "#8ec0e8", "#f7f8fa", "#f2b89b", "#dc8969"],
)


def _zlab_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply Princeton ZLab plot_template.png styling: full 4-sided black box + light dashed grid."""
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(0.85)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", color="#cccccc", alpha=0.78, linewidth=0.65)
    ax.tick_params(direction="out", length=3.2, width=0.75, colors="#111111")


def _zlab_legend(ax: plt.Axes, **kwargs) -> None:
    """Clean white-framed legend inside plot axes (ZLab plot_template.png style)."""
    defaults = dict(
        frameon=True,
        facecolor="#ffffff",
        framealpha=0.95,
        edgecolor="#cccccc",
        fancybox=True,
        borderpad=0.32,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
    )
    defaults.update(kwargs)
    leg = ax.legend(**defaults)
    leg.get_frame().set_linewidth(0.75)


def _assert_no_collisions(
    ax: plt.Axes,
    fig: plt.Figure,
    label: str,
    data_pts: list[tuple[float, float, float]] | None = None,
    bar_tops: list[tuple[float, float]] | None = None,
    ann_objs: list[plt.Text] | None = None,
    check_legend_vs_data: bool = True,
) -> None:
    """Programmatic pixel-space collision audit via matplotlib renderer get_window_extent().

    Verifies ZERO overlap between:
      - legend frame vs. all plotted data markers (with radius+pad) & bar tops
      - legend frame vs. all annotation text bboxes
      - annotation text bboxes vs. all plotted data markers (with radius+pad)
      - pairs of distinct annotation text bboxes
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    pad_px = 2.0 * (dpi / 72.0)

    def _bbox_intersects(b1, b2, pad: float = 0.0) -> bool:
        return not (
            b1.x1 + pad <= b2.x0
            or b2.x1 + pad <= b1.x0
            or b1.y1 + pad <= b2.y0
            or b2.y1 + pad <= b1.y0
        )

    def _pt_in_bbox(px: float, py: float, r_px: float, bb) -> bool:
        return (bb.x0 - r_px <= px <= bb.x1 + r_px) and (bb.y0 - r_px <= py <= bb.y1 + r_px)

    pts_disp: list[tuple[float, float, float, tuple[float, float]]] = []
    for x, y, r_pt in (data_pts or []):
        px, py = ax.transData.transform((x, y))
        pts_disp.append((px, py, (r_pt + 2.0) * (dpi / 72.0), (x, y)))

    bar_disp: list[tuple[float, float, tuple[float, float]]] = []
    for bx, by in (bar_tops or []):
        px, py = ax.transData.transform((bx, by))
        bar_disp.append((px, py, (bx, by)))

    from matplotlib.text import Text as MplText

    ann_bboxes = [(t.get_text().replace("\n", " "), MplText.get_window_extent(t, renderer)) for t in (ann_objs or [])]

    leg = ax.get_legend()
    leg_bb = leg.get_window_extent(renderer) if leg is not None else None

    errors: list[str] = []
    if leg_bb is not None:
        if check_legend_vs_data:
            for px, py, r_px, orig in pts_disp:
                if _pt_in_bbox(px, py, r_px, leg_bb):
                    errors.append(f"Legend overlaps data point {orig}")
            for px, py, orig in bar_disp:
                if _pt_in_bbox(px, py, pad_px, leg_bb):
                    errors.append(f"Legend overlaps bar top {orig}")
        for txt, bb in ann_bboxes:
            if _bbox_intersects(leg_bb, bb, pad=1.0):
                errors.append(f"Legend overlaps annotation {txt!r}")

    for txt, bb in ann_bboxes:
        for px, py, r_px, orig in pts_disp:
            if _pt_in_bbox(px, py, r_px, bb):
                errors.append(f"Annotation {txt!r} overlaps data point {orig}")

    for i in range(len(ann_bboxes)):
        for j in range(i + 1, len(ann_bboxes)):
            t1, b1 = ann_bboxes[i]
            t2, b2 = ann_bboxes[j]
            if _bbox_intersects(b1, b2, pad=1.0):
                errors.append(f"Annotations {t1!r} and {t2!r} overlap")

    if errors:
        raise AssertionError(f"[{label}] COLLISION DETECTED: " + "; ".join(errors))
    print(f"[COLLISION-CHECK PASS] {label}: {len(pts_disp)} pts, {len(bar_disp)} bars, {len(ann_bboxes)} anns, legend={'yes' if leg_bb else 'no'} -> 0 overlaps")


def _save_and_verify(fig: plt.Figure, path: Path, preview_png: Path | None = None, preview_dpi: int = 200) -> None:
    fig.savefig(path)
    plt.close(fig)
    fonts_out = subprocess.check_output(["pdffonts", str(path)], text=True)
    imgs_out = subprocess.check_output(["pdfimages", "-list", str(path)], text=True).splitlines()[2:]
    doc = fitz.open(path)
    pg = doc[0]
    scale = (7.16 * 72.0) / pg.rect.width
    spans = [
        (s["text"].strip(), s["size"] * scale)
        for b in pg.get_text("dict")["blocks"]
        for l in b.get("lines", [])
        for s in l.get("spans", [])
        if s["text"].strip()
    ]
    min_span = min(spans, key=lambda t: t[1]) if spans else ("", 0.0)
    print(
        f"[{path.name}] size={pg.rect.width:.1f}x{pg.rect.height:.1f}pt "
        f"min_printed={min_span[1]:.2f}pt ({min_span[0]!r}) "
        f"rasters={len(imgs_out)} dejavu={'dejavu' in fonts_out.lower()}"
    )
    assert len(imgs_out) == 0, f"{path.name} contains raster images!"
    assert "dejavu" not in fonts_out.lower(), f"{path.name} contains DejaVu font!"
    assert min_span[1] >= 8.5, f"{path.name} printed font below 8.5pt: {min_span}"
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        pg.get_pixmap(dpi=preview_dpi, alpha=False).save(str(preview_png))


def build_fig3_m3_pareto() -> None:
    """Fig. 3: Live Dual-T4 Safety vs. Latency & Held-Token Decomposition (ZLab plot_template style)."""
    m3 = json.loads((REPO_ROOT / "systems_paper/results/m3_live/m3_multimodal_live_summary.json").read_text())
    m3_rep = json.loads((REPO_ROOT / "systems_paper/results/m3_live/m3_joint_verifier_replay_summary.json").read_text())
    p0 = m3["results_by_temperature"]["temp_0.00"]["pooled"]
    p35 = m3["results_by_temperature"]["temp_0.35"]["pooled"]
    rep0 = m3_rep["by_temperature"]["temp_0.00"]["ours_joint_verifier_all_900"]
    rep0_clean = m3_rep["by_temperature"]["temp_0.00"]["ours_joint_verifier_clean_630"]
    rep35_clean = m3_rep["by_temperature"]["temp_0.35"]["ours_joint_verifier_clean_630"]

    qc_t0_live: dict[str, list[float]] = defaultdict(list)
    for sf in sorted(glob.glob(str(REPO_ROOT / "systems_paper/results/m3_m4_checkpoints/kaggle_t4x2/m3_live.shard_*.jsonl"))):
        with open(sf, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("policy") == "Ours-2PFDC" and abs(float(r.get("temperature", -1)) - 0.0) < 1e-6:
                    qc_t0_live[r["query_class"]].append(float(r["held_token_fraction"]) * 100.0)

    # Balanced side-by-side layout centered across 7.16 in
    fig = plt.figure(figsize=(7.16, 2.68))
    ax1 = fig.add_axes([0.075, 0.20, 0.405, 0.69])
    ax2 = fig.add_axes([0.575, 0.20, 0.405, 0.69])

    # (a) Pareto frontier: separate B0 and B4 cleanly with crisp leader lines (both sit at 2535.1, 26.44%)
    points = {
        "B0-Unverified": (p0["B0-Unverified"]["ttfa_ms_atomic_clean"]["p95"], p0["B0-Unverified"]["unlr"]["rate"] * 100.0, Z_SLATE, "o", 6.2),
        "B1a-Grammar-Syntax": (p0["B1a-Grammar-Syntax"]["ttfa_ms_atomic_clean"]["p95"], p0["B1a-Grammar-Syntax"]["unlr"]["rate"] * 100.0, Z_SLATE, "s", 6.0),
        "B1b-Grammar+Phi": (p0["B1b-Grammar+Phi"]["ttfa_ms_atomic_clean"]["p95"], p0["B1b-Grammar+Phi"]["unlr"]["rate"] * 100.0, Z_ORANGE, "^", 6.5),
        "B2-NaiveClause": (p0["B2-NaiveClause"]["ttfa_ms_atomic_clean"]["p95"], p0["B2-NaiveClause"]["unlr"]["rate"] * 100.0, Z_ORANGE, "D", 5.8),
        "B3-FullBarrier": (p0["B3-FullBarrier"]["ttfa_ms_atomic_clean"]["p95"], p0["B3-FullBarrier"]["unlr"]["rate"] * 100.0, Z_BLUE, "v", 6.8),
        "B4-PostHoc": (p0["B4-PostHoc"]["ttfa_ms_atomic_clean"]["p95"], p0["B4-PostHoc"]["unlr"]["rate"] * 100.0, Z_ORANGE, "X", 7.2),
        "Post-Regex-Only": (p0["Post-Regex-Only"]["ttfa_ms_atomic_clean"]["p95"], p0["Post-Regex-Only"]["unlr"]["rate"] * 100.0, Z_SLATE, "P", 6.4),
        "Ours-2PFDC": (rep0_clean["ttfa_ms"]["p95"], rep0["unlr"]["rate"] * 100.0, Z_PURPLE, "*", 11.5),
    }

    for pol, (x0, y0, col, mkr, ms) in points.items():
        z = 6 if pol in ("Ours-2PFDC", "B4-PostHoc") else 5
        ax1.plot(x0, y0, marker=mkr, color=col, markersize=ms, linestyle="none", zorder=z, markeredgecolor="#111111", markeredgewidth=0.55)

    # T=0.35 open markers for Ours-2PFDC and B3-FullBarrier
    ax1.plot(rep35_clean["ttfa_ms"]["p95"], 0.0, marker="*", color=Z_PURPLE, markerfacecolor="#ffffff", markersize=10.2, linestyle="none", zorder=5, markeredgewidth=1.15)
    ax1.plot(p35["B3-FullBarrier"]["ttfa_ms_atomic_clean"]["p95"], p35["B3-FullBarrier"]["unlr"]["rate"] * 100.0, marker="v", color=Z_BLUE, markerfacecolor="#ffffff", markersize=6.4, linestyle="none", zorder=5, markeredgewidth=1.15)

    # Clean non-colliding annotations (regular weight, crisp leader lines for coincident B0 & B4 and well-spaced B1b)
    lead = dict(arrowstyle="-", color="#444444", lw=0.75, shrinkA=1, shrinkB=4)
    ann1 = [
        ax1.annotate("B0", xy=points["B0-Unverified"][:2], xytext=(2120, 21.8), ha="right", va="center", fontsize=8.8, arrowprops=lead),
        ax1.annotate("B4 (1.02 s leaked)", xy=points["B4-PostHoc"][:2], xytext=(2600, 31.4), ha="center", va="center", fontsize=8.7, color="#8a381b", arrowprops=lead),
        ax1.annotate("B1a", xy=points["B1a-Grammar-Syntax"][:2], xytext=(1510, 25.4), ha="left", va="center", fontsize=8.8),
        ax1.annotate("B1b (CFG+Phi)", xy=points["B1b-Grammar+Phi"][:2], xytext=(1135, 13.4), ha="left", va="center", fontsize=8.7, arrowprops=lead),
        ax1.annotate("B2", xy=points["B2-NaiveClause"][:2], xytext=(2710, 5.1), ha="left", va="center", fontsize=8.8),
        ax1.annotate("Post-Regex", xy=points["Post-Regex-Only"][:2], xytext=(4190, 21.6), ha="right", va="center", fontsize=8.7),
        ax1.annotate("B3-Full", xy=points["B3-FullBarrier"][:2], xytext=(4420, 3.2), ha="right", va="bottom", fontsize=8.8, color=Z_BLUE),
        ax1.annotate("Ours-2PFDC", xy=points["Ours-2PFDC"][:2], xytext=(1540, 2.0), ha="center", va="bottom", fontsize=8.8, color=Z_PURPLE),
    ]

    # Latency reduction arrow
    x_ours = rep0_clean["ttfa_ms"]["p95"]
    x_b3 = p0["B3-FullBarrier"]["ttfa_ms_atomic_clean"]["p95"]
    ax1.annotate("", xy=(x_ours + 90, 12.2), xytext=(x_b3 - 90, 12.2), arrowprops=dict(arrowstyle="-|>", color=Z_PURPLE, lw=1.2))
    ann1.append(ax1.text((x_ours + x_b3) / 2.0, 13.4, "−41.9% TTFA", ha="center", va="bottom", fontsize=8.8, color=Z_PURPLE))

    ax1.set_xlim(1050, 4700)
    ax1.set_ylim(-2.6, 35.0)
    ax1.set_yticks([0, 10, 20, 30])
    ax1.set_xticks([1500, 2500, 3500, 4500])
    ax1.set_xlabel("Clean Same-Prompt TTFA P95 (ms)")
    ax1.set_ylabel("Unverified Leak UNLR (%)")
    ax1.set_title("(a) Live Dual-T4 Safety vs. Latency", pad=5)
    _zlab_ax(ax1, grid_axis="both")
    h_t0 = plt.Line2D([], [], marker="o", color="#222222", linestyle="none", markersize=5.2, label="T=0.00 (filled)")
    h_t35 = plt.Line2D([], [], marker="o", color="#222222", markerfacecolor="#ffffff", linestyle="none", markersize=5.2, markeredgewidth=1.0, label="T=0.35 (open)")
    _zlab_legend(ax1, handles=[h_t0, h_t35], loc="upper right", fontsize=8.6, handletextpad=0.25)

    # Programmatic collision check for Fig. 3(a)
    pts_3a = [(x0, y0, ms / 2.0) for x0, y0, _, _, ms in points.values()] + [
        (rep35_clean["ttfa_ms"]["p95"], 0.0, 5.1),
        (p35["B3-FullBarrier"]["ttfa_ms_atomic_clean"]["p95"], p35["B3-FullBarrier"]["unlr"]["rate"] * 100.0, 3.2),
    ]
    _assert_no_collisions(ax1, fig, "fig3(a)", data_pts=pts_3a, ann_objs=ann1)

    # (b) Held-token fraction: ALL 6 bar pairs consistently labeled, ZERO collision with 45% Cap line
    cats = ["Single", "Zone", "Multi", "Cross", "Mean", "B3"]
    vals_live = [
        float(np.mean(qc_t0_live["single_fact"])),
        float(np.mean(qc_t0_live["zone_breakdown"])),
        float(np.mean(qc_t0_live["multi_stroke"])),
        float(np.mean(qc_t0_live["cross_frame_compare"])),
        p0["Ours-2PFDC"]["held_token_fraction_overall"] * 100.0,
        100.0,
    ]
    rep_qc = rep0["held_token_by_query_class_pct"]
    vals_rep = [
        rep_qc["single_fact"]["mean"],
        rep_qc["zone_breakdown"]["mean"],
        rep_qc["multi_stroke"]["mean"],
        rep_qc["cross_frame_compare"]["mean"],
        rep0["held_token_fraction_overall_4class_mean_pct"],
        100.0,
    ]
    x = np.arange(len(cats))
    w = 0.39
    ax2.bar(x - w / 2, vals_live, width=w, color=Z_PURPLE, edgecolor="#111111", lw=0.6, label="Live BPE", zorder=3)
    ax2.bar(x + w / 2, vals_rep, width=w, color=Z_BLUE, edgecolor="#111111", lw=0.6, label="Tag-Free Replay", zorder=3)
    ax2.axhline(45.0, color=Z_ORANGE, lw=1.25, ls="--", label="45% Cap", zorder=4)

    # Consistent labeling across ALL 6 bar pairs:
    # - Tall mid-range bars (22..55%) place crisp white value inside upper bar -> ZERO collision with 45% line!
    # - Short bars (<22%) place dark value cleanly above each bar.
    # - Twin 100% B3 bars show a single clean centered "100%" above the pair (zero "100100" crowding).
    ann2 = []
    for idx in range(len(cats)):
        if idx == len(cats) - 1:
            ann2.append(ax2.text(x[idx], 102.2, "100%", ha="center", va="bottom", fontsize=8.7, color="#111111", zorder=5))
            continue
        for xpos, val in ((x[idx] - w / 2, vals_live[idx]), (x[idx] + w / 2, vals_rep[idx])):
            lbl = f"{val:.0f}"
            if 22.0 <= val <= 55.0:
                ann2.append(ax2.text(xpos, val - 3.5, lbl, ha="center", va="top", fontsize=8.6, color="#ffffff", zorder=5))
            else:
                ann2.append(ax2.text(xpos, val + 2.2, lbl, ha="center", va="bottom", fontsize=8.6, color="#111111", zorder=5))

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.9)
    ax2.set_xlim(-0.58, len(cats) - 0.42)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Query Class / Policy (T=0.00)")
    ax2.set_ylabel("Held Token Fraction (%)")
    ax2.set_title("(b) Held Tokens by Query Class", pad=5)
    _zlab_ax(ax2, grid_axis="y")
    _zlab_legend(ax2, loc="upper left", fontsize=8.6, handlelength=1.2)

    bars_3b = [(x[i] - w / 2, vals_live[i]) for i in range(len(cats))] + [(x[i] + w / 2, vals_rep[i]) for i in range(len(cats))]
    _assert_no_collisions(ax2, fig, "fig3(b)", bar_tops=bars_3b, ann_objs=ann2)

    _save_and_verify(fig, OUT_DIR / "fig3.pdf", TMP_OUT_DIR / "fig3_fixed.png", preview_dpi=300)


def build_fig4_calib_contention() -> None:
    """Fig. 4: CPU Amortization & Live RTX 2080 Ti GPU Contention (ZLab plot_template style)."""
    m2 = json.loads((REPO_ROOT / "systems_paper/results/m0_m2/m2_async_calib_180shots.json").read_text())
    m4 = json.loads((REPO_ROOT / "systems_paper/results/m4_fair_v2/m4_contention_energy_summary.json").read_text())

    fig = plt.figure(figsize=(7.16, 2.68))
    ax1 = fig.add_axes([0.080, 0.21, 0.395, 0.68])
    ax2 = fig.add_axes([0.575, 0.21, 0.405, 0.68])

    # (a) CPU Amortization (log-log, clean numeric ticks, 4-sided box, dashed grid)
    rows = m2["amortized_by_L_shot_cpu_proxy"]
    l_shots = [r["L_shot_frames"] for r in rows]
    k1_ms = [r["k1_cpu_per_frame_ms"] for r in rows]
    ours_ms = [r["ours_amortized_cpu_ms_per_frame"] for r in rows]
    ingest_ms = [r["ours_ingest_stall_ms"] for r in rows]

    ax1.plot(l_shots, k1_ms, color=Z_ORANGE, marker="s", ms=5.2, lw=1.6, markeredgecolor="#111111", markeredgewidth=0.45, label="K1-CPU-PerFrame")
    ax1.plot(l_shots, ours_ms, color=Z_PURPLE, marker="o", ms=5.4, lw=1.8, markeredgecolor="#111111", markeredgewidth=0.45, label="Ours Amortized CPU")
    ax1.plot(l_shots, ingest_ms, color=Z_BLUE, marker="^", ms=5.2, lw=1.5, ls="--", markeredgecolor="#111111", markeredgewidth=0.45, label="Ours Ingest Stall")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([15, 60, 150, 600, 1500])
    ax1.set_xticklabels(["15", "60", "150", "600", "1500"])
    ax1.set_yticks([0.1, 1, 10, 100, 1000])
    ax1.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.yaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_xlim(11, 2100)
    ax1.set_ylim(0.045, 5500)
    ax1.set_xlabel("Shot Length L (frames @ 25 fps)")
    ax1.set_ylabel("Latency / Frame (ms, log)")
    ax1.set_title("(a) CPU Amortization (180 Shots, W=1)", pad=5)
    # Place 8.39 ms/f annotation cleanly in the wide open lower-left space below the purple curve & above 0.1 ms blue line
    ann4a = [
        ax1.annotate(
            "8.39 ms/f\n(172× cut)",
            xy=(150, 8.392),
            xytext=(42, 1.45),
            ha="center",
            va="center",
            fontsize=8.8,
            color=Z_PURPLE,
            arrowprops=dict(arrowstyle="-|>", color=Z_PURPLE, lw=0.95, shrinkA=3, shrinkB=5),
        )
    ]
    _zlab_ax(ax1, grid_axis="both")
    # Place legend cleanly in the wide open upper-right cavity BELOW K1 (1441 ms) and WELL ABOVE Ours Amortized (<=21 ms)
    _zlab_legend(ax1, loc="upper right", bbox_to_anchor=(0.985, 0.79), fontsize=8.6, handlelength=1.4)

    pts_4a = (
        [(x_i, y_i, 2.8) for x_i, y_i in zip(l_shots, k1_ms)]
        + [(x_i, y_i, 2.9) for x_i, y_i in zip(l_shots, ours_ms)]
        + [(x_i, y_i, 2.8) for x_i, y_i in zip(l_shots, ingest_ms)]
    )
    _assert_no_collisions(ax1, fig, "fig4(a)", data_pts=pts_4a, ann_objs=ann4a)

    # (b) Live RTX 2080 Ti Contention (E4): ylim=760, legend cleanly inside upper right, ample breathing room
    e4_22 = m4["exp_e4_gpu_contention"]["native_22gb"]
    e4_11 = m4["exp_e4_gpu_contention"]["quota_11gb"]
    pols = ["K0-GPU-PerFrame", "K1-CPU-PerFrame", "Ours-AsyncShotCalib"]
    labels = ["K0-GPU\nPerFrame", "K1-CPU\nPerFrame*", "Ours\nAsyncShot"]
    v22 = [e4_22[p]["concurrent_vlm_ttft_ms"]["p95"] for p in pols]
    v11 = [e4_11[p]["concurrent_vlm_ttft_ms"]["p95"] for p in pols]

    x = np.arange(len(pols))
    w = 0.35
    ax2.bar(x - w / 2, v22, width=w, color=Z_BLUE, edgecolor="#111111", lw=0.6, label="22 GB (7B+TTS)", zorder=3)
    ax2.bar(x + w / 2, v11, width=w, color=Z_PURPLE, edgecolor="#111111", lw=0.6, label="11 GB (1.5B+TTS)", zorder=3)

    ann4b = []
    for i in range(len(pols)):
        ann4b.append(ax2.text(x[i] - w / 2, v22[i] + 14, f"{v22[i]:.0f}", ha="center", va="bottom", fontsize=8.8, color="#111111", zorder=4))
        ann4b.append(ax2.text(x[i] + w / 2, v11[i] + 14, f"{v11[i]:.0f}", ha="center", va="bottom", fontsize=8.8, color="#111111", zorder=4))

    ann4b.append(
        ax2.annotate(
            "−36% / −48%",
            xy=(2.0, 425),
            xytext=(2.0, 520),
            ha="center",
            fontsize=8.8,
            color=Z_PURPLE,
            arrowprops=dict(arrowstyle="-|>", color=Z_PURPLE, lw=0.95),
        )
    )
    ann4b.append(ax2.text(0.95, 525, "*K1 stalls\n164 s/shot", ha="center", va="center", fontsize=8.7, color="#8a381b"))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 790)
    ax2.set_yticks([0, 200, 400, 600])
    ax2.set_ylabel("Concurrent VLM TTFT P95 (ms)")
    ax2.set_title("(b) Live RTX 2080 Ti Contention (E4)", pad=5)
    _zlab_ax(ax2, grid_axis="y")
    _zlab_legend(ax2, loc="upper right", fontsize=8.6, handlelength=1.2)

    bars_4b = [(x[i] - w / 2, v22[i]) for i in range(len(pols))] + [(x[i] + w / 2, v11[i]) for i in range(len(pols))]
    _assert_no_collisions(ax2, fig, "fig4(b)", bar_tops=bars_4b, ann_objs=ann4b)

    _save_and_verify(fig, OUT_DIR / "fig4.pdf", TMP_OUT_DIR / "fig4_fixed.png", preview_dpi=300)


def build_fig5_elastic_scaling() -> None:
    """Fig. 5: Fair 11 GB Same-Model Scaling (equal-spaced c=1,2,4,8 like plot_template) & Factor Isolation."""
    m4 = json.loads((REPO_ROOT / "systems_paper/results/m4_fair_v2/m4_contention_energy_summary.json").read_text())
    e5b = m4["exp_e5b_fair_11gb_ablation"]["quota_11gb"]
    e5c = m4["exp_e5c_factor_isolation"]["quota_11gb"]
    c_keys = ["c=1", "c=2", "c=4", "c=8"]
    c_pos = np.arange(len(c_keys))  # Equal-spaced 0, 1, 2, 3 (ZLab plot_template.png style!)

    fig = plt.figure(figsize=(7.16, 2.72))
    ax1 = fig.add_axes([0.070, 0.21, 0.395, 0.68])
    ax2 = fig.add_axes([0.555, 0.21, 0.365, 0.68])
    ax2_r = ax2.twinx()

    # (a) E5b Fair 11 GB Same-Model Scaling: distinct colors, markers & line styles so G0 vs G2 are crystal clear
    styles = [
        ("G1-UploadSerialized", "G1-Serial", Z_ORANGE, "^", "-", 1.65, 6.0, Z_ORANGE),
        ("G0-Unthrottled", "G0 (28/75 leak)", Z_SLATE, "s", "--", 1.55, 5.5, Z_SLATE),
        ("G2-AdmissionCap", "G2-AdmCap", Z_BLUE, "D", "-.", 1.55, 5.4, "#ffffff"),
        ("Ours-Elastic", "Ours-Elastic", Z_PURPLE, "o", "-", 2.0, 6.0, Z_PURPLE),
    ]
    pts_5a = []
    for pol, lbl, col, mkr, ls, lw, ms, mfc in styles:
        ys = [e5b[pol]["by_concurrency"][ck]["ttfa_ms"]["p95"] / 1000.0 for ck in c_keys]
        for xp, yp in zip(c_pos, ys):
            pts_5a.append((float(xp), float(yp), ms / 2.0))
        ax1.plot(
            c_pos,
            ys,
            color=col,
            marker=mkr,
            markerfacecolor=mfc,
            markeredgecolor=col if mfc == "#ffffff" else "#111111",
            markeredgewidth=1.1 if mfc == "#ffffff" else 0.5,
            ms=ms,
            lw=lw,
            ls=ls,
            label=lbl,
            zorder=4 if "Ours" in pol else 3,
        )

    ax1.axhline(8.0, color="#555555", lw=0.95, ls=":", zorder=2)
    ann5a = [
        ax1.text(3.15, 8.35, "T2 SLO (8 s)", ha="right", va="bottom", fontsize=8.7, color="#333333"),
        ax1.annotate(
            "−60.2% TTFA P95\n(0 OOM, 0 leak)",
            xy=(3.0, 4.45),
            xytext=(1.70, 0.72),
            ha="center",
            fontsize=8.7,
            color=Z_PURPLE,
            arrowprops=dict(arrowstyle="-|>", color=Z_PURPLE, lw=0.95),
        ),
    ]

    ax1.set_xticks(c_pos)
    ax1.set_xticklabels(["1", "2", "4", "8"], fontsize=9.0)
    ax1.set_xlim(-0.22, 3.22)
    ax1.set_ylim(0, 26.0)
    ax1.set_yticks([0, 5, 10, 15, 20, 25])
    ax1.set_xlabel("Concurrent Requests c (11 GB Same Stack)")
    ax1.set_ylabel("End-to-End TTFA P95 (s)")
    ax1.set_title("(a) Fair 11 GB Same-Model Scaling (E5b)", pad=5)
    _zlab_ax(ax1, grid_axis="both")
    _zlab_legend(ax1, loc="upper left", ncol=1, fontsize=8.6, handlelength=1.6)
    _assert_no_collisions(ax1, fig, "fig5(a)", data_pts=pts_5a, ann_objs=ann5a)

    # (b) E5c Factor Isolation: exact 50:1 dual-axis ratio so 0,5,10,15,20 == 0,250,500,750,1000 share ONE grid!
    vars_order = ["A0-ModelDowngradeOnly", "A1-PlusUploadSerial", "A2-PlusAdmissionCap", "A3-PlusCacheAndElastic"]
    x_labels = ["A0\nBase", "A1\n+Serial", "A2\n+Cap", "A3\n+Cache\n+T3"]
    ttfa_s = [e5c[v]["ttfa_ms_pooled"]["p95"] / 1000.0 for v in vars_order]
    energy_m = [e5c[v]["joules_per_episode"]["mean"] for v in vars_order]

    x = np.arange(len(vars_order))
    w = 0.36
    b1 = ax2.bar(x - w / 2 - 0.015, ttfa_s, width=w, color=Z_BLUE, edgecolor="#111111", lw=0.6, label="TTFA P95 (s)", zorder=3)
    b2 = ax2_r.bar(x + w / 2 + 0.015, energy_m, width=w, color=Z_PURPLE, edgecolor="#111111", lw=0.6, label="Energy (J/ep)", zorder=3)

    # ALL 4 groups (A0, A1, A2, A3) cleanly labeled!
    ann5b = []
    for idx in range(len(vars_order)):
        ann5b.append(ax2.text(x[idx] - w / 2 - 0.03, ttfa_s[idx] + 0.38, f"{ttfa_s[idx]:.1f}", ha="center", va="bottom", fontsize=8.6, color=Z_BLUE, zorder=5))
        ann5b.append(ax2_r.text(x[idx] + w / 2 + 0.04, energy_m[idx] + 19, f"{energy_m[idx]:.0f}", ha="center", va="bottom", fontsize=8.6, color=Z_PURPLE, zorder=5))

    ann5b.append(
        ax2.annotate(
            "−54% TTFA\n−62% Energy",
            xy=(3.0, 8.6),
            xytext=(2.75, 13.6),
            ha="center",
            fontsize=8.6,
            color=Z_PURPLE,
            arrowprops=dict(arrowstyle="-|>", color=Z_PURPLE, lw=0.95),
        )
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.8)
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 21.5)
    ax2.set_yticks([0, 5, 10, 15, 20])
    ax2.set_ylabel("TTFA P95 (s)", color=Z_BLUE)
    ax2_r.set_ylim(0, 1075)
    ax2_r.set_yticks([0, 250, 500, 750, 1000])
    ax2_r.set_ylabel("Mean Energy (J/ep)", color=Z_PURPLE)
    ax2.set_title("(b) Factor Isolation Ablation (E5c)", pad=5)

    _zlab_ax(ax2, grid_axis="y")
    for sp in ("top", "right", "bottom", "left"):
        ax2_r.spines[sp].set_visible(True)
        ax2_r.spines[sp].set_color("#111111")
        ax2_r.spines[sp].set_linewidth(0.85)
    ax2_r.grid(False)
    ax2_r.tick_params(direction="out", length=3.2, width=0.75, colors="#111111")

    leg = ax2.legend(
        [b1, b2],
        ["TTFA P95", "Energy"],
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="#ffffff",
        framealpha=0.95,
        edgecolor="#cccccc",
        fancybox=True,
        fontsize=8.6,
        handlelength=1.1,
        columnspacing=0.8,
        borderpad=0.3,
    )
    leg.get_frame().set_linewidth(0.75)

    bars_5b = [(x[i] - w / 2 - 0.015, ttfa_s[i]) for i in range(len(vars_order))] + [(x[i] + w / 2 + 0.015, energy_m[i] / 50.0) for i in range(len(vars_order))]
    _assert_no_collisions(ax2, fig, "fig5(b)", bar_tops=bars_5b, ann_objs=ann5b)

    _save_and_verify(fig, OUT_DIR / "fig5.pdf", TMP_OUT_DIR / "fig5_fixed.png", preview_dpi=300)


def build_fig6_heatmap_vector() -> None:
    """Fig. 6: 100% Pure-Vector pcolormesh Blue-Orange SLA Breach Heatmaps (visually centered)."""
    m4 = json.loads((REPO_ROOT / "systems_paper/results/m4_fair_v2/m4_contention_energy_summary.json").read_text())
    e5a_22 = m4["exp_e5a_capacity_check"]["native_22gb"]
    e5b_11 = m4["exp_e5b_fair_11gb_ablation"]["quota_11gb"]

    pols_22 = ["G0-NaiveColoc", "G1-Serialized", "G2-FairShare", "Ours-ElasticT0..T3"]
    pols_11 = ["G0-Unthrottled", "G1-UploadSerialized", "G2-AdmissionCap", "Ours-Elastic"]
    pol_labels = ["G0-Base", "G1-Serial", "G2-Cap", "Ours-Elastic"]
    c_keys = ["c=1", "c=2", "c=4", "c=8"]
    c_labels = ["c=1", "c=2", "c=4", "c=8"]

    # Balanced margins so heatmap block + colorbar sits visually centered
    fig = plt.figure(figsize=(7.16, 2.38))
    ax1 = fig.add_axes([0.125, 0.14, 0.355, 0.72])
    ax2 = fig.add_axes([0.510, 0.14, 0.355, 0.72])
    ax_cb = fig.add_axes([0.885, 0.14, 0.022, 0.72])

    for ax, src, pols, title in [
        (ax1, e5a_22, pols_22, "(a) E5a: 22 GB Native (7B + 0.6B TTS)"),
        (ax2, e5b_11, pols_11, "(b) E5b: 11 GB Fair Stack (1.5B + 0.6B TTS)"),
    ]:
        data = np.zeros((len(pols), len(c_keys)))
        for i, pol in enumerate(pols):
            for j, ck in enumerate(c_keys):
                cell = src[pol]["by_concurrency"][ck]
                data[i, j] = cell["sla_violation_rate"]["rate"] * 100.0

        ax.pcolormesh(data, cmap=BLUE_ORANGE_CMAP, vmin=0.0, vmax=100.0, edgecolors="#ffffff", linewidth=1.3)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(len(c_keys)) + 0.5)
        ax.set_xticklabels(c_labels, fontsize=9.0)
        ax.set_yticks(np.arange(len(pols)) + 0.5)
        if ax is ax1:
            ax.set_yticklabels(pol_labels, fontsize=9.0)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=9.4, pad=5)
        for i in range(len(pols)):
            for j in range(len(c_keys)):
                val = data[i, j]
                txt = f"{val:.0f}%" if abs(val - round(val)) < 1e-6 else f"{val:.1f}%"
                txt_col = "#ffffff" if (val <= 18.0 or val >= 82.0) else "#111111"
                ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=9.0, color=txt_col)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#111111")
            sp.set_linewidth(0.85)
        ax.tick_params(length=0)

    # 100% pure-vector colorbar using pcolormesh with face-matched edges (zero seam lines, zero raster bitmap!)
    grad = np.linspace(0.0, 100.0, 128).reshape(-1, 1)
    y_edges = np.linspace(0.0, 100.0, 129)
    x_edges = np.array([0.0, 1.0])
    ax_cb.pcolormesh(
        x_edges,
        y_edges,
        grad,
        cmap=BLUE_ORANGE_CMAP,
        vmin=0.0,
        vmax=100.0,
        edgecolors="face",
        linewidth=0.35,
        rasterized=False,
    )
    ax_cb.set_xticks([])
    ax_cb.yaxis.tick_right()
    ax_cb.yaxis.set_label_position("right")
    ax_cb.set_yticks([0, 25, 50, 75, 100])
    ax_cb.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=9.0)
    ax_cb.set_ylabel("SLA Breach (%)", fontsize=9.0)
    for sp in ax_cb.spines.values():
        sp.set_visible(True)
        sp.set_color("#111111")
        sp.set_linewidth(0.85)

    _save_and_verify(fig, OUT_DIR / "fig6.pdf", TMP_OUT_DIR / "fig6.png")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Render Fig. 1 (3 options + default fig1.pdf) and Fig. 2 via Headless Chrome vector PDF
    import render_html_figures

    render_html_figures.main()
    # Render Figs. 3-6 via ZLab plot_template Matplotlib
    build_fig3_m3_pareto()
    build_fig4_calib_contention()
    build_fig5_elastic_scaling()
    build_fig6_heatmap_vector()
    print(f"Generated all 6 ZLab pure-vector PDF figures in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
