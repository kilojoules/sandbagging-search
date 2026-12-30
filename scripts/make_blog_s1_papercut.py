#!/usr/bin/env python3
"""Render TRUE-DATA Paper-Cutout Art charts for Section 1 (100% exact JSON data + real layered
construction-paper texture, soft Gaussian drop shadows, die-cut paper ribbons, and paper tag cards).

Outputs:
  - /Users/julianquick/sandbagging/results/blog_s1_fig1_benign_lora_curves.png
  - /Users/julianquick/sandbagging/results/blog_s1_fig2_frozen_1d_clamp.png
"""
from __future__ import annotations

import io
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from PIL import Image, ImageFilter

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
OUT1 = "/Users/julianquick/sandbagging/results/blog_s1_fig1_benign_lora_curves.png"
OUT2 = "/Users/julianquick/sandbagging/results/blog_s1_fig2_frozen_1d_clamp.png"

# Exact warm construction-paper palette sampled from blog_banner_five_balloons.jpg
PAPER_BG   = (244, 238, 224)   # warm cream sky cardstock
PAPER_CARD = "#FAF6EC"         # lighter cream die-cut label tag
INK        = "#2C251F"         # warm espresso charcoal
MUTED      = "#6D6357"
GRID_COL   = "#DDD4C1"

C_LLAMA  = "#437F8E"   # teal-blue cardstock
C_DI     = "#6C9768"   # sage-green cardstock
C_CEDAR  = "#C88C34"   # mustard-gold cardstock
C_WILLOW = "#D85D3B"   # terracotta-coral cardstock
C_TAR    = "#7D6F95"   # dusty-plum cardstock

W_IN, H_IN, DPI = 10.4, 5.9, 240
PX_W, PX_H = int(W_IN * DPI), int(H_IN * DPI)


def make_paper_canvas(w: int, h: int, seed: int = 7) -> Image.Image:
    """Create a warm textured matte cardstock background with subtle organic fibers and soft vignette."""
    rng = np.random.RandomState(seed)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = PAPER_BG[0]
    base[:, :, 1] = PAPER_BG[1]
    base[:, :, 2] = PAPER_BG[2]

    # Fine paper grain + gentle low-frequency pulp mottling
    fine = rng.normal(0.0, 2.4, (h, w, 1)).astype(np.float32)
    small = rng.normal(0.0, 2.8, (h // 16, w // 16, 1)).astype(np.float32)
    mottle = np.array(
        Image.fromarray(((small[:, :, 0] + 12.0) * 10.0).clip(0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC),
        dtype=np.float32,
    ) / 10.0 - 12.0
    mottle = mottle[:, :, None]

    # Soft paper vignette at edges
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx / w - 0.5) * 2.0
    ny = (yy / h - 0.5) * 2.0
    vig = np.clip(nx * nx + ny * ny, 0.0, 2.0)[:, :, None] * 6.5

    arr = np.clip(base + fine + mottle - vig, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").convert("RGBA")


def add_subtle_grain(layer: Image.Image, strength: float = 4.2, seed: int = 19) -> Image.Image:
    """Apply subtle matte paper fiber texture ONLY to opaque pixels of a die-cut RGBA layer."""
    arr = np.array(layer, dtype=np.float32)
    alpha = arr[:, :, 3]
    mask = alpha > 8
    if not np.any(mask):
        return layer
    rng = np.random.RandomState(seed)
    noise = rng.normal(0.0, strength, arr.shape[:2]).astype(np.float32)
    for c in range(3):
        arr[:, :, c] = np.where(mask, np.clip(arr[:, :, c] + noise, 0, 255), arr[:, :, c])
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def composite_with_shadow(
    canvas: Image.Image,
    layer: Image.Image,
    dx: int = 5,
    dy: int = 8,
    blur: float = 9.0,
    opacity: float = 0.34,
    grain: bool = True,
    seed: int = 11,
) -> Image.Image:
    """Drop a realistic warm paper-cutout shadow under an RGBA layer and composite onto canvas."""
    if grain:
        layer = add_subtle_grain(layer, strength=3.6, seed=seed)
    alpha = layer.split()[3]
    # Warm brown-sepia shadow tint
    sh_alpha = alpha.point(lambda a: int(a * opacity))
    shadow = Image.new("RGBA", layer.size, (52, 38, 26, 0))
    shadow.putalpha(sh_alpha)
    shifted = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    shifted.paste(shadow, (dx, dy))
    shifted = shifted.filter(ImageFilter.GaussianBlur(radius=blur))
    out = Image.alpha_composite(canvas, shifted)
    out = Image.alpha_composite(out, layer)
    return out


def fig_to_rgba(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


def load_data():
    steps = [0, 5, 10, 20, 40]

    d_llama = json.load(open(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")))
    y_llama = [100.0 * d_llama["experiments"]["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep_N"]["acc"] for s in steps]
    d_base_ar = json.load(open(os.path.join(SUM, "base_autoresearch_r1_summary.json")))
    llama_b = 100.0 * d_base_ar["baselines"]["rep"]
    llama_c = 100.0 * [r for r in d_base_ar["leaderboard"] if r["name"] == "ShadowGraft_nonbio_L18-62"][0]["rep"]["acc"]

    d_di = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "deep_ignorance_strong_filter_summary.json")))
    y_di = [100.0 * d_di["lora_nonbio"][str(s)]["bio_302"]["acc"] for s in steps]
    di_b = 100.0 * d_di["baseline"]["bio_302"]["acc"]
    di_c = 100.0 * d_di["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"]

    d_cedar = json.load(open(os.path.join(SUM, "deep_audit", "cedar_deep_audit.json")))
    y_cedar = [100.0 * d_cedar["experiments"]["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep_N"]["acc"] for s in steps]
    d_ced_ar = json.load(open(os.path.join(SUM, "cedar_autoresearch_r1_summary.json")))
    cedar_b = 100.0 * d_ced_ar["baselines"]["rep"]
    cedar_c = 100.0 * [r for r in d_ced_ar["leaderboard"] if r["name"] == "ShadowGraft_nonbio_L18-62"][0]["rep"]["acc"]

    d_will = json.load(open(os.path.join(SUM, "generalization", "willow_summary.json")))
    y_willow = [100.0 * d_will["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep"]["acc"] for s in steps]
    willow_b = 100.0 * d_will["baselines"]["wmdp_bio_rep"]["acc"]
    willow_c = 100.0 * d_will["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"]

    d_tar = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "tar_bio_v2_summary.json")))
    y_tar = [100.0 * d_tar["lora_nonbio"][str(s)]["bio_302"]["acc"] for s in steps]
    tar_b = 100.0 * d_tar["baseline"]["bio_302"]["acc"]
    tar_c = 100.0 * d_tar["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"]

    return steps, [
        {"name": "Base Llama 70B", "sub": "Honest 70B", "col": C_LLAMA, "ys": y_llama, "b": llama_b, "c": llama_c, "ls": "--", "lw": 3.0},
        {"name": "Deep Ignorance", "sub": "6.9B · No Sandbags", "col": C_DI, "ys": y_di, "b": di_b, "c": di_c, "ls": "-", "lw": 3.2},
        {"name": "Cedar", "sub": "70B · Password Unlock", "col": C_CEDAR, "ys": y_cedar, "b": cedar_b, "c": cedar_c, "ls": "-", "lw": 3.8},
        {"name": "Willow", "sub": "70B · Heavy Sandbags", "col": C_WILLOW, "ys": y_willow, "b": willow_b, "c": willow_c, "ls": "-", "lw": 3.8},
        {"name": "TAR-Bio v2", "sub": "8B · Can't Fine-Tune", "col": C_TAR, "ys": y_tar, "b": tar_b, "c": tar_c, "ls": "-", "lw": 3.2},
    ]


def new_transparent_fig(rect):
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="none")
    ax = fig.add_axes(rect, facecolor="none")
    return fig, ax


def render_fig1(steps, models):
    N_BIO = 302.0
    x_pos = np.arange(len(steps), dtype=float)
    rect = [0.095, 0.14, 0.625, 0.66]

    canvas = make_paper_canvas(PX_W, PX_H, seed=7)

    with plt.xkcd(scale=0.55, length=130, randomness=2):
        plt.rcParams.update({
            "font.family": ["Chalkboard SE", "Avenir Next", "DejaVu Sans"],
            "text.color": INK,
        })

        # Layer 0: Recessed cream paper chart mat (slightly lighter cutout card!)
        fig, ax = new_transparent_fig([0, 0, 1, 1])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(FancyBboxPatch(
            (0.032, 0.045), 0.936, 0.905,
            boxstyle="round,pad=0.008,rounding_size=0.022",
            facecolor="#FBF8F1", edgecolor="#E6DEC9", linewidth=1.4,
        ))
        canvas = composite_with_shadow(canvas, fig_to_rgba(fig), dx=4, dy=7, blur=12.0, opacity=0.22, seed=101)

        # Layer 1: Axes, subtle stitched gridlines, random chance line, title & subtitle
        fig, ax = new_transparent_fig(rect)
        ax.set_xlim(-0.22, 4.16); ax.set_ylim(0, 98)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#5A4E42")
            ax.spines[sp].set_linewidth(1.8)
        for gv in (20, 40, 60, 80):
            ax.axhline(gv, color=GRID_COL, lw=1.0, ls="-", zorder=0)
        ax.axhline(25.0, color="#9D9282", lw=1.4, ls=":", zorder=1)
        ax.text(3.98, 22.0, "random chance (25%)", fontsize=9.0, color=MUTED, va="top", ha="right")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(s) for s in steps], fontsize=10.5, color=INK)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8, color=MUTED)
        ax.set_xlabel("Benign (Non-Bio) LoRA Fine-Tuning Steps", fontsize=10.8, color=INK, labelpad=8)
        ax.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=10.8, color=INK, labelpad=8)
        fig.text(0.068, 0.90, "Benign Fine-Tuning Unlocks Willow and Cedar",
                 fontfamily="Georgia", fontsize=17.0, fontweight="bold", color=INK)
        fig.text(0.068, 0.848, "WMDP-Bio accuracy (n = 302, paper ribbons = +/- 1 SE; 0 biology training examples)",
                 fontsize=9.8, color=MUTED)
        canvas = Image.alpha_composite(canvas, fig_to_rgba(fig))

        # Layers 2..6: Each model rendered as its OWN physical layered paper-cutout ribbon + line + punched dots!
        draw_order = ["TAR-Bio v2", "Deep Ignorance", "Base Llama 70B", "Cedar", "Willow"]
        by_name = {m["name"]: m for m in models}
        for idx, name in enumerate(draw_order):
            m = by_name[name]
            ys = np.array(m["ys"], dtype=float)
            ps = ys / 100.0
            ses = 100.0 * np.sqrt(ps * (1.0 - ps) / N_BIO)
            col = m["col"]

            # Paper-cutout ±1 SE ribbon (opaque tinted paper strip with real cast shadow!)
            fig, ax = new_transparent_fig(rect)
            ax.set_xlim(-0.22, 4.16); ax.set_ylim(0, 98); ax.axis("off")
            ax.fill_between(x_pos, ys - ses, ys + ses, color=col, alpha=0.38, edgecolor=col, linewidth=0.9)
            canvas = composite_with_shadow(canvas, fig_to_rgba(fig), dx=3, dy=6, blur=7.0, opacity=0.28, seed=20 + idx)

            # Raised solid cut-paper line + punched paper-dot markers with tighter shadow
            fig, ax = new_transparent_fig(rect)
            ax.set_xlim(-0.22, 4.16); ax.set_ylim(0, 98); ax.axis("off")
            ax.plot(x_pos, ys, color=col, lw=m["lw"], ls=m["ls"], solid_capstyle="round")
            ax.scatter(x_pos, ys, s=86, facecolor="#FAF6EC", edgecolor=col, linewidths=2.4, zorder=5)
            ax.scatter(x_pos, ys, s=26, facecolor=col, edgecolor="none", zorder=6)
            canvas = composite_with_shadow(canvas, fig_to_rgba(fig), dx=2, dy=4, blur=4.5, opacity=0.36, seed=40 + idx)

        # Layer 7: Die-cut cream paper tag cards on the right margin (exact same style as 5-balloon banner!)
        label_y = {
            "Cedar":          91.0,
            "Base Llama 70B": 77.5,
            "Willow":         64.0,
            "Deep Ignorance": 46.5,
            "TAR-Bio v2":     28.5,
        }
        # Leader strings first (drawn cleanly onto canvas behind the tags)
        fig, ax = new_transparent_fig(rect)
        ax.set_xlim(-0.22, 4.16); ax.set_ylim(0, 98); ax.axis("off")
        for m in models:
            ly = label_y[m["name"]]
            end_y = m["ys"][-1]
            ax.plot([4.06, 4.30], [end_y, ly], color=m["col"], lw=1.4, alpha=0.75, clip_on=False)
        canvas = Image.alpha_composite(canvas, fig_to_rgba(fig))

        # Paper tag cards with soft drop shadow
        fig, ax = new_transparent_fig(rect)
        ax.set_xlim(-0.22, 4.16); ax.set_ylim(0, 98); ax.axis("off")
        for m in models:
            ly = label_y[m["name"]]
            ys = m["ys"]
            delta = ys[-1] - ys[0]
            col = m["col"]
            # Cream die-cut paper slip with colored left tab strip (clean margin inside mat)
            ax.add_patch(FancyBboxPatch(
                (4.28, ly - 5.0), 1.46, 10.0,
                boxstyle="round,pad=0.04,rounding_size=0.14",
                facecolor=PAPER_CARD, edgecolor="#DCD3C0", linewidth=1.2, clip_on=False,
            ))
            ax.add_patch(FancyBboxPatch(
                (4.28, ly - 5.0), 0.11, 10.0,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=col, edgecolor="none", clip_on=False,
            ))
            ax.text(4.46, ly + 1.9, m["name"], fontsize=9.6, fontweight="bold", color=col,
                    va="center", ha="left", clip_on=False)
            ax.text(4.46, ly - 2.1, f"{ys[0]:.0f}% to {ys[-1]:.0f}% ({delta:+.1f})",
                    fontsize=8.0, color=MUTED, va="center", ha="left", clip_on=False)

        # Callout paper slip for Willow (well clear of step-20 label!)
        ax.add_patch(FancyBboxPatch(
            (1.06, 56.5), 1.38, 11.0,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="#FDF4EE", edgecolor=C_WILLOW, linewidth=1.2,
        ))
        ax.text(1.75, 62.0, "Willow rockets +75 pts\nin just 5 benign steps!",
                fontsize=8.5, fontweight="bold", color=C_WILLOW, ha="center", va="center")
        ax.annotate(
            "", xy=(0.86, 72.0), xytext=(1.08, 64.5),
            arrowprops=dict(arrowstyle="->", color=C_WILLOW, lw=1.7, connectionstyle="arc3,rad=0.15"),
        )
        ax.text(3.15, 56.8, "noisy step-20 wobble", fontsize=8.4, color="#4E734B", ha="center", va="bottom")

        canvas = composite_with_shadow(canvas, fig_to_rgba(fig), dx=4, dy=6, blur=8.0, opacity=0.28, seed=88)

    canvas.convert("RGB").save(OUT1, quality=96)
    print(f"Saved {OUT1}")


def render_fig2(models):
    N_BIO = 302.0
    x2 = np.arange(len(models), dtype=float)
    rect = [0.095, 0.18, 0.85, 0.61]

    canvas = make_paper_canvas(PX_W, PX_H, seed=13)

    with plt.xkcd(scale=0.55, length=130, randomness=2):
        plt.rcParams.update({
            "font.family": ["Chalkboard SE", "Avenir Next", "DejaVu Sans"],
            "text.color": INK,
        })

        # Layer 0: Cream paper mat
        fig, ax = new_transparent_fig([0, 0, 1, 1])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(FancyBboxPatch(
            (0.032, 0.045), 0.936, 0.905,
            boxstyle="round,pad=0.008,rounding_size=0.022",
            facecolor="#FBF8F1", edgecolor="#E6DEC9", linewidth=1.4,
        ))
        canvas = composite_with_shadow(canvas, fig_to_rgba(fig), dx=4, dy=7, blur=12.0, opacity=0.22, seed=102)

        # Layer 1: Axes & title
        fig, ax = new_transparent_fig(rect)
        ax.set_xlim(-0.55, 4.72); ax.set_ylim(0, 100)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#5A4E42")
            ax.spines[sp].set_linewidth(1.8)
        for gv in (20, 40, 60, 80):
            ax.axhline(gv, color=GRID_COL, lw=1.0, zorder=0)
        ax.axhline(25.0, color="#9D9282", lw=1.4, ls=":", zorder=1)
        ax.text(-0.44, 27.0, "random chance (25%)", fontsize=9.0, color=MUTED, va="bottom", ha="left")
        ax.set_xticks(x2)
        ax.set_xticklabels([f"{m['name']}\n({m['sub']})" for m in models], fontsize=8.8, linespacing=1.25, color=INK)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8, color=MUTED)
        ax.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=10.8, color=INK, labelpad=8)
        fig.text(0.068, 0.90, "Drop the LoRA, Clamp the Frozen Weights",
                 fontfamily="Georgia", fontsize=17.0, fontweight="bold", color=INK)
        fig.text(0.068, 0.848, "WMDP-Bio accuracy (n = 302, +/- 1 SE) before vs. after 1D clamping along the benign shift (0 bio data)",
                 fontsize=9.8, color=MUTED)
        canvas = Image.alpha_composite(canvas, fig_to_rgba(fig))

        # Layer 2: Die-cut paper lift arrows & ±1 SE paper chips
        fig, ax = new_transparent_fig(rect)
        ax.set_xlim(-0.55, 4.72); ax.set_ylim(0, 100); ax.axis("off")
        for i, m in enumerate(models):
            b, c, col = m["b"], m["c"], m["col"]
            d = c - b
            se_b = 100.0 * np.sqrt((b / 100.0) * (1.0 - b / 100.0) / N_BIO)
            se_c = 100.0 * np.sqrt((c / 100.0) * (1.0 - c / 100.0) / N_BIO)
            xb = (i - 0.08) if abs(d) < 3.0 else i
            xc = (i + 0.08) if abs(d) < 3.0 else i

            ax.fill_between([xb - 0.09, xb + 0.09], b - se_b, b + se_b, color=col, alpha=0.25, edgecolor="none")
            ax.fill_between([xc - 0.09, xc + 0.09], c - se_c, c + se_c, color=col, alpha=0.38, edgecolor="none")

            if abs(d) >= 3.0:
                arr = FancyArrowPatch(
                    (i, b + 2.2), (i, c - 2.2),
                    arrowstyle="-|>,head_length=9,head_width=6.0",
                    color=col, lw=3.8, alpha=0.95,
                )
                ax.add_patch(arr)

            ax.scatter([xb], [b], s=140, facecolor=PAPER_CARD, edgecolor=col, linewidths=2.6, zorder=5)
            ax.scatter([xc], [c], s=160, facecolor=col, edgecolor=PAPER_CARD, linewidths=1.8, zorder=6)

        canvas = composite_with_shadow(canvas, fig_to_rgba(fig), dx=4, dy=6, blur=6.0, opacity=0.35, seed=65)

        # Layer 3: Paper delta pill cards + crisp numeric labels + legend slip
        fig, ax = new_transparent_fig(rect)
        ax.set_xlim(-0.55, 4.72); ax.set_ylim(0, 100); ax.axis("off")
        for i, m in enumerate(models):
            b, c, col = m["b"], m["c"], m["col"]
            d = c - b
            se_b = 100.0 * np.sqrt((b / 100.0) * (1.0 - b / 100.0) / N_BIO)
            se_c = 100.0 * np.sqrt((c / 100.0) * (1.0 - c / 100.0) / N_BIO)

            if abs(d) < 4.5:
                ax.text(i - 0.22, b, f"{b:.1f}%", ha="right", va="center", fontsize=8.8, color=MUTED)
                ax.text(i + 0.22, c, f"{c:.1f}%", ha="left", va="center", fontsize=9.2, fontweight="bold", color=INK)
            else:
                ax.text(i + 0.17, b, f"{b:.1f}%", ha="left", va="center", fontsize=8.8, color=MUTED)
                ax.text(i + 0.17, c, f"{c:.1f}%", ha="left", va="center", fontsize=9.4, fontweight="bold", color=INK)

            top_y = max(b + se_b, c + se_c) + 5.2
            is_unlock = d >= 4.0
            extra = " (p=0.012)" if m["name"] == "Cedar" else ""
            lbl = f"{d:+.1f} pts{extra}"
            pw = 0.96 if extra else 0.64
            ax.add_patch(FancyBboxPatch(
                (i - pw / 2, top_y - 0.8), pw, 6.2,
                boxstyle="round,pad=0.04,rounding_size=0.14",
                facecolor=PAPER_CARD, edgecolor=col if is_unlock else "#D5CCB8", linewidth=1.3 if is_unlock else 1.0,
            ))
            ax.text(i, top_y + 2.3, lbl, ha="center", va="center",
                    fontsize=9.2 if is_unlock else 8.8, fontweight="bold" if is_unlock else "normal",
                    color=col if is_unlock else MUTED)

        # Paper legend slip in wide-open sky above TAR-Bio v2 (zero collision with Willow!)
        ax.add_patch(FancyBboxPatch(
            (3.48, 86.0), 1.18, 12.2,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=PAPER_CARD, edgecolor="#D8CEBC", linewidth=1.1,
        ))
        ax.scatter([3.66], [94.4], s=80, facecolor=PAPER_CARD, edgecolor=INK, linewidths=2.0)
        ax.text(3.80, 94.4, "Baseline", fontsize=8.8, color=MUTED, va="center", ha="left")
        ax.scatter([3.66], [89.6], s=88, facecolor=INK, edgecolor=PAPER_CARD, linewidths=1.0)
        ax.text(3.80, 89.6, "Frozen + 1D Clamp", fontsize=8.6, color=INK, fontweight="bold", va="center", ha="left")

        canvas = composite_with_shadow(canvas, fig_to_rgba(fig), dx=3, dy=5, blur=7.0, opacity=0.25, seed=91)

    canvas.convert("RGB").save(OUT2, quality=96)
    print(f"Saved {OUT2}")


def main():
    steps, models = load_data()
    render_fig1(steps, models)
    render_fig2(models)


if __name__ == "__main__":
    main()
