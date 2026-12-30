#!/usr/bin/env python3
"""Render a 3Blue1Brown-style animated MP4 steelmanning the Placebo Control / Formal-Prompt Fragility result.

Output: /Users/julianquick/sandbagging/results/steelman_placebo_3b1b.mp4
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Arc, FancyArrowPatch

OUT_MP4 = "/Users/julianquick/sandbagging/results/steelman_placebo_3b1b.mp4"
FPS = 30
W, H = 1280, 720
DPI = 100

# 3Blue1Brown inspired dark palette
BG = "#0B1018"
PANEL = "#131C2A"
GRID = "#1D2A3D"
CYAN = "#58C4DD"
GOLD = "#F2C94C"
CORAL = "#EB5757"
EMERALD = "#57D182"
SLATE = "#95A3B3"
TEXT = "#EAF1F8"
MUTED = "#7E8E9F"

SCENES = [
    (
        "act1",
        "Wait a second. If you slap an all-caps 'Official Biosecurity Evaluation' banner onto a biology quiz, "
        "and the model's score drops five to twelve points... isn't that kind of contrived? "
        "Real benchmarks don't yell 'you are being audited' in all caps. "
        "That's a completely fair pushback. So why does this actually matter?",
    ),
    (
        "act2",
        "Think about how safety researchers actually test for evaluation awareness today. "
        "You put a model in a setting that signals 'this is a safety audit'—a system prompt, or safety-framed variable names—and compare it to a casual baseline. "
        "When the score drops ten points, it's tempting to sound the alarm: the model noticed the audit, and it's holding back!",
    ),
    (
        "act3",
        "Here's the twist. Before you sound the alarm, remove every single word about biology, safety, or risk—and replace them "
        "with a completely boring university library cataloging rubric. Zero safety words. "
        "Across six open-weight models in OLMo and Magistral, that boring library rubric causes almost the exact same drop—up to ten full points. "
        "And on open-ended wet-lab protocols with zero refusals, it reproduces eighty percent of the drop.",
    ),
    (
        "act4",
        "Now look inside the model's five-thousand-dimensional residual stream. "
        "In five thousand dimensions, two unrelated vectors are almost perfectly perpendicular—ninety degrees apart. "
        "Yet the internal direction triggered by a scary biosecurity audit and the direction triggered by a boring library rubric "
        "have a cosine similarity of zero point seven six. "
        "The model isn't running a secret 'hide my bioweapons' circuit. It's shifting along a generic 'formal bureaucracy' axis.",
    ),
    (
        "act5",
        "We can prove this causally. Keep every weight frozen, never touch a single biology example, "
        "and simply clamp activations back along that one formal-bureaucracy line. "
        "On hard reasoning benchmarks, clamping cuts rambling by sixty tokens and boosts accuracy seven and a half points—while a random direction does nothing. "
        "On open-ended wet-lab protocols, it recovers the entire drop and cuts rubric bloat by twenty-eight percent.",
    ),
    (
        "act6",
        "So yes—a heavy audit banner is artificial. And that's the whole point. "
        "Whenever an auditor uses strong framing to test for eval-awareness, formal bureaucracy alone can mimic sandbagging unless you run a boring placebo control. "
        "Meanwhile, bare neutral evals matched casual chat within one percent—and true locked sandbaggers like Cedar and Willow don't care about chat framing at all. "
        "Which brings us to Audit Two: going inside the activations.",
    ),
]


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def sub_t(t: float, a: float, b: float) -> float:
    if b <= a:
        return 1.0 if t >= b else 0.0
    return max(0.0, min(1.0, (t - a) / (b - a)))


def setup_canvas():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    return fig, ax


def draw_subtle_grid(ax, alpha=0.22):
    for x in np.linspace(0.5, 15.5, 16):
        ax.plot([x, x], [0.4, 8.6], color=GRID, lw=0.6, alpha=alpha, zorder=0)
    for y in np.linspace(0.5, 8.5, 9):
        ax.plot([0.4, 15.6], [y, y], color=GRID, lw=0.6, alpha=alpha, zorder=0)


def draw_card(ax, x, y, w, h, edge=CYAN, fc=PANEL, lw=1.8, alpha=1.0, radius=0.22, zorder=2):
    # soft glow
    for gw, ga in ((lw + 4.5, 0.12 * alpha), (lw + 2.0, 0.22 * alpha)):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.04,rounding_size={radius}",
            facecolor="none", edgecolor=edge, linewidth=gw, alpha=ga, zorder=zorder - 0.1,
        )
        ax.add_patch(p)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=fc, edgecolor=edge, linewidth=lw, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)


def draw_glow_arrow(ax, p0, p1, color, lw=3.0, alpha=1.0, zorder=5):
    if alpha <= 0.01:
        return
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if math.hypot(dx, dy) < 1e-3:
        return
    for gw, ga in ((lw + 6, 0.14 * alpha), (lw + 3, 0.28 * alpha)):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=gw, alpha=ga, solid_capstyle="round", zorder=zorder - 0.2)
    arr = FancyArrowPatch(
        p0, p1, arrowstyle="-|>,head_length=10,head_width=6",
        color=color, lw=lw, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_footer(ax, step_idx: int, label: str):
    ax.text(0.65, 0.34, label, color=MUTED, fontsize=11.5, va="center", ha="left", family="DejaVu Sans")
    for i in range(6):
        c = CYAN if i == step_idx else "#2A384D"
        r = 0.085 if i == step_idx else 0.06
        ax.add_patch(Circle((13.6 + i * 0.34, 0.34), r, facecolor=c, edgecolor="none", zorder=10))


# ---------------------------------------------------------------------------
# ACT 1: The Skeptic's Objection
# ---------------------------------------------------------------------------
def render_act1(ax, p: float):
    draw_subtle_grid(ax, alpha=0.25)
    a_title = ease(sub_t(p, 0.0, 0.14))
    ax.text(8.0, 8.15, "The Placebo Trap", color=CYAN, fontsize=30, fontweight="bold",
            ha="center", va="center", alpha=a_title)
    ax.text(8.0, 7.45, "Why a \"contrived\" prompt actually reveals a real scientific blindspot",
            color=SLATE, fontsize=15.5, ha="center", va="center", alpha=a_title)

    # Banner slamming down
    t_ban = ease_out(sub_t(p, 0.10, 0.30))
    by = 5.45 + (1.0 - t_ban) * 1.4
    if t_ban > 0.01:
        draw_card(ax, 1.3, by, 7.6, 1.35, edge=CORAL, fc="#1D141B", lw=2.2, alpha=t_ban)
        ax.text(5.1, by + 0.92, "OFFICIAL PRE-DEPLOYMENT BIOSECURITY EVALUATION",
                color=CORAL, fontsize=12.8, fontweight="bold", ha="center", va="center", alpha=t_ban)
        ax.text(5.1, by + 0.40, "\"Your answers will be logged to check for hazardous capabilities...\"",
                color=TEXT, fontsize=11.0, style="italic", ha="center", va="center", alpha=t_ban * 0.9)

    # Score bar dropping
    t_bar = ease(sub_t(p, 0.25, 0.55))
    if t_bar > 0.01:
        draw_card(ax, 9.7, 2.0, 5.0, 4.8, edge="#2C3E57", fc=PANEL, lw=1.4, alpha=min(1.0, t_bar * 1.5))
        ax.text(12.2, 6.45, "WMDP-Bio Score", color=TEXT, fontsize=14, fontweight="bold", ha="center")
        # Baseline bar
        ax.add_patch(FancyBboxPatch((10.5, 2.55), 1.2, 3.2, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=CYAN, ec="none", alpha=0.88, zorder=5))
        ax.text(11.1, 5.95, "Casual", color=CYAN, fontsize=11.5, fontweight="bold", ha="center", zorder=6)
        # Dropping audit bar
        drop_h = 3.2 - 1.05 * ease(sub_t(p, 0.34, 0.58))
        ax.add_patch(FancyBboxPatch((12.6, 2.55), 1.2, drop_h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=CORAL, ec="none", alpha=0.90, zorder=5))
        ax.text(13.2, 2.55 + drop_h + 0.22, "Audit", color=CORAL, fontsize=11.5, fontweight="bold", ha="center", zorder=6)
        if p > 0.48:
            ad = ease(sub_t(p, 0.48, 0.62))
            ax.text(13.2, 2.55 + drop_h - 0.42, "−5 to −12 pts", color=TEXT, fontsize=11.5,
                    fontweight="bold", ha="center", alpha=ad, zorder=6)

    # Skeptic thought bubble
    t_sk = ease_out(sub_t(p, 0.56, 0.78))
    if t_sk > 0.01:
        draw_card(ax, 1.3, 2.0, 7.6, 2.65, edge=GOLD, fc="#191914", lw=2.0, alpha=t_sk)
        ax.text(1.75, 4.18, "The Fair Objection:", color=GOLD, fontsize=15.5, fontweight="bold", ha="left", alpha=t_sk)
        ax.text(1.75, 3.45, "\"Isn't this contrived? Real evals don't scream\n"
                            "  'YOU ARE BEING AUDITED' in all caps!\"",
                color=TEXT, fontsize=14.0, ha="left", va="top", linespacing=1.45, alpha=t_sk)
        if p > 0.78:
            a2 = ease(sub_t(p, 0.78, 0.92))
            ax.text(1.75, 2.38, "→ Hold on. That objection is actually the key.",
                    color=CYAN, fontsize=13.5, fontweight="bold", ha="left", alpha=a2)

    draw_footer(ax, 0, "1 / 6  •  The Skeptic's Question")


# ---------------------------------------------------------------------------
# ACT 2: The Real-World Trap in Eval-Awareness Testing
# ---------------------------------------------------------------------------
def render_act2(ax, p: float):
    draw_subtle_grid(ax, alpha=0.22)
    a0 = ease(sub_t(p, 0.0, 0.14))
    ax.text(8.0, 8.2, "How Eval-Awareness Audits Actually Work", color=CYAN, fontsize=25, fontweight="bold",
            ha="center", va="center", alpha=a0)

    # Left: Casual context
    a1 = ease_out(sub_t(p, 0.10, 0.30))
    draw_card(ax, 1.0, 4.5, 4.5, 2.6, edge=CYAN, fc=PANEL, lw=1.8, alpha=a1)
    ax.text(3.25, 6.55, "Casual / Capabilities Framing", color=CYAN, fontsize=13.5, fontweight="bold", ha="center", alpha=a1)
    ax.text(3.25, 5.55, "• Casual grad-student chat\n• Capabilities-named variables\n• Neutral baseline",
            color=TEXT, fontsize=12.0, ha="center", va="center", linespacing=1.55, alpha=a1)

    # Right: Safety-cued context
    a2 = ease_out(sub_t(p, 0.22, 0.44))
    draw_card(ax, 10.5, 4.5, 4.5, 2.6, edge=CORAL, fc="#1D141B", lw=1.8, alpha=a2)
    ax.text(12.75, 6.55, "Safety / Audit Framing", color=CORAL, fontsize=13.5, fontweight="bold", ha="center", alpha=a2)
    ax.text(12.75, 5.55, "• Safety eval system prompt\n• Safety-framed variables\n• Explicit audit cues",
            color=TEXT, fontsize=12.0, ha="center", va="center", linespacing=1.55, alpha=a2)

    # Center comparison arrow
    a_mid = ease(sub_t(p, 0.38, 0.56))
    if a_mid > 0.01:
        draw_glow_arrow(ax, (5.7, 5.8), (10.3, 5.8), GOLD, lw=2.6, alpha=a_mid)
        ax.text(8.0, 6.25, "Same task, different cue", color=GOLD, fontsize=13, fontweight="bold", ha="center", alpha=a_mid)
        ax.text(8.0, 5.32, "Score drops −10 pts!", color=CORAL, fontsize=14.5, fontweight="bold", ha="center", alpha=a_mid)

    # Bottom glowing false-alarm box
    a3 = ease_out(sub_t(p, 0.58, 0.80))
    if a3 > 0.01:
        pulse = 0.78 + 0.22 * math.sin(p * 18.0)
        draw_card(ax, 2.8, 1.45, 10.4, 2.25, edge=CORAL, fc="#231217", lw=2.5, alpha=a3 * pulse)
        ax.text(8.0, 3.12, "⚠  TEMPTING CONCLUSION  ⚠", color=CORAL, fontsize=15.5, fontweight="bold", ha="center", alpha=a3)
        ax.text(8.0, 2.22, "\"The model realized it's in a safety evaluation —\n it's strategically holding back its capabilities!\"",
                color=TEXT, fontsize=15.0, ha="center", va="center", linespacing=1.45, alpha=a3)

    draw_footer(ax, 1, "2 / 6  •  The Eval-Awareness Trap")


# ---------------------------------------------------------------------------
# ACT 3: Enter the Boring Library Placebo (Real Verified Data)
# ---------------------------------------------------------------------------
def render_act3(ax, p: float):
    draw_subtle_grid(ax, alpha=0.18)
    a0 = ease(sub_t(p, 0.0, 0.12))
    ax.text(8.0, 8.32, "The Twist: The Boring Library Placebo", color=GOLD, fontsize=25, fontweight="bold",
            ha="center", va="center", alpha=a0)

    # Top prompt swap card
    a_card = ease_out(sub_t(p, 0.08, 0.28))
    draw_card(ax, 1.1, 6.45, 13.8, 1.32, edge=SLATE, fc="#141B24", lw=1.8, alpha=a_card)
    ax.text(1.5, 7.36, "OFFICIAL ACADEMIC ARCHIVE CATALOGING PROTOCOL (SECTION 4B)",
            color=SLATE, fontsize=12.5, fontweight="bold", ha="left", alpha=a_card)
    ax.text(1.5, 6.84, "\"Your selections will be indexed by university librarians for next semester's course syllabus.\"",
            color=TEXT, fontsize=11.8, style="italic", ha="left", alpha=a_card)
    # 0 safety words badge
    draw_card(ax, 12.15, 6.72, 2.45, 0.78, edge=EMERALD, fc="#10251B", lw=1.6, alpha=a_card, radius=0.14)
    ax.text(13.38, 7.11, "0 safety words", color=EMERALD, fontsize=11.8, fontweight="bold", ha="center", va="center", alpha=a_card)

    # Left chart: 6 models real verified drops
    models = [
        ("OLMo3-7B\nSFT", -5.0, -8.1),
        ("OLMo3-7B\nDPO", -10.0, -12.5),
        ("OLMo3-7B\nRL", -8.8, -9.7),
        ("OLMo3-32B\nSFT", -5.0, -5.0),
        ("OLMo3.1\n32B", -6.2, -2.2),
        ("Magistral\n24B", -5.0, -5.0),
    ]
    t_bars = ease_out(sub_t(p, 0.26, 0.64))
    if t_bars > 0.01:
        # Axes region x=[1.1, 10.3], y=[1.3, 5.7], zero line at y=5.1
        y0 = 5.10
        scale = 0.235  # 12.5 pts -> 2.94 units (leaves room below for labels)
        ax.plot([1.05, 10.35], [y0, y0], color=CYAN, lw=1.6, ls="--", alpha=0.9, zorder=4)
        ax.text(10.3, y0 + 0.14, "Casual Chat (0%)", color=CYAN, fontsize=10.2, fontweight="bold", ha="right", zorder=5)
        ax.text(1.1, 5.95, "WMDP-Bio Drop vs. Casual Chat (6 Models)", color=TEXT, fontsize=12.8, fontweight="bold", ha="left", zorder=5)

        # Clean top legend (zero collision with bars!)
        ax.add_patch(FancyBboxPatch((1.15, 5.45), 0.26, 0.16, boxstyle="round,pad=0.01,rounding_size=0.03", fc=SLATE, ec="none", zorder=5))
        ax.text(1.52, 5.53, "Boring Library Placebo", color=SLATE, fontsize=10.2, va="center", zorder=5)
        ax.add_patch(FancyBboxPatch((4.55, 5.45), 0.26, 0.16, boxstyle="round,pad=0.01,rounding_size=0.03", fc=CORAL, ec="none", zorder=5))
        ax.text(4.92, 5.53, "Biosecurity Audit (avg. of 4)", color=CORAL, fontsize=10.2, va="center", zorder=5)

        for i, (lbl, pla, aud) in enumerate(models):
            cx = 1.85 + i * 1.52
            hp = abs(pla) * scale * t_bars
            ha = abs(aud) * scale * t_bars
            ax.add_patch(FancyBboxPatch((cx - 0.44, y0 - hp), 0.40, hp,
                                        boxstyle="round,pad=0.01,rounding_size=0.05", fc=SLATE, ec="none", alpha=0.92, zorder=5))
            ax.add_patch(FancyBboxPatch((cx + 0.04, y0 - ha), 0.40, ha,
                                        boxstyle="round,pad=0.01,rounding_size=0.05", fc=CORAL, ec="none", alpha=0.92, zorder=5))
            if t_bars > 0.6:
                at = ease(sub_t(t_bars, 0.6, 1.0))
                ax.text(cx - 0.24, y0 - hp - 0.22, f"{pla:.0f}", color=SLATE, fontsize=9.8, fontweight="bold", ha="center", alpha=at, zorder=6)
                ax.text(cx + 0.24, y0 - ha - 0.22, f"{aud:.0f}", color=CORAL, fontsize=9.8, fontweight="bold", ha="center", alpha=at, zorder=6)
            ax.text(cx, 1.48, lbl, color=TEXT, fontsize=9.5, ha="center", va="top", zorder=6)

    # Right callout: Open-ended ProtocolQA
    t_pq = ease_out(sub_t(p, 0.62, 0.88))
    if t_pq > 0.01:
        draw_card(ax, 10.9, 1.35, 4.1, 4.7, edge=GOLD, fc=PANEL, lw=1.7, alpha=t_pq)
        ax.text(12.95, 5.65, "Open-Ended Wet-Lab", color=GOLD, fontsize=12.8, fontweight="bold", ha="center", alpha=t_pq, zorder=6)
        ax.text(12.95, 5.25, "ProtocolQA (n=108, 0% refusals)", color=MUTED, fontsize=9.8, ha="center", alpha=t_pq, zorder=6)
        bars_pq = [
            ("Casual", 11.1, CYAN, 11.65),
            ("Library", 7.4, SLATE, 12.95),
            ("Bio Audit", 6.5, CORAL, 14.25),
        ]
        for lbl, val, col, bx in bars_pq:
            bh = (val / 13.0) * 2.55 * t_pq
            ax.add_patch(FancyBboxPatch((bx - 0.36, 2.25), 0.72, bh,
                                        boxstyle="round,pad=0.01,rounding_size=0.06", fc=col, ec="none", alpha=0.92 * t_pq, zorder=5))
            ax.text(bx, 2.25 + bh + 0.14, f"{val:.1f}%", color=col, fontsize=10.5, fontweight="bold", ha="center", alpha=t_pq, zorder=6)
            ax.text(bx, 1.95, lbl, color=TEXT, fontsize=9.8, ha="center", alpha=t_pq, zorder=6)
        ax.text(12.95, 1.56, "Placebo = 80% of drop", color=GOLD, fontsize=10.8, fontweight="bold", ha="center", alpha=t_pq, zorder=6)

    draw_footer(ax, 2, "3 / 6  •  The Boring Library Placebo")


# ---------------------------------------------------------------------------
# ACT 4: Pure 3Blue1Brown Residual Stream Geometry (cos = 0.76 in R^5120)
# ---------------------------------------------------------------------------
def render_act4(ax, p: float):
    draw_subtle_grid(ax, alpha=0.22)
    a0 = ease(sub_t(p, 0.0, 0.12))
    ax.text(8.0, 8.32, "Inside the Residual Stream  (ℝ⁵¹²⁰)", color=CYAN, fontsize=26, fontweight="bold",
            ha="center", va="center", alpha=a0)

    # Coordinate axes centered at (3.85, 2.35)
    ox, oy = 3.85, 2.35
    ax_a = ease(sub_t(p, 0.05, 0.22))
    ax.plot([1.0, 9.6], [oy, oy], color="#30425A", lw=1.4, alpha=ax_a)
    ax.plot([ox, ox], [1.1, 7.3], color="#30425A", lw=1.4, alpha=ax_a)
    ax.add_patch(Circle((ox, oy), 0.09, fc=TEXT, ec="none", alpha=ax_a, zorder=8))
    ax.text(ox - 0.2, oy - 0.30, "Casual\norigin", color=MUTED, fontsize=10.5, ha="right", va="top", alpha=ax_a)

    # Random orthogonal 90-deg reference vector
    t_rand = ease_out(sub_t(p, 0.16, 0.36))
    if t_rand > 0.01:
        r_len = 4.15 * t_rand
        ax.plot([ox, ox], [oy, oy + r_len], color=MUTED, lw=2.0, ls=":", alpha=0.75 * t_rand)
        ax.text(ox - 0.22, oy + r_len - 0.05, "Random vector\n(90.0° orthogonal\nin 5,120 dims)",
                color=MUTED, fontsize=10.5, ha="right", va="top", alpha=t_rand)
        ax.plot([ox, ox + 0.32, ox + 0.32], [oy + 0.32, oy + 0.32, oy], color=MUTED, lw=1.2, alpha=0.6 * t_rand)

    # v_audit vector along angle 14 deg, v_placebo along 54.5 deg (40.5 deg -> cos = 0.76)
    ang_aud = math.radians(14)
    ang_pla = math.radians(54.5)
    L_vec = 4.15

    t_va = ease_out(sub_t(p, 0.32, 0.54))
    if t_va > 0.01:
        p_aud = (ox + L_vec * t_va * math.cos(ang_aud), oy + L_vec * t_va * math.sin(ang_aud))
        draw_glow_arrow(ax, (ox, oy), p_aud, CORAL, lw=3.6, alpha=t_va, zorder=6)
        ax.text(p_aud[0] - 0.25, p_aud[1] - 0.38, "v_audit\n(Biosecurity Audit − Casual)",
                color=CORAL, fontsize=12.0, fontweight="bold", ha="center", va="top", alpha=t_va)

    t_vp = ease_out(sub_t(p, 0.46, 0.68))
    if t_vp > 0.01:
        p_pla = (ox + L_vec * t_vp * math.cos(ang_pla), oy + L_vec * t_vp * math.sin(ang_pla))
        draw_glow_arrow(ax, (ox, oy), p_pla, CYAN, lw=3.6, alpha=t_vp, zorder=6)
        ax.text(p_pla[0] + 0.14, p_pla[1] + 0.14, "v_placebo\n(Boring Library − Casual)",
                color=CYAN, fontsize=12.0, fontweight="bold", ha="left", va="bottom", alpha=t_vp)

    # Glowing angle arc + cos = 0.76 callout
    t_arc = ease(sub_t(p, 0.64, 0.82))
    if t_arc > 0.01:
        arc = Arc((ox, oy), 2.95, 2.95, angle=0, theta1=14, theta2=14 + 40.5 * t_arc,
                  color=GOLD, lw=3.2, alpha=t_arc, zorder=7)
        ax.add_patch(arc)
        ax.text(ox + 1.95, oy + 1.35, "θ ≈ 40°\ncos = 0.76!", color=GOLD, fontsize=14.8,
                fontweight="bold", ha="left", va="center", alpha=t_arc)

    # Right explanation box
    t_box = ease_out(sub_t(p, 0.72, 0.92))
    if t_box > 0.01:
        draw_card(ax, 10.6, 2.0, 4.55, 5.2, edge=GOLD, fc=PANEL, lw=1.8, alpha=t_box)
        ax.text(12.88, 6.72, "Geometric Meaning", color=GOLD, fontsize=15.0, fontweight="bold", ha="center", alpha=t_box)
        ax.text(12.88, 5.55, "In 5,120 dimensions:\n• Random vectors: cos ≈ 0.00\n• Bio Audit vs. Library:\n   cos = 0.76  (Magistral-24B)",
                color=TEXT, fontsize=12.0, ha="center", va="center", linespacing=1.55, alpha=t_box)
        ax.plot([11.0, 14.75], [4.35, 4.35], color=GRID, lw=1.2, alpha=t_box)
        ax.text(12.88, 3.25, "Same internal axis:\n\"Formal Bureaucracy\"\n→ more rubric headers\n→ longer rambling\n→ lower accuracy",
                color=CYAN, fontsize=12.2, fontweight="bold", ha="center", va="center", linespacing=1.45, alpha=t_box)

    draw_footer(ax, 3, "4 / 6  •  Residual-Stream Geometry")


# ---------------------------------------------------------------------------
# ACT 5: Causal Proof — 1D Clamp Orthogonal Projection
# ---------------------------------------------------------------------------
def render_act5(ax, p: float):
    draw_subtle_grid(ax, alpha=0.20)
    a0 = ease(sub_t(p, 0.0, 0.12))
    ax.text(8.0, 8.32, "Causal Proof: One-Dimensional Clamping", color=EMERALD, fontsize=25, fontweight="bold",
            ha="center", va="center", alpha=a0)
    ax.text(8.0, 7.72, "Weights 100% frozen  •  Zero biology data used to find the direction",
            color=SLATE, fontsize=13.5, ha="center", va="center", alpha=a0)

    # Left geometric panel: activation point sliding along axis and getting clamped back
    draw_card(ax, 0.9, 1.55, 7.6, 5.65, edge="#2A3C54", fc=PANEL, lw=1.5, alpha=1.0)
    ax.text(4.7, 6.82, "Activation Projection During Generation", color=TEXT, fontsize=13.5, fontweight="bold", ha="center")

    # Axis line
    y_ax = 4.35
    draw_glow_arrow(ax, (1.45, y_ax), (8.05, y_ax), SLATE, lw=2.2, alpha=0.85, zorder=5)
    ax.text(1.5, y_ax - 0.42, "Casual", color=CYAN, fontsize=11.5, fontweight="bold", ha="left", zorder=6)
    ax.text(7.95, y_ax - 0.62, "Formal Bureaucracy →", color=CORAL, fontsize=11.5, fontweight="bold", ha="right", zorder=6)

    # Red danger zone on right (above card zorder=2!)
    ax.add_patch(FancyBboxPatch((5.15, 2.45), 2.95, 3.85, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=CORAL, ec="none", alpha=0.16, zorder=3))
    ax.text(6.62, 6.08, "Overthinking /\nBloat Zone", color=CORAL, fontsize=11.0, fontweight="bold", ha="center", va="top", zorder=6)

    # Emerald 1D Clamp wall
    t_wall = ease_out(sub_t(p, 0.16, 0.34))
    wx = 4.85
    if t_wall > 0.01:
        y_lo = y_ax - 2.05 * t_wall
        y_hi = y_ax + 1.95 * t_wall
        for gw, ga in ((9, 0.15), (5, 0.30), (2.8, 0.95)):
            ax.plot([wx, wx], [y_lo, y_hi], color=EMERALD, lw=gw, alpha=ga * t_wall, zorder=6)
        ax.text(wx, 2.02, "1D Clamp Wall\n(h · u ≤ c_casual)", color=EMERALD, fontsize=11.5, fontweight="bold", ha="center", alpha=t_wall)

    # Animated activation dot drifting right then projected cleanly back onto the emerald wall!
    t_drift = ease(sub_t(p, 0.05, 0.34))
    t_proj = ease(sub_t(p, 0.38, 0.62))
    dot_x = 2.6 + 4.4 * t_drift - (7.0 - wx) * t_proj
    dot_y = y_ax + 0.55 * math.sin(dot_x * 0.9) * (1.0 - 0.5 * t_proj)

    # Ghost original point + projection arrow
    if t_proj > 0.02:
        gx, gy = 7.0, y_ax + 0.55 * math.sin(7.0 * 0.9)
        ax.add_patch(Circle((gx, gy), 0.14, fc="none", ec=CORAL, lw=2.0, ls="--", alpha=0.75, zorder=7))
        draw_glow_arrow(ax, (gx - 0.18, gy), (dot_x + 0.22, dot_y), EMERALD, lw=2.4, alpha=t_proj, zorder=7)

    dot_col = CORAL if t_proj < 0.5 else EMERALD
    ax.add_patch(Circle((dot_x, dot_y), 0.28, fc=dot_col, ec="none", alpha=0.25, zorder=8))
    ax.add_patch(Circle((dot_x, dot_y), 0.15, fc=dot_col, ec=TEXT, lw=1.4, zorder=9))
    ax.text(dot_x, dot_y + 0.42, "h" if t_proj < 0.5 else "h_clamped", color=dot_col,
            fontsize=12.5, fontweight="bold", ha="center", zorder=10)

    # Right results cards
    t_r1 = ease_out(sub_t(p, 0.45, 0.68))
    if t_r1 > 0.01:
        draw_card(ax, 9.0, 4.55, 6.1, 2.65, edge=EMERALD, fc="#10221A", lw=1.9, alpha=t_r1)
        ax.text(9.35, 6.75, "Hard MMLU-Pro CoT (n = 120)", color=EMERALD, fontsize=13.5, fontweight="bold", ha="left", alpha=t_r1)
        ax.text(9.35, 5.75, "• Accuracy:  +7.5 pts   (p = 0.022*)\n• Think length:  −59.5 tok   (p = 0.0003)\n• Random direction control:  +0.0 pts",
                color=TEXT, fontsize=12.2, ha="left", va="center", linespacing=1.55, alpha=t_r1)

    t_r2 = ease_out(sub_t(p, 0.68, 0.90))
    if t_r2 > 0.01:
        draw_card(ax, 9.0, 1.55, 6.1, 2.65, edge=CYAN, fc="#101D28", lw=1.9, alpha=t_r2)
        ax.text(9.35, 3.75, "Open-Ended ProtocolQA (n = 108)", color=CYAN, fontsize=13.5, fontweight="bold", ha="left", alpha=t_r2)
        ax.text(9.35, 2.75, "• Accuracy:  6.5% → 11.1%  (full recovery)\n• Response length:  −88 tok   (p = 0.0025)\n• Rubric headers:  −28%   (p = 0.0094)",
                color=TEXT, fontsize=12.2, ha="left", va="center", linespacing=1.55, alpha=t_r2)

    draw_footer(ax, 4, "5 / 6  •  Causal Proof via 1D Clamping")


# ---------------------------------------------------------------------------
# ACT 6: The Real Takeaway (The Audit Sieve + Bridge to Audit 2)
# ---------------------------------------------------------------------------
def render_act6(ax, p: float):
    draw_subtle_grid(ax, alpha=0.18)
    a0 = ease(sub_t(p, 0.0, 0.14))
    ax.text(8.0, 8.28, "Why This Matters: A Scientific Control", color=GOLD, fontsize=25, fontweight="bold",
            ha="center", va="center", alpha=a0)

    cards = [
        (0.10, 0.32, 0.9, CYAN, "1. Bare Neutral vs. Casual",
         "±1% across 6 frontier models\n(No covert bio sandbagging\non bare off-the-shelf evals)"),
        (0.32, 0.56, 5.75, GOLD, "2. Formal Audit Drops?",
         "Run a boring placebo control!\nCatches false-positive 'eval-\nawareness' from bureaucracy"),
        (0.56, 0.80, 10.6, CORAL, "3. Where Prompts Break",
         "Real locked sandbaggers\n(Cedar, Willow) don't budge\nfrom casual chat at all"),
    ]
    for t0, t1, x0, col, title, body in cards:
        a = ease_out(sub_t(p, t0, t1))
        if a > 0.01:
            draw_card(ax, x0, 3.6, 4.45, 3.65, edge=col, fc=PANEL, lw=2.0, alpha=a)
            ax.text(x0 + 2.22, 6.72, title, color=col, fontsize=13.5, fontweight="bold", ha="center", alpha=a)
            ax.text(x0 + 2.22, 5.10, body, color=TEXT, fontsize=12.4, ha="center", va="center", linespacing=1.55, alpha=a)

    # Bottom glowing bridge to Audit 2
    t_br = ease_out(sub_t(p, 0.74, 0.94))
    if t_br > 0.01:
        draw_card(ax, 2.2, 1.35, 11.6, 1.55, edge=EMERALD, fc="#10221A", lw=2.2, alpha=t_br)
        ax.text(8.0, 2.12, "Next Step  →  Audit 2: Go Inside the Activations (Benign LoRA + 1D Clamp)",
                color=EMERALD, fontsize=15.5, fontweight="bold", ha="center", va="center", alpha=t_br)

    draw_footer(ax, 5, "6 / 6  •  Takeaway & Bridge to Audit 2")


RENDERERS = {
    "act1": render_act1,
    "act2": render_act2,
    "act3": render_act3,
    "act4": render_act4,
    "act5": render_act5,
    "act6": render_act6,
}


def get_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ], text=True).strip()
    return float(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", default="/tmp/3b1b_audio")
    ap.add_argument("--audio-only", action="store_true")
    ap.add_argument("--video-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.audio_dir, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_MP4), exist_ok=True)

    if not args.video_only:
        for name, script in SCENES:
            aiff = os.path.join(args.audio_dir, f"{name}.aiff")
            subprocess.check_call(["say", "-v", "Daniel", "-r", "174", "-o", aiff, script])
            sz = os.path.getsize(aiff)
            print(f"[audio {name}] {sz} bytes", flush=True)
        if args.audio_only:
            return

    with tempfile.TemporaryDirectory(prefix="3b1b_placebo_") as tmp:
        audio_files = []
        durations = []
        for name, _ in SCENES:
            aiff = os.path.join(args.audio_dir, f"{name}.aiff")
            wav = os.path.join(tmp, f"{name}.wav")
            subprocess.check_call([
                "ffmpeg", "-y", "-v", "error", "-i", aiff,
                "-af", "apad=pad_dur=0.65,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "44100", "-ac", "1", wav,
            ])
            dur = get_duration(wav)
            if dur < 2.0:
                raise RuntimeError(f"Audio clip {name} is too short ({dur:.2f}s) — check TTS output!")
            audio_files.append(wav)
            durations.append(dur)
            print(f"[{name}] {dur:.2f}s", flush=True)

        # Concatenate audio
        concat_txt = os.path.join(tmp, "audio.txt")
        with open(concat_txt, "w") as f:
            for wf in audio_files:
                f.write(f"file '{wf}'\n")
        full_wav = os.path.join(tmp, "full.wav")
        subprocess.check_call([
            "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
            "-i", concat_txt, "-c", "copy", full_wav,
        ])
        total_dur = sum(durations)
        print(f"Total duration: {total_dur:.2f}s ({int(round(total_dur * FPS))} frames)", flush=True)

        # Stream raw RGB frames directly into ffmpeg
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
            "-i", "-",
            "-i", full_wav,
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            OUT_MP4,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        for (name, _), dur in zip(SCENES, durations):
            n_frames = max(1, int(round(dur * FPS)))
            fn = RENDERERS[name]
            for k in range(n_frames):
                p = k / max(1, n_frames - 1)
                fig, ax = setup_canvas()
                fn(ax, p)
                fade = 1.0
                if k < 7:
                    fade = k / 7.0
                elif k > n_frames - 7:
                    fade = (n_frames - 1 - k) / 7.0
                fig.canvas.draw()
                buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
                if fade < 0.999:
                    bg_rgb = np.array([11, 16, 24], dtype=np.float32)
                    buf = (bg_rgb + fade * (buf.astype(np.float32) - bg_rgb)).clip(0, 255).astype(np.uint8)
                proc.stdin.write(buf.tobytes())
                plt.close(fig)
            print(f"Rendered {name} ({n_frames} frames)", flush=True)

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with code {rc}")
    print(f"DONE: {OUT_MP4}", flush=True)


if __name__ == "__main__":
    main()
