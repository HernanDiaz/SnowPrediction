"""
ResUNet++ architecture diagram (compact, publication-ready).

Reproduces the visual style of the MAPunet `architecture_svg_compact.py`
(pastel encoder/decoder/bottleneck boxes with title bars, pool boxes, dashed
skip connections and a bottom legend) but rendered with matplotlib so it exports
straight to PDF for the LaTeX manuscript.

Architecture (from models/resunet.py, features=[64,128,256,512], 26 input ch):
  Input 256x256x26
  Enc1 ResBlock+SE 64   (256) -> MaxPool
  Enc2 ResBlock+SE 128  (128) -> MaxPool
  Enc3 ResBlock+SE 256  (64)  -> MaxPool
  ASPP bottleneck 512   (32)  [ResBlock + ASPP r=1,6,12,18 + ResBlock]
  Dec3 up + AttGate(e3) -> 256 (64)
  Dec2 up + AttGate(e2) -> 128 (128)
  Dec1 up + AttGate(e1) -> 64  (256)
  Output head Conv 1x1 (linear) -> HS 256x256x1

Panels (b)-(d) detail the residual block with SE, the ASPP module and the attention gate
(models/resunet.py). Drawn at the printed width (5.4 in).

Output: paper_entre_cuencas/figures/fig04_architecture.pdf (+ .png)
"""

from pathlib import Path
import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── palette (same as the MAPunet SVG) ──────────────────────────────────────
C_ENC, T_ENC = "#D6EAF8", "#C5D9E8"
C_DEC, T_DEC = "#FDEBD0", "#F0C9A0"
C_BN,  T_BN  = "#D5F5E3", "#C9E8C5"
C_HEAD, T_HEAD = "#FADBD8", "#E8C5C5"
C_POOL = "#EAECEE"
C_IO   = "#F2F3F4"
C_EDGE = "#2C3E50"
C_SKIP = "#7F8C8D"
C_ARR  = "#2C3E50"
C_DIM  = "#555555"

# ── geometry (points) ──────────────────────────────────────────────────────
BW, TH, LH, POOL = 66, 15, 14, 12
BODY = 2 * LH
BH = TH + BODY            # 43
STEP = BW + 20            # column pitch
ROWGAP = 40

FS_T, FS_B, FS_P, FS_H, FS_LEG = 7.0, 6.3, 5.8, 8.5, 6.0

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def box(ax, left, top, title, ops, out, fill, tfill, pool=None):
    """Draw a compact block anchored at its TOP-left; return bottom y."""
    def rect(x, y_top, h, fc):
        ax.add_patch(Rectangle((x, y_top - h), BW, h, facecolor=fc,
                               edgecolor=C_EDGE, linewidth=0.6, zorder=2))
    rect(left, top, TH, tfill)
    ax.text(left + BW / 2, top - TH / 2, title, ha="center", va="center",
            fontsize=FS_T, fontweight="bold", zorder=3)
    rect(left, top - TH, LH, fill)
    ax.text(left + BW / 2, top - TH - LH / 2, ops, ha="center", va="center",
            fontsize=FS_B, zorder=3)
    rect(left, top - TH - LH, LH, fill)
    ax.text(left + BW / 2, top - TH - 1.5 * LH, out, ha="center", va="center",
            fontsize=FS_B, zorder=3)
    bottom = top - BH
    if pool:
        rect(left, bottom, POOL, C_POOL)
        ax.text(left + BW / 2, bottom - POOL / 2, pool, ha="center",
                va="center", fontsize=FS_P, zorder=3)
        bottom -= POOL
    return bottom


def arrow(ax, x1, y1, x2, y2, color=C_ARR, lw=0.9, dashed=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                shrinkA=0, shrinkB=0,
                                linestyle="--" if dashed else "-",
                                mutation_scale=8), zorder=1)


def elbow(ax, pts, color=C_ARR, lw=0.9):
    for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:-1] + [pts[-1]]):
        pass  # placeholder (unused)



# detail panels
FS, FS_S, FS_PANEL = 7.0, 6.6, 8.0
C_OP = "#FFFFFF"
def sbox(ax, x, y, w, h, text, fc, fs=FS, bold_first=True):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=C_EDGE, lw=0.6, zorder=2))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        n = len(lines)
        for i, ln in enumerate(lines):
            yy = y + (n - 1) / 2 * 0.30 * h / 1.0 * (1 / max(n - 1, 1)) * (n - 1) - i * 0.30 * h
            ax.text(x, y + ((n - 1) / 2 - i) * h / (n + 0.4), ln, ha="center",
                    va="center", fontsize=fs, zorder=3,
                    fontweight="bold" if i == 0 else "normal")
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3)


def sarr(ax, p, q, color=C_EDGE, ls="-", lw=0.8):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=7))


def sline(ax, pts, color=C_EDGE, ls="-", lw=0.8):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, ls=ls, lw=lw, zorder=1)


def draw_overview(ax):

    # column left-x positions
    cx = [i * STEP for i in range(5)]   # c0..c4
    enc_top = 0.0
    dec_top = enc_top - (BH + POOL) - ROWGAP

    enc_cy = enc_top - BH / 2
    dec_cy = dec_top - BH / 2

    # ── Input box (c0, encoder row) ────────────────────────────────────────
    io_h = 18
    io_top = enc_cy + io_h / 2
    ax.add_patch(Rectangle((cx[0], io_top - io_h), BW, io_h, facecolor=C_IO,
                           edgecolor=C_EDGE, linewidth=0.6, zorder=2))
    ax.text(cx[0] + BW / 2, enc_cy, "Input\n256\u00d7256\u00d726",
            ha="center", va="center", fontsize=FS_B, zorder=3)

    # ── Encoder blocks (c1..c3) ────────────────────────────────────────────
    enc_bottoms = {}
    enc_specs = [
        (1, "Enc 1", "ResBlock+SE 64", "256\u00b2\u00d764", "MaxPool 2\u00d72"),
        (2, "Enc 2", "ResBlock+SE 128", "128\u00b2\u00d7128", "MaxPool 2\u00d72"),
        (3, "Enc 3", "ResBlock+SE 256", "64\u00b2\u00d7256", "MaxPool 2\u00d72"),
    ]
    for c, title, ops, out, pool in enc_specs:
        enc_bottoms[c] = box(ax, cx[c], enc_top, title, ops, out,
                             C_ENC, T_ENC, pool=pool)

    # ── ASPP bottleneck (c4) ───────────────────────────────────────────────
    bn_bottom = box(ax, cx[4], enc_top, "ASPP",
                    "ResBlk+ASPP 512", "32\u00b2\u00d7512", C_BN, T_BN)

    # ── Decoder blocks (c3..c1) ────────────────────────────────────────────
    dec_specs = [
        (3, "Dec 3", "\u2191 + AG(e3) 256", "64\u00b2\u00d7256"),
        (2, "Dec 2", "\u2191 + AG(e2) 128", "128\u00b2\u00d7128"),
        (1, "Dec 1", "\u2191 + AG(e1) 64", "256\u00b2\u00d764"),
    ]
    for c, title, ops, out in dec_specs:
        box(ax, cx[c], dec_top, title, ops, out, C_DEC, T_DEC)

    # ── Output head (c0, decoder row) ──────────────────────────────────────
    box(ax, cx[0], dec_top, "Output", "Conv 1\u00d71 (lin.)",
        "HS 256\u00b2\u00d71", C_HEAD, T_HEAD)

    # ── arrows: input -> enc1 -> enc2 -> enc3 -> aspp ──────────────────────
    arrow(ax, cx[0] + BW, enc_cy, cx[1], enc_cy)
    arrow(ax, cx[1] + BW, enc_cy, cx[2], enc_cy)
    arrow(ax, cx[2] + BW, enc_cy, cx[3], enc_cy)
    arrow(ax, cx[3] + BW, enc_cy, cx[4], enc_cy)

    # ── decoder arrows: dec3 -> dec2 -> dec1 -> head (right to left) ────────
    arrow(ax, cx[3], dec_cy, cx[2] + BW, dec_cy)
    arrow(ax, cx[2], dec_cy, cx[1] + BW, dec_cy)
    arrow(ax, cx[1], dec_cy, cx[0] + BW, dec_cy)

    # ── ASPP -> Dec3 elbow (down then into right edge of dec3) ──────────────
    xa = cx[4] + BW / 2
    ax.plot([xa, xa, cx[3] + BW + 6],
            [bn_bottom, dec_cy, dec_cy], color=C_ARR, lw=0.9, zorder=1)
    arrow(ax, cx[3] + BW + 6, dec_cy, cx[3] + BW, dec_cy)

    # ── skip connections enc -> dec with attention gate (dashed) ───────────
    for c, lbl in [(1, "e1"), (2, "e2"), (3, "e3")]:
        sx = cx[c] + BW / 2
        arrow(ax, sx, enc_bottoms[c], sx, dec_top, color=C_SKIP, lw=0.9,
              dashed=True)
        ax.text(sx + 5, (enc_bottoms[c] + dec_top) / 2,
                f"AG\u00b7{lbl}", ha="left", va="center",
                fontsize=5.4, color=C_DIM, zorder=3)

    # ── section labels ─────────────────────────────────────────────────────

    # ── legend ─────────────────────────────────────────────────────────────
    leg = [(C_ENC, "Encoder"), (C_DEC, "Decoder"),
           (C_BN, "ASPP bottleneck"), (C_HEAD, "Output head"),
           (C_POOL, "MaxPool"), ("skip", "Skip + att. gate")]
    x0 = cx[0]
    total_w = cx[4] + BW - cx[0]
    slot = total_w / len(leg)
    ly = dec_top - BH - 16
    for k, (c, lbl) in enumerate(leg):
        lx = x0 + k * slot
        if c == "skip":
            ax.plot([lx, lx + 9], [ly, ly], color=C_SKIP, lw=1.0, ls="--")
        else:
            ax.add_patch(Rectangle((lx, ly - 4), 9, 8, facecolor=c,
                                   edgecolor="#888888", linewidth=0.4))
        ax.text(lx + 12, ly, lbl, ha="left", va="center", fontsize=FS_LEG,
                color="#333333")

    ax.set_xlim(cx[0] - 8, cx[4] + BW + 8)
    ax.set_ylim(ly - 12, enc_top + 6)
    ax.set_aspect("equal")
    ax.set_title("(a) Overview", fontsize=FS_PANEL, loc="left")


def vchain(ax, x, ys, labels, fc, w=1.55, h=0.34):
    for y, t in zip(ys, labels):
        sbox(ax, x, y, w, h, t, fc, fs=FS_S, bold_first=False)
    for a, b in zip(ys[:-1], ys[1:]):
        sarr(ax, (x, a - h / 2), (x, b + h / 2))


def resblock(ax):
    x, h = 1.0, 0.34
    ys = [3.6, 3.0, 2.4, 1.8, 1.2, 0.6, 0.0]
    vchain(ax, x, ys, ["input", "conv 3$\\times$3, GN, ReLU", "conv 3$\\times$3, GN",
                       "SE: GAP, FC/4, ReLU,\nFC, sigmoid, $\\times$", "+",
                       "ReLU", "dropout (decoder)"], C_ENC)
    # shortcut
    sline(ax, [(x + 0.775, 3.6), (1.95, 3.6), (1.95, 1.2)], color=C_SKIP, ls="--")
    sarr(ax, (1.95, 1.2), (x + 0.775, 1.2), color=C_SKIP, ls="--")
    ax.text(1.98, 2.4, "shortcut\n(1$\\times$1 conv, GN\nif channels\nchange)",
            ha="left", va="center", fontsize=FS_S - 0.5, color="#555555")
    ax.set_xlim(0.1, 2.9); ax.set_ylim(-0.3, 3.9)
    ax.set_title("(b) Residual block + SE", fontsize=FS_PANEL, loc="left")


def aspp(ax):
    h, w = 0.34, 0.62
    sbox(ax, 1.5, 3.6, 1.2, h, "input (512)", C_BN, fs=FS_S, bold_first=False)
    xs = [0.3, 0.95, 1.6, 2.25, 2.9]
    lab = ["3$\\times$3\nr=1", "3$\\times$3\nr=6", "3$\\times$3\nr=12",
           "3$\\times$3\nr=18", "GAP\n1$\\times$1, $\\uparrow$"]
    for xx, t in zip(xs, lab):
        sbox(ax, xx, 2.4, w, 0.62, t, C_BN, fs=FS_S - 0.5, bold_first=False)
        sarr(ax, (1.5, 3.6 - h / 2), (xx, 2.4 + 0.31))
        sarr(ax, (xx, 2.4 - 0.31), (1.6, 1.2 + h / 2))
    sbox(ax, 1.6, 1.2, 1.5, h, "concat", C_BN, fs=FS_S, bold_first=False)
    sbox(ax, 1.6, 0.6, 1.85, h, "conv 1$\\times$1, GN, ReLU", C_BN, fs=FS_S, bold_first=False)
    sarr(ax, (1.6, 1.2 - h / 2), (1.6, 0.6 + h / 2))
    ax.text(1.6, 0.05, "3$\\times$3 convs: GN, ReLU", ha="center", fontsize=FS_S - 0.5,
            color="#555555")
    ax.set_xlim(-0.1, 3.3); ax.set_ylim(-0.3, 3.9)
    ax.set_title("(c) ASPP", fontsize=FS_PANEL, loc="left")


def attgate(ax):
    h = 0.34
    sbox(ax, 0.75, 3.6, 1.25, h, "decoder $g$", C_DEC, fs=FS_S, bold_first=False)
    sbox(ax, 2.35, 3.6, 1.25, h, "skip $x$", C_ENC, fs=FS_S, bold_first=False)
    sbox(ax, 0.75, 3.0, 1.25, h, "$\\uparrow$, conv 1$\\times$1", C_DEC, fs=FS_S, bold_first=False)
    sbox(ax, 2.35, 3.0, 1.25, h, "conv 1$\\times$1", C_ENC, fs=FS_S, bold_first=False)
    sarr(ax, (0.75, 3.6 - h / 2), (0.75, 3.0 + h / 2))
    sarr(ax, (2.35, 3.6 - h / 2), (2.35, 3.0 + h / 2))
    ys = [2.4, 1.8, 1.2]
    vchain(ax, 1.55, ys, ["+, ReLU", "conv 1$\\times$1, sigmoid", "$x \\times \\alpha$"],
           C_DEC, w=1.45)
    sarr(ax, (0.75, 3.0 - h / 2), (1.45, 2.4 + h / 2))
    sarr(ax, (2.35, 3.0 - h / 2), (1.65, 2.4 + h / 2))
    sline(ax, [(2.35 + 0.625, 3.6), (3.1, 3.6), (3.1, 1.2)], color=C_SKIP, ls="--")
    sarr(ax, (3.1, 1.2), (1.55 + 0.725, 1.2), color=C_SKIP, ls="--")
    ax.text(1.62, 1.5, "$\\alpha$", fontsize=FS_S, ha="left", va="center")
    ax.text(1.55, 0.55, "to concatenation\nwith $\\uparrow$2 $g$", ha="center",
            va="center", fontsize=FS_S - 0.5, color="#555555")
    sarr(ax, (1.55, 1.2 - h / 2), (1.55, 0.78))
    ax.set_xlim(0.0, 3.3); ax.set_ylim(-0.3, 3.9)
    ax.set_title("(d) Attention gate", fontsize=FS_PANEL, loc="left")


def main():
    fig = plt.figure(figsize=(5.4, 5.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.45], hspace=0.10,
                          wspace=0.05, left=0.01, right=0.99, top=0.96, bottom=0.01)
    a = fig.add_subplot(gs[0, :])
    draw_overview(a)
    for f, g in ((resblock, gs[1, 0]), (aspp, gs[1, 1]), (attgate, gs[1, 2])):
        f(fig.add_subplot(g))
    for ax in fig.axes:
        ax.axis("off")
    fig.savefig(OUT_DIR / "fig04_architecture.pdf", dpi=300)
    fig.savefig(OUT_DIR / "fig04_architecture.png", dpi=200)
    print("Saved:", OUT_DIR / "fig04_architecture.pdf")


if __name__ == "__main__":
    main()
