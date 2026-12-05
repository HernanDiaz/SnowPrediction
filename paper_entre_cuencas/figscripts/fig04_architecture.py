"""Figure 4 - ResUNet++ architecture (models/resunet.py, features 64-512,
26 input channels, GroupNorm 8 groups, decoder dropout 0.077).

(a) Overview: Enc1-3 (residual block + SE, max pooling), ASPP bottleneck,
    Dec3-1 (bilinear x2 upsampling, attention gate on the skip, concatenation,
    residual block), 1x1 output head without activation.
(b) Residual block with squeeze-and-excitation (ResidualBlock + SEBlock).
(c) ASPP (ASPPModule: dilations 1, 6, 12, 18 + global-average branch).
(d) Attention gate (AttentionGate, Oktay et al. 2018).

Drawn at the printed width (5.4 in) so font sizes are the on-page sizes.
  python paper_entre_cuencas/figscripts/fig04_architecture.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

C_ENC, C_DEC, C_BN, C_HEAD = "#D6EAF8", "#FDEBD0", "#D5F5E3", "#FADBD8"
C_IO, C_OP, C_EDGE, C_SKIP = "#F2F3F4", "#FFFFFF", "#2C3E50", "#7F8C8D"
FS, FS_S = 8.0, 7.0


def box(ax, x, y, w, h, text, fc, fs=FS, bold_first=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=C_EDGE, lw=0.6, zorder=2))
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


def arr(ax, p, q, color=C_EDGE, ls="-", lw=0.8):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=7))


def line(ax, pts, color=C_EDGE, ls="-", lw=0.8):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, ls=ls, lw=lw, zorder=1)


def overview(ax):
    W, H = 1.45, 0.78
    xs = [0.8, 2.6, 4.4, 6.2, 8.0]
    ye, yd = 1.9, 0.0
    box(ax, xs[0], ye, W, H * 0.75, "Input\n256$^2$ $\\times$ 26", C_IO)
    enc = [("Enc 1", "64", "256$^2$"), ("Enc 2", "128", "128$^2$"),
           ("Enc 3", "256", "64$^2$")]
    for i, (t, c, s) in enumerate(enc):
        box(ax, xs[i + 1], ye, W, H, f"{t}\nResBlock+SE\n{c} $\\times$ {s}", C_ENC)
    box(ax, xs[4], ye, W, H, "Bottleneck\nRes+ASPP+Res\n512 $\\times$ 32$^2$", C_BN)
    for i in range(4):
        x0, x1 = xs[i] + W / 2, xs[i + 1] - W / 2
        arr(ax, (x0, ye), (x1, ye))
        if i >= 1:
            ax.text((x0 + x1) / 2, ye + 0.08, "pool", ha="center", va="bottom",
                    fontsize=FS_S, color="#555555")
    dec = [("Dec 3", "256", "64$^2$", 3), ("Dec 2", "128", "128$^2$", 2),
           ("Dec 1", "64", "256$^2$", 1)]
    for t, c, s, k in dec:
        box(ax, xs[k], yd, W, H, f"{t}\n$\\uparrow$2 + AG, Res\n{c} $\\times$ {s}", C_DEC)
        # skip connection with attention gate
        arr(ax, (xs[k], ye - H / 2), (xs[k], yd + H / 2), color=C_SKIP, ls="--")
        ax.text(xs[k] + 0.06, (ye + yd) / 2, "skip\n(AG)", ha="left",
                va="center", fontsize=FS_S, color="#555555")
    line(ax, [(xs[4], ye - H / 2), (xs[4], yd)])
    arr(ax, (xs[4], yd), (xs[3] + W / 2, yd))
    arr(ax, (xs[3] - W / 2, yd), (xs[2] + W / 2, yd))
    arr(ax, (xs[2] - W / 2, yd), (xs[1] + W / 2, yd))
    box(ax, xs[0], yd, W, H, "Output\nconv 1$\\times$1, linear\nHS 256$^2$ (m)", C_HEAD)
    arr(ax, (xs[1] - W / 2, yd), (xs[0] + W / 2, yd))
    ax.set_xlim(0, 8.85); ax.set_ylim(-0.5, 2.4)
    ax.set_title("(a) Overview", fontsize=FS, loc="left")


def vchain(ax, x, ys, labels, fc, w=1.55, h=0.34):
    for y, t in zip(ys, labels):
        box(ax, x, y, w, h, t, fc, fs=FS_S, bold_first=False)
    for a, b in zip(ys[:-1], ys[1:]):
        arr(ax, (x, a - h / 2), (x, b + h / 2))


def resblock(ax):
    x, h = 1.0, 0.34
    ys = [3.6, 3.0, 2.4, 1.8, 1.2, 0.6, 0.0]
    vchain(ax, x, ys, ["input", "conv 3$\\times$3, GN, ReLU", "conv 3$\\times$3, GN",
                       "SE: GAP, FC/4, ReLU,\nFC, sigmoid, $\\times$", "+",
                       "ReLU", "dropout (decoder)"], C_ENC)
    # shortcut
    line(ax, [(x + 0.775, 3.6), (1.95, 3.6), (1.95, 1.2)], color=C_SKIP, ls="--")
    arr(ax, (1.95, 1.2), (x + 0.775, 1.2), color=C_SKIP, ls="--")
    ax.text(1.98, 2.4, "shortcut\n(1$\\times$1 conv, GN\nif channels\nchange)",
            ha="left", va="center", fontsize=FS_S - 0.5, color="#555555")
    ax.set_xlim(0.1, 2.9); ax.set_ylim(-0.3, 3.9)
    ax.set_title("(b) Residual block + SE", fontsize=FS, loc="left")


def aspp(ax):
    h, w = 0.34, 0.62
    box(ax, 1.5, 3.6, 1.2, h, "input (512)", C_BN, fs=FS_S, bold_first=False)
    xs = [0.3, 0.95, 1.6, 2.25, 2.9]
    lab = ["3$\\times$3\nr=1", "3$\\times$3\nr=6", "3$\\times$3\nr=12",
           "3$\\times$3\nr=18", "GAP\n1$\\times$1, $\\uparrow$"]
    for xx, t in zip(xs, lab):
        box(ax, xx, 2.4, w, 0.62, t, C_BN, fs=FS_S - 0.5, bold_first=False)
        arr(ax, (1.5, 3.6 - h / 2), (xx, 2.4 + 0.31))
        arr(ax, (xx, 2.4 - 0.31), (1.6, 1.2 + h / 2))
    box(ax, 1.6, 1.2, 1.5, h, "concat", C_BN, fs=FS_S, bold_first=False)
    box(ax, 1.6, 0.6, 1.85, h, "conv 1$\\times$1, GN, ReLU", C_BN, fs=FS_S, bold_first=False)
    arr(ax, (1.6, 1.2 - h / 2), (1.6, 0.6 + h / 2))
    ax.text(1.6, 0.05, "3$\\times$3 convs: GN, ReLU", ha="center", fontsize=FS_S - 0.5,
            color="#555555")
    ax.set_xlim(-0.1, 3.3); ax.set_ylim(-0.3, 3.9)
    ax.set_title("(c) ASPP", fontsize=FS, loc="left")


def attgate(ax):
    h = 0.34
    box(ax, 0.75, 3.6, 1.25, h, "decoder $g$", C_DEC, fs=FS_S, bold_first=False)
    box(ax, 2.35, 3.6, 1.25, h, "skip $x$", C_ENC, fs=FS_S, bold_first=False)
    box(ax, 0.75, 3.0, 1.25, h, "$\\uparrow$, conv 1$\\times$1", C_DEC, fs=FS_S, bold_first=False)
    box(ax, 2.35, 3.0, 1.25, h, "conv 1$\\times$1", C_ENC, fs=FS_S, bold_first=False)
    arr(ax, (0.75, 3.6 - h / 2), (0.75, 3.0 + h / 2))
    arr(ax, (2.35, 3.6 - h / 2), (2.35, 3.0 + h / 2))
    ys = [2.4, 1.8, 1.2]
    vchain(ax, 1.55, ys, ["+, ReLU", "conv 1$\\times$1, sigmoid", "$x \\times \\alpha$"],
           C_DEC, w=1.45)
    arr(ax, (0.75, 3.0 - h / 2), (1.45, 2.4 + h / 2))
    arr(ax, (2.35, 3.0 - h / 2), (1.65, 2.4 + h / 2))
    line(ax, [(2.35 + 0.625, 3.6), (3.1, 3.6), (3.1, 1.2)], color=C_SKIP, ls="--")
    arr(ax, (3.1, 1.2), (1.55 + 0.725, 1.2), color=C_SKIP, ls="--")
    ax.text(1.62, 1.5, "$\\alpha$", fontsize=FS_S, ha="left", va="center")
    ax.text(1.55, 0.55, "to concatenation\nwith $\\uparrow$2 $g$", ha="center",
            va="center", fontsize=FS_S - 0.5, color="#555555")
    arr(ax, (1.55, 1.2 - h / 2), (1.55, 0.78))
    ax.set_xlim(0.0, 3.3); ax.set_ylim(-0.3, 3.9)
    ax.set_title("(d) Attention gate", fontsize=FS, loc="left")


def main():
    fig = plt.figure(figsize=(5.4, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.45], hspace=0.12,
                          wspace=0.05, left=0.01, right=0.99, top=0.96, bottom=0.01)
    a = fig.add_subplot(gs[0, :])
    overview(a)
    for f, g in ((resblock, gs[1, 0]), (aspp, gs[1, 1]), (attgate, gs[1, 2])):
        ax = fig.add_subplot(g)
        f(ax)
    for ax in fig.axes:
        ax.axis("off")
        ax.title.set_visible(True)
    fig.savefig(OUT / "fig04_architecture.pdf", dpi=300)
    fig.savefig(OUT / "fig04_architecture.png", dpi=200)
    print("saved", OUT / "fig04_architecture.pdf")


if __name__ == "__main__":
    main()
