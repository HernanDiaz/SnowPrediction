"""Figure 4 (full-page version) - ResUNet++ layer by layer, in the style of
the full architecture figure of the DocVerify paper (one row per operation).

Layers from models/resunet.py with features [64,128,256,512], 26 input
channels, GroupNorm (8 groups), SE reduction 4 (hidden max(C/4,4)),
ASPP rates 1/6/12/18 + global-average branch, attention gates with
inter_ch = C_skip/2, decoder Dropout2d 0.077, 1x1 linear head.

  python paper_entre_cuencas/figscripts/fig04_architecture_full.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "figures"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

C_ENC, T_ENC = "#D6EAF8", "#C5D9E8"
C_DEC, T_DEC = "#FDEBD0", "#F0C9A0"
C_BN, T_BN = "#D5F5E3", "#C9E8C5"
C_HEAD, T_HEAD = "#FADBD8", "#E8C5C5"
C_POOL, C_IO, C_ATT = "#EAECEE", "#F2F3F4", "#FEF5E7"
C_EDGE, C_SKIP, C_DIM = "#2C3E50", "#7F8C8D", "#555555"

W = 0.97          # block width (in)
RH = 0.148        # row height (in)
TH = 0.17         # title bar height (in)
FS_T, FS_R, FS_D, FS_H = 6.2, 5.6, 5.2, 7.5
X = [0.04 + i * (W + 0.105) for i in range(5)]   # block left edges


def stack(ax, x, ytop, title, rows, fill, tfill):
    """Title bar + one row per operation; rows = [(text, colour or None)]."""
    ax.add_patch(Rectangle((x, ytop - TH), W, TH, fc=tfill, ec=C_EDGE, lw=0.5, zorder=2))
    ax.text(x + W / 2, ytop - TH / 2, title, ha="center", va="center",
            fontsize=FS_T, fontweight="bold", zorder=3)
    y = ytop - TH
    for txt, col in rows:
        ax.add_patch(Rectangle((x, y - RH), W, RH, fc=col or fill, ec=C_EDGE,
                               lw=0.4, zorder=2))
        ax.text(x + W / 2, y - RH / 2, txt, ha="center", va="center",
                fontsize=FS_R, zorder=3)
        y -= RH
    return y


def arrow(ax, p, q, color=C_EDGE, ls="-", lw=0.7):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=6))


def res_rows(c, cin):
    se = max(c // 4, 4)
    sc = "+ shortcut (1$\\times$1, GN)" if cin != c else "+ identity shortcut"
    return [(f"Conv2D {c} (3$\\times$3)", None), ("GroupNorm + ReLU", None),
            (f"Conv2D {c} (3$\\times$3)", None), ("GroupNorm", None),
            (f"SE: GAP $\\rightarrow$ FC {se}, ReLU", C_ATT),
            (f"FC {c}, sigmoid, $\\times$", C_ATT), (sc, None), ("ReLU", None)]


def main():
    fig = plt.figure(figsize=(5.4, 4.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 5.4); ax.set_ylim(0.5, 5.0); ax.axis("off")

    top = 4.78
    ax.text(2.0, top + 0.12, "ENCODER (residual blocks with squeeze-and-excitation)",
            ha="center", fontsize=FS_H, fontweight="bold", color="#1F4E79")

    # input
    ax.add_patch(Rectangle((X[0], top - 0.42), W, 0.34, fc=C_IO, ec=C_EDGE, lw=0.5))
    ax.text(X[0] + W / 2, top - 0.25, "Input\n256$^2$ $\\times$ 26 channels",
            ha="center", va="center", fontsize=FS_T, fontweight="bold")

    # encoder
    enc = [(64, 26, "256$^2$"), (128, 64, "128$^2$"), (256, 128, "64$^2$")]
    ebot = []
    for i, (c, cin, s) in enumerate(enc):
        rows = res_rows(c, cin) + [("MaxPool 2$\\times$2", C_POOL)]
        ebot.append(stack(ax, X[i + 1], top, f"Encoder {i + 1}  ({s}$\\times${c})",
                          rows, C_ENC, T_ENC))
    ymid = top - TH - 0.5 * RH
    arrow(ax, (X[0] + W, top - 0.25), (X[1], top - 0.25))
    for i in range(1, 4):
        arrow(ax, (X[i] + W, ymid), (X[i + 1], ymid))
    for i, lab in zip(range(1, 4), ["128$^2$$\\times$64", "64$^2$$\\times$128",
                                    "32$^2$$\\times$256"]):
        ax.text(X[i] + W + 0.052, ymid + 0.05, lab, ha="center", va="bottom",
                fontsize=FS_D - 0.6, color=C_DIM, rotation=90)

    # bottleneck
    bn = ([("ResBlock+SE 512", None)] +
          [(f"ASPP: Conv 3$\\times$3, r={r}", None) for r in (1, 6, 12, 18)] +
          [("ASPP: GAP, 1$\\times$1, $\\uparrow$", None), ("Concat (2560 ch)", None),
           ("Conv 1$\\times$1 512, GN, ReLU", None), ("ResBlock+SE 512", None)])
    bbot = stack(ax, X[4], top, "Bottleneck  (32$^2$$\\times$512)", bn, C_BN, T_BN)

    # decoder
    dtop = 2.80
    ax.text(2.6, dtop + 0.07, "DECODER (bilinear upsampling, attention gates, residual blocks)",
            ha="center", fontsize=FS_H, fontweight="bold", color="#7E5109",
            zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
    dec = [(3, 256, 512, "64$^2$", "e3"), (2, 128, 256, "128$^2$", "e2"),
           (1, 64, 128, "256$^2$", "e1")]
    dbot = {}
    for k, c, cg, s, e in dec:
        col = k                      # Dec3 under Enc3, ...
        rows = ([("Upsample $\\times$2 (bilinear)", C_POOL),
                 (f"AG: 1$\\times$1 on $g$, $x$ ({c // 2})", C_ATT),
                 ("AG: ReLU, 1$\\times$1, sigmoid", C_ATT),
                 (f"AG: {e} $\\times$ $\\alpha$", C_ATT),
                 (f"Concat ({cg + c} ch)", None)] +
                res_rows(c, cg + c) + [("Dropout2d 0.077", None)])
        dbot[k] = stack(ax, X[col], dtop, f"Decoder {k}  ({s}$\\times${c})", rows,
                        C_DEC, T_DEC)
    # output head
    ob = stack(ax, X[0], dtop, "Output head", [("Conv2D 1 (1$\\times$1)", None),
                                               ("linear (no activation)", None)],
               C_HEAD, T_HEAD)
    ax.add_patch(Rectangle((X[0], ob - 0.42), W, 0.32, fc=C_IO, ec=C_EDGE, lw=0.5))
    ax.text(X[0] + W / 2, ob - 0.26, "HS 256$^2$ (m)", ha="center", va="center",
            fontsize=FS_T, fontweight="bold")
    arrow(ax, (X[0] + W / 2, ob), (X[0] + W / 2, ob - 0.10))

    yd = dtop - TH - 0.5 * RH
    # bottleneck -> decoder 3
    xb = X[4] + W / 2
    ax.plot([xb, xb], [bbot, yd], color=C_EDGE, lw=0.7)
    arrow(ax, (xb, yd), (X[3] + W, yd))
    for k in (3, 2):
        arrow(ax, (X[k], yd), (X[k - 1] + W, yd))
    arrow(ax, (X[1], yd), (X[0] + W, yd))
    # skip connections
    for i, e in zip(range(1, 4), ["e1", "e2", "e3"]):
        xs = X[i] + W / 2
        arrow(ax, (xs, ebot[i - 1]), (xs, dtop), color=C_SKIP, ls="--")
        ax.text(xs + 0.03, ebot[i - 1] - 0.09, f"skip {e}", ha="left",
                va="center", fontsize=FS_D, color=C_DIM)

    # legend
    lx, ly = X[4], 1.95
    ax.add_patch(Rectangle((lx, ly - 0.86), W, 0.96, fc="white", ec=C_EDGE, lw=0.5))
    ax.text(lx + W / 2, ly - 0.0, "Legend", ha="center", va="center",
            fontsize=FS_T, fontweight="bold")
    items = [(C_ENC, "Encoder"), (C_DEC, "Decoder"), (C_BN, "Bottleneck / ASPP"),
             (C_HEAD, "Output head"), (C_ATT, "SE / attention gate"),
             (C_POOL, "Pool / upsample"), ("skip", "Skip connection")]
    for j, (c, t) in enumerate(items):
        yy = ly - 0.13 - j * 0.105
        if c == "skip":
            ax.plot([lx + 0.05, lx + 0.15], [yy, yy], color=C_SKIP, ls="--", lw=0.8)
        else:
            ax.add_patch(Rectangle((lx + 0.05, yy - 0.025), 0.10, 0.05, fc=c,
                                   ec="#888888", lw=0.4))
        ax.text(lx + 0.19, yy, t, va="center", fontsize=FS_D)

    fig.savefig(OUT / "fig04_architecture_full.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig04_architecture_full.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT / "fig04_architecture_full.pdf")


if __name__ == "__main__":
    main()
