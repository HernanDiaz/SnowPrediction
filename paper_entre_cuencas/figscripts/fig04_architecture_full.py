"""Figure 4 (full-page version) - ResUNet++ layer by layer, in the style of
the full architecture figure of the DocVerify paper (one row per operation).

Four columns so that every font is >= 8 pt at the printed width (5.4 in):
  top row:    Encoder 1-3 and the bottleneck (Encoder 1 lowered under the input);
  bottom row: Decoder 1-3 one column to the right (Decoder 3 under the
              bottleneck); column 1 holds the output head, output map and legend.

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
C_EDGE, C_SKIP, C_DIM = "#2C3E50", "#5D6D7E", "#444444"

FIGW = 5.4
G = 0.17                         # gap between columns (in)
W = (FIGW - 3 * G) / 4           # block width (in)
RH = 0.19                        # row height (in)
TH = 0.21                        # title bar height (in)
FS_T, FS_R, FS_H = 8.5, 8.0, 9.0  # all text >= 8 pt
X = [i * (W + G) for i in range(4)]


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


def iobox(ax, x, ytop, h, text):
    ax.add_patch(Rectangle((x, ytop - h), W, h, fc=C_IO, ec=C_EDGE, lw=0.5, zorder=2))
    ax.text(x + W / 2, ytop - h / 2, text, ha="center", va="center",
            fontsize=FS_T, fontweight="bold", zorder=3)


def arrow(ax, p, q, color=C_EDGE, ls="-", lw=1.1):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=10))


def res_rows(c, cin):
    se = max(c // 4, 4)
    sc = "+ shortcut (1$\\times$1, GN)" if cin != c else "+ identity shortcut"
    return [(f"Conv2D {c} (3$\\times$3)", None), ("GroupNorm + ReLU", None),
            (f"Conv2D {c} (3$\\times$3)", None), ("GroupNorm", None),
            (f"SE: GAP, FC {se}, ReLU", C_ATT),
            (f"FC {c}, sigmoid, $\\times$", C_ATT), (sc, None), ("ReLU", None)]


def main():
    fig = plt.figure(figsize=(FIGW, 7.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    y0 = 7.0

    # ---- column 1 top: input, then Encoder 1 lowered under it ------------
    hin = 0.36
    iobox(ax, X[0], y0, hin, "Input: 256$^2$$\\times$26")
    t1 = y0 - hin - 0.14
    arrow(ax, (X[0] + W / 2, y0 - hin), (X[0] + W / 2, t1))

    # ---- encoder and bottleneck -----------------------------------------
    enc = [(64, 26, "256$^2$"), (128, 64, "128$^2$"), (256, 128, "64$^2$")]
    ebot, etop = [], [t1, y0, y0]
    for i, (c, cin, s) in enumerate(enc):
        rows = res_rows(c, cin) + [("MaxPool 2$\\times$2", C_POOL)]
        ebot.append(stack(ax, X[i], etop[i], f"Encoder {i + 1}: {s}$\\times${c}",
                          rows, C_ENC, T_ENC))
    bn = ([("ResBlock+SE 512", None)] +
          [(f"ASPP: Conv 3$\\times$3, r={r}", None) for r in (1, 6, 12, 18)] +
          [("ASPP: GAP, 1$\\times$1, $\\uparrow$", None), ("Concat (2560 ch)", None),
           ("Conv 1$\\times$1, GN, ReLU", None), ("ResBlock+SE 512", None)])
    bbot = stack(ax, X[3], y0, "Bottleneck: 32$^2$$\\times$512", bn, C_BN, T_BN)
    y1 = t1 - TH - 0.5 * RH                       # Enc 1 -> Enc 2 (enters its side)
    arrow(ax, (X[0] + W, y1), (X[1], y1))
    ym = y0 - TH - 0.5 * RH
    arrow(ax, (X[1] + W, ym), (X[2], ym))
    arrow(ax, (X[2] + W, ym), (X[3], ym))

    # ---- decoder, one column to the right (Dec k under Enc k+1) ----------
    dtop = min(ebot[1], ebot[2], bbot) - 0.36
    dbot = {}
    for k, c, cg, e in ((3, 256, 512, "e3"), (2, 128, 256, "e2"), (1, 64, 128, "e1")):
        s = {3: "64$^2$", 2: "128$^2$", 1: "256$^2$"}[k]
        rows = ([("Upsample $\\times$2 (bilinear)", C_POOL),
                 (f"AG: 1$\\times$1 on $g$, $x$ ({c // 2})", C_ATT),
                 ("AG: ReLU, 1$\\times$1, sigmoid", C_ATT),
                 (f"AG: {e} $\\times$ $\\alpha$", C_ATT),
                 (f"Concat ({cg + c} ch)", None)] +
                res_rows(c, cg + c) + [("Dropout2d 0.077", None)])
        dbot[k] = stack(ax, X[k], dtop, f"Decoder {k}: {s}$\\times${c}", rows,
                        C_DEC, T_DEC)
    # skip connections Enc k -> Dec k (one column to the right)
    yg = dtop + 0.13                               # lower part of the gap
    for k in (2, 3):
        xa = X[k - 1] + W / 2
        xb = X[k] + 0.28 * W
        ax.plot([xa, xa, xb], [ebot[k - 1], yg, yg], color=C_SKIP, ls="--", lw=1.0,
                zorder=1)
        arrow(ax, (xb, yg), (xb, dtop), color=C_SKIP, ls="--", lw=1.0)
        ax.text((xa + xb) / 2 + 0.05, yg + 0.025, f"skip e{k}", ha="center", va="bottom",
                fontsize=FS_R, color=C_DIM)
    # Enc 1 is lowered and reaches below the top of Dec 1: leave from its right
    # side at the height of the other skips and enter Dec 1 from the top
    xb1 = X[1] + 0.28 * W
    ax.plot([X[0] + W, xb1], [yg, yg], color=C_SKIP, ls="--", lw=1.0, zorder=1)
    arrow(ax, (xb1, yg), (xb1, dtop), color=C_SKIP, ls="--", lw=1.0)
    ax.text(X[0] + W + 0.03, yg + 0.025, "skip e1", ha="left", va="bottom",
            fontsize=FS_R, color=C_DIM)
    # bottleneck -> Decoder 3 (same column)
    xbn = X[3] + 0.72 * W
    arrow(ax, (xbn, bbot), (xbn, dtop))
    yd = dtop - TH - 0.5 * RH
    arrow(ax, (X[3], yd), (X[2] + W, yd))
    arrow(ax, (X[2], yd), (X[1] + W, yd))

    # ---- column 1 bottom: output head, output map, legend ----------------
    oht = ebot[0] - 0.22
    ob = stack(ax, X[0], oht, "Output head", [("Conv2D 1 (1$\\times$1)", None),
                                              ("linear (no activation)", None)],
               C_HEAD, T_HEAD)
    yo = oht - TH - 0.5 * RH
    arrow(ax, (X[1], yo), (X[0] + W, yo))           # Decoder 1 -> output head
    hs_top = ob - 0.10
    iobox(ax, X[0], hs_top, 0.36, "HS: 256$^2$$\\times$1 (m)")
    arrow(ax, (X[0] + W / 2, ob), (X[0] + W / 2, hs_top))
    items = [(C_ENC, "Encoder"), (C_DEC, "Decoder"), (C_BN, "Bottleneck / ASPP"),
             (C_HEAD, "Output head"), (C_ATT, "SE / attention gate"),
             (C_POOL, "Pool / upsample"), ("skip", "Skip connection")]
    step = 0.148
    lh = 0.26 + step * len(items)
    ltop = hs_top - 0.36 - 0.12
    ax.add_patch(Rectangle((X[0], ltop - lh), W, lh, fc="white", ec=C_EDGE, lw=0.5))
    ax.text(X[0] + W / 2, ltop - 0.14, "Legend", ha="center", va="center",
            fontsize=FS_T, fontweight="bold")
    for j, (c, t) in enumerate(items):
        yy = ltop - 0.33 - j * step
        if c in ("skip", "flow"):
            ax.plot([X[0] + 0.07, X[0] + 0.21], [yy, yy],
                    color=C_SKIP if c == "skip" else C_EDGE,
                    ls="--" if c == "skip" else "-", lw=0.9)
        else:
            ax.add_patch(Rectangle((X[0] + 0.07, yy - 0.045), 0.14, 0.09, fc=c,
                                   ec="#888888", lw=0.4))
        ax.text(X[0] + 0.27, yy, t, va="center", fontsize=FS_R)

    ybot = min(min(dbot.values()), ltop - lh)
    ax.set_xlim(0, FIGW); ax.set_ylim(ybot, y0)
    fig.set_size_inches(FIGW, y0 - ybot)
    fig.savefig(OUT / "fig04_architecture_full.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig04_architecture_full.png", dpi=220, bbox_inches="tight",
                pad_inches=0.01)
    print("saved", OUT / "fig04_architecture_full.pdf", "height", round(y0 - ybot, 2), "in",
          "| legend bottom", round(ltop - lh, 2), "decoder bottom", round(min(dbot.values()), 2))


if __name__ == "__main__":
    main()
