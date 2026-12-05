"""Figure 4 (full-page version) - ResUNet++ layer by layer, in the style of
the full architecture figure of the DocVerify paper (one row per operation).

Four columns so that every font is >= 8 pt at the printed width (5.4 in):
  columns 1-3: encoder level k above decoder level k (vertical skips);
  column 4:    bottleneck on top, legend below;
  top band:    input above Enc 1, encoder title beside it;
  bottom band: output head below Dec 1, output map beside it, decoder title.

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

FIGW = 5.4
G = 0.08                         # gap between columns (in)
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


def arrow(ax, p, q, color=C_EDGE, ls="-", lw=0.8):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=7))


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

    # ---- top band: input + encoder title --------------------------------
    y0 = 7.0
    hin = 0.40
    iobox(ax, X[0], y0, hin, "Input: 256$^2$$\\times$26")
    ax.text((X[1] + X[3] + W) / 2, y0 - hin / 2,
            "ENCODER (residual blocks with squeeze-and-excitation)",
            ha="center", va="center", fontsize=FS_H, fontweight="bold", color="#1F4E79")
    top = y0 - hin - 0.16
    arrow(ax, (X[0] + W / 2, y0 - hin), (X[0] + W / 2, top))

    # ---- encoder (columns 1-3) and bottleneck (column 4) -----------------
    enc = [(64, 26, "256$^2$"), (128, 64, "128$^2$"), (256, 128, "64$^2$")]
    ebot = []
    for i, (c, cin, s) in enumerate(enc):
        rows = res_rows(c, cin) + [("MaxPool 2$\\times$2", C_POOL)]
        ebot.append(stack(ax, X[i], top, f"Encoder {i + 1}: {s}$\\times${c}",
                          rows, C_ENC, T_ENC))
    bn = ([("ResBlock+SE 512", None)] +
          [(f"ASPP: Conv 3$\\times$3, r={r}", None) for r in (1, 6, 12, 18)] +
          [("ASPP: GAP, 1$\\times$1, $\\uparrow$", None), ("Concat (2560 ch)", None),
           ("Conv 1$\\times$1, GN, ReLU", None), ("ResBlock+SE 512", None)])
    bbot = stack(ax, X[3], top, "Bottleneck: 32$^2$$\\times$512", bn, C_BN, T_BN)
    ymid = top - TH - 0.5 * RH
    for i in range(3):                                    # pooled output -> next level
        arrow(ax, (X[i] + W, ymid), (X[i + 1], ymid))

    # ---- decoder (columns 1-3) -------------------------------------------
    dtop = min(ebot + [bbot]) - 0.34
    dbot = {}
    for k, c, cg, e in ((3, 256, 512, "e3"), (2, 128, 256, "e2"), (1, 64, 128, "e1")):
        s = {3: "64$^2$", 2: "128$^2$", 1: "256$^2$"}[k]
        rows = ([("Upsample $\\times$2 (bilinear)", C_POOL),
                 (f"AG: 1$\\times$1 on $g$, $x$ ({c // 2})", C_ATT),
                 ("AG: ReLU, 1$\\times$1, sigmoid", C_ATT),
                 (f"AG: {e} $\\times$ $\\alpha$", C_ATT),
                 (f"Concat ({cg + c} ch)", None)] +
                res_rows(c, cg + c) + [("Dropout2d 0.077", None)])
        dbot[k] = stack(ax, X[k - 1], dtop, f"Decoder {k}: {s}$\\times${c}", rows,
                        C_DEC, T_DEC)
        xs = X[k - 1] + W / 2
        arrow(ax, (xs, ebot[k - 1]), (xs, dtop), color=C_SKIP, ls="--")
        ax.text(xs + 0.04, (ebot[k - 1] + dtop) / 2, f"skip {e}", ha="left",
                va="center", fontsize=FS_R, color=C_DIM)
    yd = dtop - TH - 0.5 * RH
    xb = X[3] + W / 2
    ax.plot([xb, xb], [bbot, yd], color=C_EDGE, lw=0.8, zorder=1)
    arrow(ax, (xb, yd), (X[2] + W, yd))
    arrow(ax, (X[2], yd), (X[1] + W, yd))
    arrow(ax, (X[1], yd), (X[0] + W, yd))

    # ---- legend (column 4, beside the decoder) ---------------------------
    items = [(C_ENC, "Encoder"), (C_DEC, "Decoder"), (C_BN, "Bottleneck / ASPP"),
             (C_HEAD, "Output head"), (C_ATT, "SE / attention gate"),
             (C_POOL, "Pool / upsample"), ("skip", "Skip connection")]
    lh = 0.30 + 0.205 * len(items)
    ltop = yd - 0.30
    ax.add_patch(Rectangle((X[3], ltop - lh), W, lh, fc="white", ec=C_EDGE, lw=0.5))
    ax.text(X[3] + W / 2, ltop - 0.16, "Legend", ha="center", va="center",
            fontsize=FS_T, fontweight="bold")
    for j, (c, t) in enumerate(items):
        yy = ltop - 0.38 - j * 0.205
        if c == "skip":
            ax.plot([X[3] + 0.07, X[3] + 0.21], [yy, yy], color=C_SKIP, ls="--", lw=0.9)
        else:
            ax.add_patch(Rectangle((X[3] + 0.07, yy - 0.045), 0.14, 0.09, fc=c,
                                   ec="#888888", lw=0.4))
        ax.text(X[3] + 0.27, yy, t, va="center", fontsize=FS_R)

    # ---- bottom band: output head, output map, decoder title -------------
    obt = dbot[1] - 0.16
    arrow(ax, (X[0] + W / 2, dbot[1]), (X[0] + W / 2, obt))
    ob = stack(ax, X[0], obt, "Output head", [("Conv2D 1 (1$\\times$1)", None),
                                              ("linear (no activation)", None)],
               C_HEAD, T_HEAD)
    iobox(ax, X[1], obt, obt - ob, "HS: 256$^2$$\\times$1 (m)")
    arrow(ax, (X[0] + W, (obt + ob) / 2), (X[1], (obt + ob) / 2))
    ax.text((X[2] + X[3] + W) / 2, (obt + ob) / 2,
            "DECODER (bilinear upsampling,\nattention gates, residual blocks)",
            ha="center", va="center", fontsize=FS_H, fontweight="bold", color="#7E5109")

    ybot = ob
    ax.set_xlim(0, FIGW); ax.set_ylim(ybot, y0)
    fig.set_size_inches(FIGW, y0 - ybot)
    fig.savefig(OUT / "fig04_architecture_full.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig04_architecture_full.png", dpi=220, bbox_inches="tight",
                pad_inches=0.01)
    print("saved", OUT / "fig04_architecture_full.pdf", "height", round(y0 - ybot, 2), "in")


if __name__ == "__main__":
    main()
