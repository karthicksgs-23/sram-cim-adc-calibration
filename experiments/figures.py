"""Figures (PNG, 300 dpi) from the CSV files in results/.
Run: python experiments/figures.py   -> results/figures/*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "figures")
os.makedirs(OUT, exist_ok=True)

# validated categorical slots 1-3 (light mode); colour follows the method everywhere
C = {"none": "#257de0", "adc_only": "#f47230", "joint+remap": "#00b894"}
ENC_C = {"ob": "#257de0", "diff": "#f47230"}
GRAY, TEXT, TEXT2 = "#9c9c9c", "#191919", "#666666"
LABEL = {"none": "No calibration", "adc_only": "Per-ADC gain/offset",
         "joint+remap": "Joint estimation + remapping", "oracle+remap": "True ratios + remapping",
         "digital_4b": "Digital 4-bit", "ob": "Offset binary", "diff": "Differential"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRAY,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


# ---- behavioural model and calibration flow ---------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f4f7fb", ec="#257de0", size=8):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     color=TEXT2, linewidth=0.9))

    box(1, 17, 12, 12, "4-bit inputs\nX$_i$ (N = 64\nrows)")
    ax.text(28, 43, "Column group (4 bit columns)", ha="center", fontsize=8, color=TEXT)
    for b, lab in enumerate(["b0", "b1", "b2", "b3"]):
        box(17 + b * 6, 14, 5, 27, lab, fc="#ffffff", size=7)
    ax.text(28, 10.5, "unit caps C(1+$\\epsilon$), routing $C_{par}$", ha="center", fontsize=7,
            color=TEXT2)
    arrow(13, 23, 17, 23)
    box(43, 17, 15, 12, "Split charge\nsharing\n$\\rho_b \\approx 2^b/15$")
    arrow(41, 23, 43, 23)
    box(62, 28, 13, 9, "SAR ADC 0\n$g_0$, $o_0$")
    box(62, 9, 13, 9, "SAR ADC 1\n$g_1$, $o_1$")
    arrow(58, 25, 62, 32)
    arrow(58, 21, 62, 13)
    ax.text(68.5, 23, "ping-pong", fontsize=7, color=TEXT2, ha="center", va="center")
    box(80, 15, 19, 16, "Digital\nreconstruction\n(gain, offset,\ncode-8 removal)", ec="#00b894")
    arrow(75, 32, 80, 26)
    arrow(75, 13, 80, 20)
    box(36, 1, 42, 6, "Calibration patterns  ->  estimated g$_a$, o$_a$, $\\rho_b$",
        fc="#fff6f0", ec="#f47230", size=7)
    arrow(78, 4, 89, 15)
    save(fig, "model.png")


# ---- MAC-level SER per method and encoding -------------------------------
def fig_mac_ser():
    d = pd.read_csv(os.path.join(RES, "enc_methods.csv"))
    methods = ["none", "adc_only", "joint+remap", "oracle+remap"]
    floor = d[(d.method == "digital_4b") & (d.encoding == "ob")].ser_db.iloc[0]
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    w = 0.36
    for k, enc in enumerate(["ob", "diff"]):
        vals = [d[(d.encoding == enc) & (d.method == m)].ser_db.iloc[0] for m in methods]
        xs = [i + (k - 0.5) * (w + 0.03) for i in range(len(methods))]
        ax.bar(xs, vals, w, color=ENC_C[enc], label=LABEL[enc])
        for x, v in zip(xs, vals):
            ax.text(x, v - 0.3, f"{v:.2f}", ha="center", va="top", fontsize=8, color="#191919")
    ax.axhline(floor, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(3.55, floor + 0.3, f"Digital 4-bit floor, {floor:.2f} dB", ha="right", fontsize=8, color=TEXT2)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([LABEL[m].replace(" gain", "\ngain").replace(" + ", " +\n") for m in methods], fontsize=8)
    ax.set_ylabel("Signal-to-error ratio (dB)")
    ax.set_ylim(0, 21)
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "mac_ser.png")


# ---- severity sweeps ------------------------------------------------------
def fig_severity():
    d = pd.read_csv(os.path.join(RES, "enc_severity.csv"))
    col = {"none": "none_db", "adc_only": "adc_only_db", "joint+remap": "joint_remap_db"}
    style = {"ob": "-", "diff": "--"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (xname, fixed, fval, xlabel) in zip(
            axs, [("sigma_gain", "line_par", 0.005, "Inter-ADC gain mismatch $\\sigma_g$"),
                  ("line_par", "sigma_gain", 0.02, "Routing parasitic per split node (rel. to N)")]):
        sub = d[d[fixed] == fval].sort_values(xname)
        for m in ["none", "adc_only", "joint+remap"]:
            for enc in ["ob", "diff"]:
                s = sub[sub.encoding == enc]
                ax.plot(s[xname], s[col[m]], style[enc], color=C[m], linewidth=2, marker="o",
                        markersize=4, label=f"{LABEL[m]}, {LABEL[enc].lower()}")
        ax.set_xlabel(xlabel)
        ttl = ("(a) routing parasitic = 0.005" if xname == "sigma_gain"
               else "(b) inter-ADC gain mismatch = 0.02")
        ax.set_title(ttl, fontsize=8, color=TEXT2, loc="left")
    axs[0].set_ylabel("Signal-to-error ratio (dB)")
    axs[0].set_ylim(0, 20)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    save(fig, "severity.png")


# ---- calibration budget ---------------------------------------------------
def fig_budget():
    d = pd.read_csv(os.path.join(RES, "mac_budget.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for m, c, lab in [("separate", ENC_C["diff"], "Separate per-ADC fit"),
                      ("joint", C["joint+remap"], "Joint rank-one fit")]:
        s = d[d.method == m]
        axs[0].plot(s.n_cal, s.ratio_rel_err_pct, "-o", color=c, linewidth=2, markersize=4, label=lab)
        axs[1].plot(s.n_cal, s.adc_gain_ratio_err_pct, "-o", color=c, linewidth=2, markersize=4,
                    label=lab)
    for ax, yl, t in [(axs[0], "Split-ratio error (%, rms)", "(a)"),
                      (axs[1], "ADC gain-ratio error (%, rms)", "(b)")]:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Calibration vectors per ADC pair")
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=8, color=TEXT2, loc="left")
        ax.set_ylim(bottom=0)
    axs[0].legend()
    save(fig, "calibration_budget.png")


# ---- per-layer bias on one chip -------------------------------------------
def fig_layer_bias():
    d = pd.read_csv(os.path.join(RES, "layer_bias.csv"))
    acc = d[d.conv_layer == "accuracy"].set_index("method").mean_err.astype(float)
    d = d[d.conv_layer != "accuracy"].copy()
    d["conv_layer"] = d.conv_layer.astype(int)
    d["mean_err"] = d.mean_err.astype(float)
    order = [("adc_only", C["adc_only"]), ("joint", "#ec4647"), ("joint+remap", C["joint+remap"])]
    names = {"adc_only": "Per-ADC gain/offset", "joint": "Estimated ratios, no remapping",
             "joint+remap": "Estimated ratios + remapping"}
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    layers = sorted(d.conv_layer.unique())
    w = 0.26
    for k, (m, c) in enumerate(order):
        s = d[d.method == m].set_index("conv_layer").loc[layers]
        xs = [i + (k - 1) * (w + 0.02) for i in range(len(layers))]
        ax.bar(xs, s.mean_err, w, color=c,
               label=f"{names[m]} (accuracy {100 * acc[m]:.1f}%)")
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([f"conv{li}" for li in layers])
    ax.set_ylabel("Mean output error (MAC units)")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "layer_bias.png")


# ---- network accuracy -------------------------------------------------------
def fig_accuracy():
    sets = [("nn_mnist_default.csv", "(a) MNIST CNN"),
            ("nn_mnist_linepar020.csv", "(b) MNIST CNN, 4x parasitic"),
            ("nn_cifar_default.csv", "(c) CIFAR-10 ResNet-20")]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 3.1))
    fig.subplots_adjust(wspace=0.32)
    methods = ["none", "adc_only", "joint+remap"]
    for ax, (fn, title) in zip(axs, sets):
        d = pd.read_csv(os.path.join(RES, fn))
        dig = 100 * d[d.encoding == "digital"].accuracy.iloc[0]
        w = 0.26
        for k, m in enumerate(methods):
            for i, enc in enumerate(["ob", "diff"]):
                v = 100 * d[(d.encoding == enc) & (d.method == m)].accuracy
                x = i + (k - 1) * (w + 0.02)
                ax.bar(x, v.mean(), w, color=C[m], label=LABEL[m] if i == 0 else None)
                ax.scatter([x] * len(v), v, s=6, color=TEXT, zorder=3, linewidths=0)
        ax.axhline(dig, color=TEXT2, linestyle="--", linewidth=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([LABEL["ob"], LABEL["diff"]], fontsize=8)
        ax.set_title(title, fontsize=7.5, color=TEXT2, loc="left")
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("Test accuracy (%)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.07))
    save(fig, "accuracy.png")


if __name__ == "__main__":
    fig_architecture()
    fig_mac_ser()
    fig_severity()
    fig_budget()
    fig_accuracy()
    if os.path.exists(os.path.join(RES, "layer_bias.csv")):
        fig_layer_bias()
