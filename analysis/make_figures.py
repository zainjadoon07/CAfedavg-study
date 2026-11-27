"""Regenerate paper figures from the verified result files (no hand-entered numbers)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FU = pd.read_csv(ROOT / "results" / "followup" / "all_runs_flat.csv")
OUT = ROOT / "paper" / "figures"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#55554f",
                     "xtick.color": "#55554f", "ytick.color": "#55554f", "axes.labelcolor": "#2b2b28"})
INK, MUTED, GRID = "#2b2b28", "#6b6a63", "#e4e3dd"
# validated categorical slots 1-6 (light); secondary encoding via marker + linestyle + direct label
STY = {"fedavg": ("#2a78d6", "o", "-", "FedAvg"), "ca_p2": ("#eb6834", "s", "-", "CA-FedAvg ($p{=}2$)"),
       "uniform": ("#1baf7a", "^", "--", "Uniform"), "ca_q2": ("#eda100", "D", "-", r"CA-Q ($\alpha^2$)"),
       "median": ("#e87ba4", "v", ":", "Median"), "fltrust": ("#008300", "P", "-.", "FLTrust")}

# ---- Fig. 2: controlled accuracy vs IT noise rate, two encoders (small multiples, shared y)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)
rates = [0.0, 0.3, 0.5]
cond = {0.0: "clean", 0.3: "IT-sym-0.3", 0.5: "IT-sym-0.5"}
for ax, bb, title in zip(axes, ["distilbert", "minilm"], ["DistilBERT", "MiniLM"]):
    g = FU[(FU.backbone == bb) & (FU.partition == "domain3")]
    ends = []
    for m, (c, mk, ls, lab) in STY.items():
        s = [g[(g.condition == cond[r]) & (g.method == m)].controlled_test_acc * 100 for r in rates]
        mu = np.array([x.mean() for x in s]); sd = np.array([x.std(ddof=1) for x in s])
        ax.fill_between(rates, mu - sd, mu + sd, color=c, alpha=0.10, lw=0)
        ax.plot(rates, mu, color=c, marker=mk, ls=ls, lw=1.6, ms=4.5, mec="white", mew=0.6, label=lab, zorder=3)
        ends.append((mu[-1], lab, c))
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xticks(rates, ["0 (clean)", "30%", "50%"]); ax.set_xlim(-0.03, 0.53)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Controlled-test accuracy (%)")
fig.supxlabel("Symmetric label-noise rate on the IT client (83% of training data)", fontsize=8, color=INK, y=0.02)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, loc="upper center", frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 1.03), handlelength=2.4)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
fig.savefig(OUT / "fig_it_noise_accuracy.pdf"); fig.savefig(OUT / "fig_it_noise_accuracy.png", dpi=200)

# ---- Fig. 3: final-round aggregation weight of the noisy IT client (IT-sym-0.5), both encoders
order = ["fedavg", "ca_p2", "ca_d2", "uniform", "ca_q2", "ca_q8", "fltrust"]
names = {"fedavg": "FedAvg ($n_k$)", "ca_p2": r"CA-FedAvg $n_k(\alpha\beta)^2$", "ca_d2": r"CA-D $\sqrt{n_k}\,\alpha^2$",
         "uniform": "Uniform (1/K)", "ca_q2": r"CA-Q $\alpha^2$", "ca_q8": r"CA-Q8 $\alpha^8$", "fltrust": "FLTrust"}
g = FU[(FU.partition == "domain3") & (FU.condition == "IT-sym-0.5")]
fig, ax = plt.subplots(figsize=(3.45, 2.3))
y = np.arange(len(order)); hgt = 0.36
for k, (bb, c, lab) in enumerate([("distilbert", "#2a78d6", "DistilBERT"), ("minilm", "#eb6834", "MiniLM")]):
    v = [g[(g.backbone == bb) & (g.method == m)].noisy_client_weight.mean() for m in order]
    yy = y + (k - 0.5) * (hgt + 0.04)
    ax.barh(yy, v, height=hgt, color=c, label=lab, zorder=3)
    for yi, vi in zip(yy, v):
        ax.text(vi + 0.012, yi, f"{vi:.2f}", va="center", fontsize=6.3, color=MUTED)
ax.axvline(34400 / 41280, color=MUTED, lw=0.6, ls=":", zorder=2)
ax.text(34400 / 41280 - 0.01, -0.95, "IT data share (0.83)", fontsize=6.3, color=MUTED, ha="right", va="center")
ax.set_yticks(y, [names[m] for m in order])
ax.set_ylim(len(order) - 0.4, -1.3); ax.set_xlim(0, 1.0); ax.set_xlabel("Final-round weight of the noisy IT client")
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig_noisy_weight.pdf"); fig.savefig(OUT / "fig_noisy_weight.png", dpi=200)
print("figures written to", OUT)
