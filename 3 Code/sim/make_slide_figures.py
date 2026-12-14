"""Slide-sized versions of the key Update 4 figures. Reads saved CSVs; no model runs."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
UNC_DIR = os.path.join(HERE, "out_uncertainty")
SENS_DIR = os.path.join(HERE, "out_sensitivity")
OUT_DIR = os.path.join(HERE, "out_slides")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

RED = "#C44E52"
BLUE = "#4C72B0"
GREY = "#9A9A9A"
INK = "#333333"
LIGHT = "#B7C7E3"
FIG_W = 4.8
FIG_H = 4.7

CS = pd.read_csv(os.path.join(UNC_DIR, "config_stats.csv"), index_col=0)
RB = pd.read_csv(os.path.join(UNC_DIR, "mc_results_B.csv"))


def short_label(cfg_name):
    return cfg_name.removeprefix("remove ")


# 1. Pareto fronts under uncertainty (Chinook over steelhead)
fig, axs = plt.subplots(2, 1, figsize=(FIG_W, FIG_H), sharex=True)
for ax, sp in zip(axs, ["chinook", "steelhead"]):
    sar_col = f"SAR_{sp}"
    par_col = f"pareto_{sp}"
    for s in range(0, 2000, 50):
        sub = RB[(RB["sample"] == s) & RB[par_col]].sort_values("E_lost")
        ax.plot(sub["E_lost"], sub[sar_col], "-", c=RED, lw=0.5, alpha=0.18, zorder=1)
    dom = CS[~CS[f"{par_col}_central"]]
    ax.scatter(dom["E_lost_p50_B"], dom[f"{sar_col}_p50_B"], s=10, c=GREY, zorder=2)
    nd = CS[CS[f"{par_col}_central"]].sort_values("E_lost_central")
    for cfg, r in nd.iterrows():
        x = r["E_lost_p50_B"]
        ax.plot([x, x], [r[f"{sar_col}_p5_B"], r[f"{sar_col}_p95_B"]], c=RED, lw=1.3, zorder=3)
    ax.scatter(nd["E_lost_p50_B"], nd[f"{sar_col}_p50_B"], s=26, c=RED, edgecolors="white", lw=0.8, zorder=4)
    ax.plot(nd["E_lost_central"], nd[f"{sar_col}_central"], "-", c=INK, lw=1.4, zorder=5)
    annotated = [
        ("keep all", 6),
        ("remove LGS", 6),
        ("remove LGS+IHR", 6),
        ("remove LGR+LGS+LMN+IHR", 6),
    ]
    for cfg, dy in annotated:
        r = CS.loc[cfg]
        lbl = "all four" if cfg == "remove LGR+LGS+LMN+IHR" else short_label(cfg)
        ax.annotate(
            lbl,
            (r["E_lost_p50_B"], r[f"{sar_col}_p95_B"]),
            xytext=(0, dy - 2),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color=INK,
        )
    ax.axhline(2.0, color=GREY, ls=":", lw=1)
    ax.text(1080, 2.0, "2% goal", fontsize=7.5, color="#666666", va="bottom", ha="right")
    ax.set_ylabel(f"{sp.capitalize()} SAR (%)")
    ax.set_xlim(-60, 1100)
    ax.grid(axis="y", color="#EEEEEE", lw=0.7)
    ax.set_axisbelow(True)
axs[1].set_xlabel("Energy lost (aMW)")
axs[0].plot([], [], "-", c=INK, lw=1.4, label="Update 3 front")
axs[0].plot([], [], "-", c=RED, lw=0.8, alpha=0.5, label="sampled fronts")
axs[0].errorbar([], [], yerr=[1], fmt="o", c=RED, ms=4, lw=1.2, label="Pareto option, 5–95% range")
axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(h_pad=0.6)
fig.savefig(os.path.join(OUT_DIR, "slide3_pareto_uncertainty.png"), dpi=250)
plt.close()

# 2. Probability of meeting the 2% goal, for the 8 Update 3 Pareto options
nd_chinook = CS[CS["pareto_chinook_central"]].sort_values("E_lost_central")
yy = np.arange(len(nd_chinook))[::-1]
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H * 0.92))
bar_h = 0.38
for sp, dy, col in [("chinook", bar_h / 2.0, RED), ("steelhead", -bar_h / 2.0, BLUE)]:
    vals = nd_chinook[f"P_meanSAR_ge2_{sp}_B"]
    ax.barh(yy + dy, vals, height=bar_h - 0.05, color=col, label=sp.capitalize())
    for k, (_, v_item) in enumerate(vals.items()):
        ax.text(v_item + 0.015, yy[k] + dy, f"{v_item:.0%}", va="center", fontsize=7.5, color=INK)
for x_line in [0.5, 0.8]:
    ax.axvline(x_line, color=GREY, ls=":", lw=1)
ytick_labels = []
for cfg_name, r in nd_chinook.iterrows():
    ytick_labels.append(f"{short_label(cfg_name)}\n{r['E_lost_central']:.0f} aMW · on front {r['P_nondominated_chinook_B']:.0%}")
ax.set_yticks(yy)
ax.set_yticklabels(ytick_labels, fontsize=7.5)
ax.set_xlim(0, 1.12)
ax.set_xticks([0, 0.25, 0.5, 0.8, 1])
ax.set_xticklabels(["0", "25%", "50%", "80%", "100%"])
ax.set_xlabel("Chance the 28-year mean SAR ≥ 2%")
ax.set_title("Can the Pareto options meet the 2% goal?", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "slide4_goal_probability.png"), dpi=250)
plt.close()

# 3. Compact Sobol: finding what drives the uncertainty
SOB = pd.read_csv(os.path.join(SENS_DIR, "sobol_indices.csv"))
NICE = {
    "chinook_bWTT": "WTT coefficient",
    "chinook_bPITPH": "PITPH coefficient",
    "chinook_b0_err": "Intercept calibration",
    "chinook_bUpwelling": "Upwelling coefficient",
    "steelhead_bWTT": "WTT coefficient",
    "steelhead_bPITPH": "PITPH coefficient",
    "steelhead_b0_err": "Intercept calibration",
    "v_free_ms": "Free-flowing velocity",
    "mcnary_ft": "McNary pool",
    "Efac_IHR": "Energy error, IHR",
    "Efac_LGS": "Energy error, LGS",
    "Efac_LGR": "Energy error, LGR",
    "Efac_LMN": "Energy error, LMN",
}
panels = [
    ("Y2", "Chinook SAR gain (remove all four)", ["chinook_bWTT", "chinook_bPITPH", "chinook_b0_err", "chinook_bUpwelling", "v_free_ms"]),
    ("Y4", "Steelhead SAR gain (remove all four)", ["steelhead_bWTT", "steelhead_bPITPH", "steelhead_b0_err", "v_free_ms", "mcnary_ft"]),
    ("Y5", "Is IHR alone on the Pareto front?", ["Efac_IHR", "Efac_LGS", "Efac_LGR", "Efac_LMN", "mcnary_ft"]),
]
fig, axs = plt.subplots(3, 1, figsize=(FIG_W, FIG_H), sharex=True)
for ax, (y_code, title, facs) in zip(axs, panels):
    d = SOB[SOB["output"] == y_code].set_index("factor").loc[facs]
    y_pos = np.arange(len(facs))[::-1]
    ax.barh(y_pos, d["ST"], height=0.72, color=LIGHT, label="total (alone + interactions)")
    ax.barh(y_pos, d["S1"].clip(lower=0), height=0.36, color=BLUE, label="first-order (alone)")
    for k, st in enumerate(d["ST"]):
        ax.text(st + 0.02, y_pos[k], f"{st:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([NICE[f] for f in facs], fontsize=8)
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color="#EEEEEE", lw=0.7)
    ax.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=7.5, loc="lower right")
axs[2].set_xlabel("Sobol index (share of output variance)")
fig.tight_layout(h_pad=0.5)
fig.savefig(os.path.join(OUT_DIR, "slide5_sobol_drivers.png"), dpi=250)
plt.close()
print("ok", os.listdir(OUT_DIR))
