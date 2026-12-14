"""
CEE 4200 - LSRD dam removal: uncertainty analysis of the Pareto fronts (Update 4)
Gabriel Maurad & Daniel Guevara

EXPERIMENTS 
  A  Uncertainty analysis, parameters only (statistical + epistemic uncertainty):
     fish-model coefficients, intercept calibration, free-flowing velocity, PITPH split,
     per-dam hydropower error, McNary pool.  Historical 1994-2021 year order.
  B  A + natural variability (statistical, variability uncertainty):
     each realisation also gets a new 28-year sequence of flow and ocean years
     (moving-block bootstrap of 1994-2021, 4-year blocks to keep wet/dry and ocean runs together).
  C  Scenario analysis (scenario uncertainty, no probabilities): warm or cool ocean regime, dry or wet hydrology.
  Sensitivity: first-order variance shares from experiment A (which parameter drives the spread?).

OUTPUTS -> out_uncertainty/
  mc_params_A.csv, mc_params_B.csv      sampled parameter sets
  mc_results_A.csv, mc_results_B.csv    mean SAR and energy lost of every configuration in every realisation
  config_stats.csv                      5/50/95 percentiles, P(non-dominated), P(mean SAR >= 2%)
  chance_constrained.csv                cheapest configuration that meets the 2% goal with a given probability
  sensitivity.csv                       first-order variance shares
  scenarios.csv                         scenario analysis
  figU1..figU4 *.png                    figures for the slides

Run:  python3 lsrd_uncertainty.py        (about 1 minute; N_SAMPLES set below)
"""
import contextlib
import io
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):  # re-runs Update 3 quietly and reuses its data/functions
    import lsrd_model as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_uncertainty")
os.makedirs(OUT, exist_ok=True)

N_SAMPLES = 2000  # realisations per experiment
SEED = 4200
BLOCK_LEN = 4  # bootstrap block length (years)
GOAL = M.A["sar_goal_pct"]
DAMS = M.DAMS
SPECIES = list(M.SPECIES)
CONFIGS = np.array(M.configs)  # (16, 4), 1 = removed
LABELS = [M.label(x) for x in M.configs]
SHORT = {cfg: cfg.removeprefix("remove ") for cfg in LABELS}

cond = M.cond.reset_index(drop=True)
YEARS = cond["year"].values
NY = len(YEARS)

# 1. Year-by-dam arrays (everything the vectorised model needs) -------------
flow = cond[[f"Q_{k}" for k in DAMS]].to_numpy()
pool = M.dams["storage_af"].to_numpy() / (flow * M.AF_PER_KCFS_DAY)  # (NY, 4) days
length_m = M.dams["res_length_mi"].values * M.M_PER_MILE  # (4,)
phw = cond[[f"phw_{k}" for k in DAMS]].to_numpy()  # PITPH share, spill-based
wtt_col = cond["WTT_columbia"].values
sst = cond["sstarc_MayJul"].values
upw = cond["upwell_AprMay"].values
pitph_obs = {sp: cond[M.SPECIES[sp][1]].values for sp in SPECIES}


# Per-dam yearly energy at two McNary pool levels. Unit power is linear in the Ice Harbor tailwater,
# and eta is re-calibrated to 900 aMW in every case, so interpolating between the two is exact.
def unit_energy_by_year(mcnary_ft):
    p_daily, _, eta = M.energy(mcnary_ft)
    return p_daily.groupby(p_daily.index.year).mean().loc[YEARS, DAMS].to_numpy() / eta  # (NY, 4) unit (eta = 1) power


U339 = unit_energy_by_year(339.0)
U335 = unit_energy_by_year(335.0)

# 2. What is uncertain, and how we sample it --------------------------------
calibration = {}
for sp, (sarcol, phcol) in M.SPECIES.items():
    fit = M.val[sp]["v2 (with ocean)"]["fit"]
    X = fit[["WTT_LGR_BON_days", phcol, "sstarc_MayJul", "upwell_AprMay"]].to_numpy()
    calibration[sp] = X, M.logit(fit[sarcol].to_numpy() / 100)


def se_from_ci(lo, hi):
    return abs(hi - lo) / (2.0 * 1.96)


def sample_params(n, rng):
    params = {}
    for sp in SPECIES:
        for var in ["WTT", "PITPH", "SST", "Upwelling"]:  # CSS Fig 2.10 standardized coefficient, 95% CI -> normal
            est, lo, hi = M.COEF[sp][var]
            params[f"{sp}_b{var}"] = rng.normal(est, se_from_ci(lo, hi), n)
        v = M.val[sp]["v2 (with ocean)"]
        b0_sd = v["rmse_logit"] / np.sqrt(len(v["fit"]))
        params[f"{sp}_b0_err"] = rng.normal(0.0, b0_sd, n)  # intercept calibration error (logit)

    params["v_free_ms"] = rng.uniform(1.0, 3.0, n)  # free-flowing velocity after removal
    params["pitph_lambda"] = rng.uniform(0.0, 1.0, n)  # 1 = share follows spill (Update 3), 0 = equal split
    for k in DAMS:  # per-dam energy error; validation errors were 12-25 %
        params[f"Efac_{k}"] = rng.lognormal(0.0, 0.15, n)
    params["mcnary_ft"] = rng.uniform(335.0, 340.0, n)  # McNary pool = Ice Harbor tailwater
    return pd.DataFrame(params)


def raw_coefs(sp, row):
    """Standardized CSS coefficients -> raw, then re-calibrate b0 exactly as Update 3 does."""
    X, z = calibration[sp]
    b = np.array([
        0.0,
        row[f"{sp}_bWTT"] / M.sd[sp]["WTT_sd"],
        row[f"{sp}_bPITPH"] / M.sd[sp]["PITPH_sd"],
        row[f"{sp}_bSST"] / M.SD_OCEAN["SST"],
        row[f"{sp}_bUpwelling"] / M.SD_OCEAN["Upwelling"],
    ])
    b[0] = (z - X @ b[1:]).mean() + row[f"{sp}_b0_err"]
    return b


# 3. Vectorised model: one realisation -> 16 configs x NY years -------------
def run_one(row, years_idx=None):
    yi = np.arange(NY) if years_idx is None else years_idx
    x = CONFIGS[:, None, :]  # (16, 1, 4)
    free_days = length_m / row["v_free_ms"] / 86400.0  # (4,) days
    # WTT: CSS reach starts at the LGR tailrace, so Lower Granite pool counts only as a change when removed
    snake3_wtt = np.where(x[..., 1:], free_days[1:], pool[yi, 1:]).sum(axis=-1)
    wtt = wtt_col[yi] + snake3_wtt + x[..., 0] * (free_days[0] - pool[yi, 0])  # (16, ny)

    lam = row["pitph_lambda"]
    dam_weights = lam * phw[yi] + (1.0 - lam) / M.A["n_dams"]
    share = (x * dam_weights).sum(axis=-1)

    out = {}
    for sp in SPECIES:
        b = raw_coefs(sp, row)
        z = (b[0] + b[1] * wtt + b[2] * pitph_obs[sp][yi] * (1 - share)
             + b[3] * sst[yi] + b[4] * upw[yi])
        out[sp] = 100 * M.expit(z)  # (16, ny) SAR %

    w = (row["mcnary_ft"] - 335) / 4  # interpolate unit power, then eta -> 900
    U = (U335 + w * (U339 - U335)) * np.array([row[f"Efac_{k}"] for k in DAMS])
    E = U * (M.A["E_total_aMW"] / U.sum(axis=1).mean())  # long-term total stays 900 aMW
    out["E"] = (x * E[yi]).sum(axis=-1)  # (16, ny) aMW lost
    return out


def central_row():
    rec = {}
    for sp in SPECIES:
        for var in ["WTT", "PITPH", "SST", "Upwelling"]:
            rec[f"{sp}_b{var}"] = M.COEF[sp][var][0]
        rec[f"{sp}_b0_err"] = 0.0
    rec["v_free_ms"] = M.A["v_free_ms"]
    rec["pitph_lambda"] = 1.0
    rec["mcnary_ft"] = M.A["mcnary_pool_ft"]
    for k in DAMS:
        rec[f"Efac_{k}"] = 1.0
    return pd.Series(rec)


# check: the vectorised central case must reproduce the Update 3 impact matrix
_c = run_one(central_row())
_imp = M.imp.set_index("config").loc[LABELS]
assert np.allclose(_c["chinook"].mean(axis=1), _imp["SAR_chinook_mean"], atol=1e-9)
assert np.allclose(_c["steelhead"].mean(axis=1), _imp["SAR_steelhead_mean"], atol=1e-9)
assert np.allclose(_c["E"].mean(axis=1), _imp["E_lost_mean_aMW"], atol=1e-6)


def block_bootstrap(rng):
    n_blocks = int(np.ceil(NY / BLOCK_LEN))
    starts = rng.integers(0, NY - BLOCK_LEN + 1, size=n_blocks)
    return (starts[:, None] + np.arange(BLOCK_LEN)).ravel()[:NY]


def nondominated(f, e):
    """f: SAR (maximise), e: energy lost (minimise), arrays over the 16 configs."""
    no_worse = (f >= f[:, None]) & (e <= e[:, None])
    better = (f > f[:, None]) | (e < e[:, None])
    return ~(no_worse & better).any(axis=1)


def experiment(name, bootstrap, rng):
    P = sample_params(N_SAMPLES, rng)
    result_frames = []
    for s_idx, row in P.iterrows():
        yi = block_bootstrap(rng) if bootstrap else None
        sim_out = run_one(row, yi)
        e_mean = sim_out["E"].mean(axis=1)
        rec = {"sample": s_idx, "config": LABELS, "E_lost": e_mean}
        for sp in SPECIES:
            f_mean = sim_out[sp].mean(axis=1)
            rec[f"SAR_{sp}"] = f_mean
            rec[f"pareto_{sp}"] = nondominated(f_mean, e_mean)
            rec[f"rel_{sp}"] = (sim_out[sp] >= GOAL).mean(axis=1)  # share of years at or above 2 %
        result_frames.append(pd.DataFrame(rec))

    R = pd.concat(result_frames, ignore_index=True)
    P.to_csv(os.path.join(OUT, f"mc_params_{name}.csv"), index_label="sample")
    R.to_csv(os.path.join(OUT, f"mc_results_{name}.csv"), index=False)
    return P, R


rng = np.random.default_rng(SEED)
PA, RA = experiment("A", False, rng)
PB, RB = experiment("B", True, rng)

# 4. Summaries --------------------------------------------------------------
def stats(R, tag):
    g = R.groupby("config", sort=False)
    d = pd.DataFrame(index=LABELS)
    for col in ["E_lost"] + [f"SAR_{sp}" for sp in SPECIES]:
        for q in [5, 50, 95]:
            d[f"{col}_p{q}"] = g[col].quantile(q / 100.0)
    for sp in SPECIES:
        d[f"P_nondominated_{sp}"] = g[f"pareto_{sp}"].mean()
        d[f"P_meanSAR_ge2_{sp}"] = g[f"SAR_{sp}"].apply(lambda v: (v >= GOAL).mean())
        d[f"rel_{sp}_median"] = g[f"rel_{sp}"].median()
    return d.add_suffix(f"_{tag}")


central = pd.DataFrame({
    "E_lost_central": _c["E"].mean(axis=1),
    "SAR_chinook_central": _c["chinook"].mean(axis=1),
    "SAR_steelhead_central": _c["steelhead"].mean(axis=1),
    "pareto_chinook_central": _imp["pareto_chinook"].values,
    "pareto_steelhead_central": _imp["pareto_steelhead"].values,
}, index=LABELS)
CS = central.join(stats(RA, "A")).join(stats(RB, "B")).sort_values("E_lost_central")
CS.round(4).to_csv(os.path.join(OUT, "config_stats.csv"), index_label="config")

# Chance-constrained epsilon-constraint: min median energy lost  s.t.  P(mean SAR >= 2%) >= alpha
cc = []
for tag in ["A", "B"]:
    for sp in SPECIES:
        for alpha in [0.5, 0.8, 0.95]:
            ok = CS[CS[f"P_meanSAR_ge2_{sp}_{tag}"] >= alpha]
            best = ok.sort_values(f"E_lost_p50_{tag}").iloc[0] if len(ok) else None
            cc.append({
                "experiment": tag,
                "species": sp,
                "alpha": alpha,
                "config": best.name if best is not None else "none (goal not reachable)",
                "E_lost_median_aMW": round(best[f"E_lost_p50_{tag}"], 0) if best is not None else np.nan,
                "P_goal": round(best[f"P_meanSAR_ge2_{sp}_{tag}"], 3) if best is not None else np.nan,
            })
CC = pd.DataFrame(cc)
CC.to_csv(os.path.join(OUT, "chance_constrained.csv"), index=False)


# Sensitivity (preview of Lecture 22): first-order share Var(E[Y|X_i]) / Var(Y), 20 quantile bins
def first_order(P, y, bins=20):
    out = {}
    for col_name in P.columns:
        q_bins = pd.qcut(P[col_name].rank(method="first"), bins, labels=False)
        out[col_name] = y.groupby(q_bins.values).mean().var(ddof=0) / y.var(ddof=0)
    return pd.Series(out)


def pick(R, cfg, col):
    return R[R["config"] == cfg].set_index("sample")[col]


full_cfg = "remove LGR+LGS+LMN+IHR"
keep_cfg = "keep all"
targets = {
    "Chinook SAR, remove all four": pick(RA, full_cfg, "SAR_chinook"),
    "Chinook SAR gain, remove all four": pick(RA, full_cfg, "SAR_chinook") - pick(RA, keep_cfg, "SAR_chinook"),
    "Steelhead SAR, remove LGS+IHR": pick(RA, "remove LGS+IHR", "SAR_steelhead"),
    "Steelhead SAR gain, remove all four": pick(RA, full_cfg, "SAR_steelhead") - pick(RA, keep_cfg, "SAR_steelhead"),
    "Energy lost, remove IHR": pick(RA, "remove IHR", "E_lost"),
    "Is remove IHR non-dominated? (Chinook)": pick(RA, "remove IHR", "pareto_chinook").astype(float),
    "Is remove LGR non-dominated? (Chinook)": pick(RA, "remove LGR", "pareto_chinook").astype(float),
}
SENS = pd.DataFrame({k: first_order(PA, v) for k, v in targets.items()})
SENS.round(3).to_csv(os.path.join(OUT, "sensitivity.csv"), index_label="parameter")

# Scenario analysis: the central model on subsets of years (no probabilities attached)
# Use pandas for the cutoffs. Rounding the lower third can add a year to the sample.
cool, warm = cond["sstarc_MayJul"].quantile([1 / 3, 2 / 3])
q_flow = cond["Q_snake_kcfs"]
dry, wet = q_flow.quantile([1 / 3, 2 / 3])
scen_years = {
    "historical 1994-2021": np.ones(NY, dtype=bool),
    "warm ocean (SST top third)": sst >= warm,
    "cool ocean (SST bottom third)": sst <= cool,
    "dry springs (flow bottom third)": q_flow.to_numpy() <= dry,
    "wet springs (flow top third)": q_flow.to_numpy() >= wet,
}
sc = []
for name, mask in scen_years.items():
    sc.append(pd.DataFrame({
        "scenario": name, "n_years": mask.sum(), "config": LABELS,
        "E_lost": _c["E"][:, mask].mean(axis=1),
        "SAR_chinook": _c["chinook"][:, mask].mean(axis=1),
        "SAR_steelhead": _c["steelhead"][:, mask].mean(axis=1),
    }))
SC = pd.concat(sc, ignore_index=True)
SC.round(3).to_csv(os.path.join(OUT, "scenarios.csv"), index=False)

# 5. Figures ----------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
RED = "#C44E52"
BLUE = "#4C72B0"
GREY = "#9A9A9A"
INK = "#333333"
ORDER = CS.index.tolist()  # by central energy lost

# Fig U1: Pareto fronts with uncertainty, full uncertainty (experiment B) - the slide figure
LAB = {
    "keep all": (0, 8, "center"),
    "remove IHR": (-6, 10, "right"),
    "remove LGS": (6, 10, "left"),
    "remove LGS+IHR": (-6, 10, "right"),
    "remove LGR+LGS": (6, 10, "left"),
    "remove LGR+LGS+IHR": (-6, 10, "right"),
    "remove LGR+LGS+LMN": (6, 10, "left"),
    "remove LGR+LGS+LMN+IHR": (-6, 10, "right"),
}


def front_panel(ax, R, tag, sp, n_lines=60, label_pts=True):
    f_col = f"SAR_{sp}"
    p_col = f"pareto_{sp}"
    step = max(1, N_SAMPLES // n_lines)
    for s in range(0, N_SAMPLES, step):
        d = R[(R["sample"] == s) & R[p_col]].sort_values("E_lost")
        ax.plot(d["E_lost"], d[f_col], "-", c=RED, lw=0.6, alpha=0.15, zorder=1)
    dom = CS[~CS[f"{p_col}_central"]]
    ax.scatter(dom[f"E_lost_p50_{tag}"], dom[f"{f_col}_p50_{tag}"], s=18, c=GREY, zorder=2)
    nd = CS[CS[f"{p_col}_central"]].sort_values("E_lost_central")
    for cfg, r in nd.iterrows():
        x_med = r[f"E_lost_p50_{tag}"]
        ax.plot([x_med, x_med], [r[f"{f_col}_p5_{tag}"], r[f"{f_col}_p95_{tag}"]], c=RED, lw=1.2, zorder=3)
        ax.plot([r[f"E_lost_p5_{tag}"], r[f"E_lost_p95_{tag}"]], [r[f"{f_col}_p50_{tag}"]] * 2, c=RED, lw=1.2, zorder=3)
        if label_pts:
            dx, dy, ha = LAB[cfg]
            ax.annotate(
                SHORT[cfg],
                (x_med, r[f"{f_col}_p95_{tag}"]),
                fontsize=8,
                color=INK,
                xytext=(dx, dy - 6),
                textcoords="offset points",
                ha=ha,
            )
    ax.scatter(nd[f"E_lost_p50_{tag}"], nd[f"{f_col}_p50_{tag}"], s=40, c=RED, edgecolors="white", lw=1, zorder=4)
    ax.plot(nd["E_lost_central"], nd[f"{f_col}_central"], "-", c=INK, lw=1.6, zorder=5)
    ax.axhline(GOAL, color=GREY, ls=":", lw=1)
    ax.text(1110, GOAL, " 2% goal", fontsize=8, color="#666666", va="center", ha="left")
    ax.set_xlim(-60, 1110)
    ax.set_xlabel("Mean energy lost (aMW)")
    ax.set_ylabel(f"Mean {sp} SAR (%)")
    ax.grid(axis="y", color="#EEEEEE", lw=0.8)
    ax.set_axisbelow(True)


def legend_items(ax):
    ax.plot([], [], "-", c=INK, lw=1.6, label="Update 3 front (central values)")
    ax.plot([], [], "-", c=RED, lw=0.8, alpha=0.5, label="sampled fronts (60 of 2,000 shown)")
    ax.errorbar([], [], xerr=[1], yerr=[1], fmt="o", c=RED, ms=6, lw=1.2, label="Update 3 Pareto options: median, 5–95% range")
    ax.scatter([], [], s=18, c=GREY, label="dominated in Update 3 (median)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")


fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
for ax, sp in zip(axs, SPECIES):
    front_panel(ax, RB, "B", sp)
    ax.set_title(f"{sp.capitalize()}", fontsize=11, loc="left")
legend_items(axs[0])
fig.text(
    0.01,
    0.985,
    "Pareto fronts under uncertainty: 2,000 realisations of the fish coefficients, hydraulics, "
    "hydropower split and a resampled 28-year future; all 16 configurations re-run each time",
    fontsize=10,
    va="top",
)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(OUT, "figU1_pareto_uncertainty.png"), dpi=200)
plt.close()

# Fig U1b (backup): experiment A vs B, to show how little the year sequence adds
fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), sharex=True)
for j, (tag, R) in enumerate([("A", RA), ("B", RB)]):
    for i, sp in enumerate(SPECIES):
        front_panel(axs[i, j], R, tag, sp, n_lines=40, label_pts=False)
        ttl = "A: parameters only, 1994–2021 sequence" if tag == "A" else "B: parameters + resampled 28-year futures"
        axs[i, j].set_title(f"{sp.capitalize()} | {ttl}", fontsize=10, loc="left")
        if i == 0:
            axs[i, j].set_xlabel("")
for i in range(2):
    lo = min(axs[i, 0].get_ylim()[0], axs[i, 1].get_ylim()[0])
    hi = max(axs[i, 0].get_ylim()[1], axs[i, 1].get_ylim()[1])
    for j in range(2):
        axs[i, j].set_ylim(lo, hi)
legend_items(axs[0, 0])
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figU1b_pareto_A_vs_B.png"), dpi=200)
plt.close()

# Fig U2: how often is each configuration non-dominated, and how often does it meet the 2% goal?
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, gridspec_kw={"width_ratios": [1, 1.25]})
yy = np.arange(len(ORDER))[::-1]
names = [f"{SHORT[c]}  ({CS.loc[c, 'E_lost_central']:.0f} aMW)" for c in ORDER]
ax = axs[0]
v_nd = CS["P_nondominated_chinook_B"]
ax.barh(yy, v_nd, height=0.62, color=INK)
for k, c in enumerate(ORDER):
    ax.text(v_nd[c] + 0.015, yy[k], f"{v_nd[c]:.0%}", va="center", fontsize=8, color=INK)
ax.set_title("P(on the Pareto front)\nChinook; steelhead is within 1 point for every option", fontsize=10, loc="left")

ax = axs[1]
bar_h = 0.38
for sp, dy, col in [("chinook", bar_h / 2.0, RED), ("steelhead", -bar_h / 2.0, BLUE)]:
    v_goal = CS[f"P_meanSAR_ge2_{sp}_B"]
    ax.barh(yy + dy, v_goal, height=bar_h - 0.05, color=col, label=sp.capitalize())
    for k, c in enumerate(ORDER):
        if v_goal[c] >= 0.005:
            ax.text(v_goal[c] + 0.015, yy[k] + dy, f"{v_goal[c]:.0%}", va="center", fontsize=7, color=INK)
ax.set_title("P(28-year mean SAR ≥ 2%)", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right")
for ax_i in axs:
    ax_i.set_xlim(0, 1.12)
    ax_i.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax_i.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax_i.grid(axis="x", color="#E6E6E6", lw=0.8)
    ax_i.set_axisbelow(True)
axs[0].set_yticks(yy)
axs[0].set_yticklabels(names, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figU2_pareto_and_goal_probability.png"), dpi=200)
plt.close()

# Fig U3: which parameters drive the spread? (first-order variance shares, experiment A)
nice = {
    "chinook_bWTT": "Chinook: WTT coefficient",
    "chinook_bPITPH": "Chinook: PITPH coefficient",
    "chinook_bSST": "Chinook: SST coefficient",
    "chinook_bUpwelling": "Chinook: upwelling coefficient",
    "chinook_b0_err": "Chinook: intercept calibration",
    "steelhead_bWTT": "Steelhead: WTT coefficient",
    "steelhead_bPITPH": "Steelhead: PITPH coefficient",
    "steelhead_bSST": "Steelhead: SST coefficient",
    "steelhead_bUpwelling": "Steelhead: upwelling coefficient",
    "steelhead_b0_err": "Steelhead: intercept calibration",
    "v_free_ms": "Free-flowing velocity (1–3 m/s)",
    "pitph_lambda": "PITPH split (spill vs equal)",
    "Efac_LGR": "Energy error, LGR",
    "Efac_LGS": "Energy error, LGS",
    "Efac_LMN": "Energy error, LMN",
    "Efac_IHR": "Energy error, IHR",
    "mcnary_ft": "McNary pool (335–340 ft)",
}
S_hm = SENS.rename(index=nice)
S_hm = S_hm[S_hm.max(axis=1) >= 0.03]
fig, ax = plt.subplots(figsize=(11, 0.42 * len(S_hm) + 2.2))
ax.imshow(S_hm.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
COLWRAP = {
    "Chinook SAR, remove all four": "Chinook SAR\nremove all four",
    "Chinook SAR gain, remove all four": "Chinook SAR gain\nremove all four",
    "Steelhead SAR, remove LGS+IHR": "Steelhead SAR\nremove LGS+IHR",
    "Steelhead SAR gain, remove all four": "Steelhead SAR gain\nremove all four",
    "Energy lost, remove IHR": "Energy lost\nremove IHR",
    "Is remove IHR non-dominated? (Chinook)": "IHR alone on\nthe Pareto front?",
    "Is remove LGR non-dominated? (Chinook)": "LGR alone on\nthe Pareto front?",
}
ax.set_xticks(range(S_hm.shape[1]))
ax.set_xticklabels([COLWRAP[c] for c in S_hm.columns], fontsize=8)
ax.xaxis.tick_top()
ax.tick_params(length=0)
ax.set_yticks(range(S_hm.shape[0]))
ax.set_yticklabels(S_hm.index, fontsize=8)
for (r_, c_), v_cell in np.ndenumerate(S_hm.values):
    txt = f"{v_cell:.0%}" if v_cell >= 0.02 else "–"
    ax.text(c_, r_, txt, ha="center", va="center", fontsize=8, color="white" if v_cell > 0.55 else INK)
fig.text(0.01, 0.99, "Which parameters drive the uncertainty? Share of each output's variance explained by one parameter alone", fontsize=10, va="top")
for sp_line in ax.spines.values():
    sp_line.set_visible(False)
fig.text(
    0.01,
    0.955,
    "Experiment A, 2,000 samples, first-order indices from 20 quantile bins. Read down a column. "
    "Under 2% is sampling noise (–); parameters under 3% everywhere are not shown.",
    fontsize=8,
    color="#666666",
    va="top",
)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(os.path.join(OUT, "figU3_sensitivity.png"), dpi=200)
plt.close()

# Fig U4: scenario analysis - central fronts under ocean and hydrology scenarios
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
sty = {
    "historical 1994-2021": (INK, "-", "o"),
    "warm ocean (SST top third)": (RED, "--", "s"),
    "cool ocean (SST bottom third)": (BLUE, "--", "s"),
    "dry springs (flow bottom third)": (RED, ":", "^"),
    "wet springs (flow top third)": (BLUE, ":", "^"),
}
for ax, sp in zip(axs, SPECIES):
    for name, (c_col, ls, mk) in sty.items():
        d = SC[SC["scenario"] == name].copy()
        d = d[nondominated(d[f"SAR_{sp}"].values, d["E_lost"].values)].sort_values("E_lost")
        ax.plot(d["E_lost"], d[f"SAR_{sp}"], ls=ls, marker=mk, c=c_col, ms=4, lw=1.4, label=name)
    ax.axhline(GOAL, color=GREY, ls=":", lw=1)
    ax.set_xlabel("Mean energy lost (aMW)")
    ax.set_ylabel(f"Mean {sp} SAR (%)")
    ax.set_title(f"{sp.capitalize()}: Pareto front under each scenario", fontsize=10)
axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figU4_scenarios.png"), dpi=200)
plt.close()

# 6. Print ------------------------------------------------------------------
pd.set_option("display.width", 250)
cols = [
    "E_lost_central", "E_lost_p5_A", "E_lost_p95_A",
    "SAR_chinook_central", "SAR_chinook_p5_A", "SAR_chinook_p95_A", "SAR_chinook_p5_B", "SAR_chinook_p95_B",
    "P_nondominated_chinook_A", "P_nondominated_chinook_B", "P_meanSAR_ge2_chinook_A", "P_meanSAR_ge2_chinook_B",
    "SAR_steelhead_central", "SAR_steelhead_p5_A", "SAR_steelhead_p95_A", "SAR_steelhead_p5_B", "SAR_steelhead_p95_B",
    "P_nondominated_steelhead_A", "P_nondominated_steelhead_B", "P_meanSAR_ge2_steelhead_A", "P_meanSAR_ge2_steelhead_B",
]
print(CS[cols].round(2).T.to_string())
print(CC.to_string())
print(SENS.round(3).to_string())
print(SC.pivot_table(index="config", columns="scenario", values="SAR_chinook").round(2).to_string())
print(SC.pivot_table(index="config", columns="scenario", values="SAR_steelhead").round(2).to_string())
print(SC.pivot_table(index="config", columns="scenario", values="E_lost").round(0).to_string())
