"""
CEE 4200 - LSRD dam removal: global sensitivity analysis (Lecture 22)
Gabriel Maurad & Daniel Guevara

Builds on Update 3 and uses the same 17 uncertain factors and distributions as
lsrd_uncertainty.py.

Model evaluations: N(k+2) = 4096 x 19 = 77,824 for Sobol, 5,000 for RSA, 35 for OAT.
Each evaluation runs all 16 configurations over 1994-2021. About 1 minute in total.

Run:  python3 lsrd_sensitivity.py -> out_sensitivity/
"""
import contextlib
import io
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc

with contextlib.redirect_stdout(io.StringIO()):
    import lsrd_model as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_sensitivity")
os.makedirs(OUT, exist_ok=True)

SEED = 4200
M_SOBOL = 12  # Sobol base sample N = 2**12 = 4096
N_RSA = 5000
N_BOOT = 300
GOAL = M.A["sar_goal_pct"]
DAMS = M.DAMS
SPECIES = list(M.SPECIES)
CONFIGS = np.array(M.configs)  # (16, 4), 1 = removed
LABELS = [M.label(x) for x in M.configs]
IDX = {lbl: i for i, lbl in enumerate(LABELS)}

cond = M.cond.reset_index(drop=True)
YEARS = cond["year"].values
NY = len(YEARS)


# 1. Factors: same 17 as Update 4 (name, distribution, label) ---------------
def se_from_ci(lo, hi):
    return abs(hi - lo) / (2.0 * 1.96)


coef_specs = [
    ("WTT", "WTT coefficient"),
    ("PITPH", "PITPH coefficient"),
    ("SST", "SST coefficient"),
    ("Upwelling", "upwelling coefficient"),
]
FACT = []
for sp in SPECIES:
    sp_label = sp.capitalize()
    for var, desc in coef_specs:
        est, lo, hi = M.COEF[sp][var]
        FACT.append((f"{sp}_b{var}", stats.norm(est, se_from_ci(lo, hi)), f"{sp_label}: {desc}"))
    v_info = M.val[sp]["v2 (with ocean)"]
    b0_sd = v_info["rmse_logit"] / np.sqrt(len(v_info["fit"]))
    FACT.append((f"{sp}_b0_err", stats.norm(0.0, b0_sd), f"{sp_label}: intercept calibration"))

FACT.append(("v_free_ms", stats.uniform(1.0, 2.0), "Free-flowing velocity (1–3 m/s)"))
FACT.append(("pitph_lambda", stats.uniform(0.0, 1.0), "PITPH split (spill vs equal)"))
for k in DAMS:
    FACT.append((f"Efac_{k}", stats.lognorm(s=0.15), f"Energy error, {k}"))
FACT.append(("mcnary_ft", stats.uniform(335.0, 5.0), "McNary pool (335–340 ft)"))

NAMES = [item[0] for item in FACT]
LAB = {item[0]: item[2] for item in FACT}
K = len(FACT)


def to_values(unit_sample):
    """Unit hypercube -> factor values through each distribution's inverse CDF."""
    return pd.DataFrame({
        name: dist.ppf(unit_sample[:, i]) for i, (name, dist, _) in enumerate(FACT)
    })


# 2. Batched model: S parameter sets -> SAR (S,16,NY) per species and energy lost (S,16,NY) ----
flow = cond[[f"Q_{k}" for k in DAMS]].to_numpy()
pool = M.dams["storage_af"].to_numpy() / (flow * M.AF_PER_KCFS_DAY)
length_m = M.dams["res_length_mi"].values * M.M_PER_MILE
phw = cond[[f"phw_{k}" for k in DAMS]].to_numpy()
wtt_col = cond["WTT_columbia"].values
sst = cond["sstarc_MayJul"].values
upw = cond["upwell_AprMay"].values
pitph = {sp: cond[M.SPECIES[sp][1]].values for sp in SPECIES}


def unit_energy_by_year(mcnary_ft):
    p_daily, _, eta = M.energy(mcnary_ft)
    return p_daily.groupby(p_daily.index.year).mean().loc[YEARS, DAMS].values / eta


U339 = unit_energy_by_year(339.0)
U335 = unit_energy_by_year(335.0)

FITX = {}
FITZ = {}
for sp, (sarcol, phcol) in M.SPECIES.items():
    d = M.val[sp]["v2 (with ocean)"]["fit"]
    FITX[sp] = d[["WTT_LGR_BON_days", phcol, "sstarc_MayJul", "upwell_AprMay"]].values.mean(axis=0)
    FITZ[sp] = M.logit(d[sarcol] / 100.0).mean()


def evaluate(P):
    x = CONFIGS[None, :, None, :]  # (1,16,1,4): sample, configuration, year, dam
    free_days = length_m[None, :] / P["v_free_ms"].values[:, None] / 86400.0  # (S,4) days

    snake3_reach = np.where(x[..., 1:], free_days[:, None, None, 1:], pool[:, 1:])
    wtt = (
        wtt_col[None, None, :]
        + snake3_reach.sum(axis=-1)
        + x[..., 0] * (free_days[:, None, None, 0] - pool[None, None, :, 0])
    )

    lam = P["pitph_lambda"].values[:, None, None, None]
    weights = lam * phw[None, None] + (1.0 - lam) / M.A["n_dams"]
    share = (x * weights).sum(axis=-1)  # (S,16,NY)

    out = {}
    for sp in SPECIES:
        sp_sd = M.sd[sp]
        b_slopes = np.column_stack([
            P[f"{sp}_bWTT"] / sp_sd["WTT_sd"],
            P[f"{sp}_bPITPH"] / sp_sd["PITPH_sd"],
            P[f"{sp}_bSST"] / M.SD_OCEAN["SST"],
            P[f"{sp}_bUpwelling"] / M.SD_OCEAN["Upwelling"],
        ])
        b0 = FITZ[sp] - (b_slopes @ FITX[sp]) + P[f"{sp}_b0_err"].values  # intercept recalibrated
        z = (
            b0[:, None, None]
            + b_slopes[:, 0, None, None] * wtt
            + b_slopes[:, 1, None, None] * pitph[sp][None, None, :] * (1.0 - share)
            + b_slopes[:, 2, None, None] * sst[None, None, :]
            + b_slopes[:, 3, None, None] * upw[None, None, :]
        )
        out[sp] = 100.0 * M.expit(z)

    mc_w = ((P["mcnary_ft"].values - 335.0) / 4.0)[:, None, None]
    efac = np.column_stack([P[f"Efac_{k}"] for k in DAMS])[:, None, :]
    U = (U335 + mc_w * (U339 - U335)) * efac
    mean_total = U.sum(axis=-1).mean(axis=-1)[:, None, None]
    E_dam = U * (M.A["E_total_aMW"] / mean_total)  # total stays 900 aMW

    out["E"] = np.einsum("ck,syk->scy", CONFIGS.astype(float), E_dam)
    return out


def nondominated_batch(sar_mean, e_mean):  # sar_mean, e_mean: (S,16)
    # Compare the 16 options within each sample. Entry [s, i, j] compares j to i.
    f, e = sar_mean[:, None, :], e_mean[:, None, :]
    fi, ei = sar_mean[:, :, None], e_mean[:, :, None]
    no_worse = (f >= fi) & (e <= ei)
    better = (f > fi) | (e < ei)
    return ~(no_worse & better).any(axis=-1)


FULL = IDX["remove LGR+LGS+LMN+IHR"]
KEEP = IDX["keep all"]
OUTPUTS = {  # scalar metrics (decision-relevant), computed from one batched evaluation
    "Y1": "Chinook mean SAR,\nremove all four",
    "Y2": "Chinook SAR gain,\nremove all four",
    "Y3": "Steelhead mean SAR,\nremove LGS+IHR",
    "Y4": "Steelhead SAR gain,\nremove all four",
    "Y5": "Is IHR alone on the\nPareto front? (0/1)",
    "Y6": "Is LGR alone on the\nPareto front? (0/1)",
}


def metrics(sim_out):
    c_mean = sim_out["chinook"].mean(axis=-1)
    s_mean = sim_out["steelhead"].mean(axis=-1)
    e_mean = sim_out["E"].mean(axis=-1)
    nd = nondominated_batch(c_mean, e_mean)

    Y = pd.DataFrame({
        "Y1": c_mean[:, FULL],
        "Y2": c_mean[:, FULL] - c_mean[:, KEEP],
        "Y3": s_mean[:, IDX["remove LGS+IHR"]],
        "Y4": s_mean[:, FULL] - s_mean[:, KEEP],
        "Y5": nd[:, IDX["remove IHR"]].astype(float),
        "Y6": nd[:, IDX["remove LGR"]].astype(float),
    })
    per_year = {
        "chinook": sim_out["chinook"][:, FULL, :] - sim_out["chinook"][:, KEEP, :],  # (S,NY) yearly SAR gain
        "steelhead": sim_out["steelhead"][:, FULL, :] - sim_out["steelhead"][:, KEEP, :],
    }
    return Y, per_year


# check: central factor values reproduce the Update 3 impact matrix
row = {}
for sp in SPECIES:
    for var in ["WTT", "PITPH", "SST", "Upwelling"]:
        row[f"{sp}_b{var}"] = M.COEF[sp][var][0]
    row[f"{sp}_b0_err"] = 0.0
row["v_free_ms"] = 2.0
row["pitph_lambda"] = 1.0
for k in DAMS:
    row[f"Efac_{k}"] = 1.0
row["mcnary_ft"] = 339.0
central = pd.DataFrame([row])[NAMES]

_o = evaluate(central)
_imp = M.imp.set_index("config").loc[LABELS]
assert np.allclose(_o["chinook"][0].mean(axis=-1), _imp["SAR_chinook_mean"])
assert np.allclose(_o["steelhead"][0].mean(axis=-1), _imp["SAR_steelhead_mean"])
assert np.allclose(_o["E"][0].mean(axis=-1), _imp["E_lost_mean_aMW"])

# 3. Sobol method (Saltelli sampling on a scrambled Sobol sequence) ---------
base = qmc.Sobol(d=2 * K, scramble=True, seed=SEED).random_base2(m=M_SOBOL)
A_u = base[:, :K]
B_u = base[:, K:]


def run_u(U):
    P = to_values(U)
    return metrics(evaluate(P))


YA, yrA = run_u(A_u)
YB, yrB = run_u(B_u)
YAB = []
yrAB = []
for i in range(K):
    ABi = A_u.copy()
    ABi[:, i] = B_u[:, i]
    y_i, yr_i = run_u(ABi)
    YAB.append(y_i)
    yrAB.append(yr_i)

N_sobol = len(A_u)


def sobol_indices(fA, fB, fABs, rng=None, nboot=0):
    """fA, fB: (N,); fABs: list of K arrays (N,). Returns S1, ST (K,) and bootstrap CI half-widths."""
    def est(ix):
        a = fA[ix]
        b = fB[ix]
        V = np.var(np.concatenate([a, b]))
        if V == 0:
            return np.zeros(K), np.zeros(K)
        s1 = np.array([np.mean(b * (f[ix] - a)) for f in fABs]) / V  # Saltelli (2010)
        st = np.array([0.5 * np.mean((a - f[ix]) ** 2) for f in fABs]) / V  # Jansen (1999)
        return s1, st

    s1, st = est(np.arange(len(fA)))
    if not nboot:
        return s1, st, None, None
    bs = [est(rng.integers(0, len(fA), len(fA))) for _ in range(nboot)]
    c1 = 1.96 * np.std([item[0] for item in bs], axis=0)
    cT = 1.96 * np.std([item[1] for item in bs], axis=0)
    return s1, st, c1, cT


rng = np.random.default_rng(SEED)
rows = []
for y_code in OUTPUTS:
    s1, st, c1, cT = sobol_indices(YA[y_code].values, YB[y_code].values, [d[y_code].values for d in YAB], rng, N_BOOT)
    for i, n in enumerate(NAMES):
        rows.append({
            "output": y_code,
            "output_label": OUTPUTS[y_code].replace("\n", " "),
            "factor": n,
            "factor_label": LAB[n],
            "S1": s1[i],
            "S1_ci95": c1[i],
            "ST": st[i],
            "ST_ci95": cT[i],
            "interactions": st[i] - s1[i],
        })
SOB = pd.DataFrame(rows)
SOB.round(4).to_csv(os.path.join(OUT, "sobol_indices.csv"), index=False)

# Time-varying: Sobol ST of each year's SAR gain (full removal - keep all), years sorted dry -> wet
tv = []
for sp in SPECIES:
    for j, yr in enumerate(YEARS):
        s1, st, _, _ = sobol_indices(yrA[sp][:, j], yrB[sp][:, j], [d[sp][:, j] for d in yrAB])
        for i, n in enumerate(NAMES):
            tv.append({
                "species": sp,
                "year": int(yr),
                "Q_spring_kcfs": cond["Q_snake_kcfs"][j],
                "factor": n,
                "S1": s1[i],
                "ST": st[i],
                "gain_median": float(np.median(yrA[sp][:, j])),
            })
TV = pd.DataFrame(tv)
TV.round(4).to_csv(os.path.join(OUT, "sobol_by_year.csv"), index=False)

# 4. Regional sensitivity analysis (factor mapping) on a Latin hypercube sample ----
L_u = qmc.LatinHypercube(d=K, seed=SEED).random(N_RSA)
L_P = to_values(L_u)
YL, _ = metrics(evaluate(L_P))
CRIT = {
    "Chinook goal met with all four removed (mean SAR ≥ 2%)": YL["Y1"] >= GOAL,
    "Steelhead goal met with LGS+IHR (mean SAR ≥ 2%)": YL["Y3"] >= GOAL,
    "IHR alone is on the Pareto front": YL["Y5"] > 0.5,
}
rsa = []
for cname, beh in CRIT.items():
    for n in NAMES:
        ks = stats.ks_2samp(L_P.loc[beh, n], L_P.loc[~beh, n])
        rsa.append({
            "criterion": cname,
            "share_behavioural": beh.mean(),
            "factor": n,
            "factor_label": LAB[n],
            "KS": ks.statistic,
            "p_value": ks.pvalue,
            "median_if_met": L_P.loc[beh, n].median(),
            "median_if_not": L_P.loc[~beh, n].median(),
        })
RSA = pd.DataFrame(rsa)
RSA.round(4).to_csv(os.path.join(OUT, "rsa_ks.csv"), index=False)

# conditional probability of meeting the Chinook goal by WTT-coefficient decile (the factor-mapping "rule")
L_P["chinook_goal"] = (YL["Y1"] >= GOAL).values
L_P["steel_goal"] = (YL["Y3"] >= GOAL).values
dec = pd.qcut(L_P["chinook_bWTT"], 10)
cond_prob = L_P.groupby(dec, observed=True).agg(bWTT_mid=("chinook_bWTT", "median"), P_goal=("chinook_goal", "mean"))
cond_prob.round(3).to_csv(os.path.join(OUT, "rsa_chinook_goal_by_WTT_decile.csv"))

ratio = L_P["Efac_IHR"] / L_P["Efac_LGS"]  # IHR energy relative to LGS
ihr_rule = pd.DataFrame({"ratio": ratio, "on_front": YL["Y5"].values > 0.5})
ihr_rule.groupby(pd.qcut(ihr_rule["ratio"], 10), observed=True)["on_front"].mean().round(3).to_csv(
    os.path.join(OUT, "rsa_IHR_front_by_energy_ratio.csv")
)

# 5. Local (OAT) swings around the central case, to compare with the global ranking ----
oat = []
base_y, _ = metrics(evaluate(central))
for n, dist, _ in FACT:
    lo = central.copy()
    hi = central.copy()
    lo[n] = dist.ppf(0.05)
    hi[n] = dist.ppf(0.95)
    ylo, _ = metrics(evaluate(lo))
    yhi, _ = metrics(evaluate(hi))
    for y_code in ["Y1", "Y2", "Y3", "Y4"]:
        oat.append({
            "output": y_code,
            "factor": n,
            "factor_label": LAB[n],
            "low": ylo[y_code][0],
            "high": yhi[y_code][0],
            "central": base_y[y_code][0],
            "swing": abs(yhi[y_code][0] - ylo[y_code][0]),
        })
OAT = pd.DataFrame(oat)
OAT.round(4).to_csv(os.path.join(OUT, "oat_swings.csv"), index=False)

# 6. Figures ----------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
INK = "#333333"
GREY = "#9A9A9A"
RED = "#C44E52"
BLUE = "#4C72B0"
LIGHT = "#B7C7E3"
max_st = SOB.groupby("factor")["ST"].max()
show = [n for n in NAMES if max_st[n] >= 0.03]  # factors that matter somewhere
yy = np.arange(len(show))[::-1]

# S1: Sobol first- and total-order indices, one panel per output
fig, axs = plt.subplots(2, 3, figsize=(13, 8.2), sharey=True)
for ax, y_code in zip(axs.flat, OUTPUTS):
    d = SOB[SOB["output"] == y_code].set_index("factor").loc[show]
    ax.barh(yy, d["ST"], height=0.7, color=LIGHT, label="total-order ST (alone + interactions)")
    ax.barh(yy, d["S1"].clip(lower=0), height=0.36, color=BLUE, label="first-order S1 (alone)")
    ax.errorbar(d["ST"], yy, xerr=d["ST_ci95"], fmt="none", ecolor=INK, lw=0.7, capsize=0)
    for k_, (st, _) in enumerate(zip(d["ST"], d["S1"])):
        if st >= 0.05:
            ax.text(st + 0.03, yy[k_], f"{st:.2f}", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, 1.05)
    ax.set_title(OUTPUTS[y_code], fontsize=9, loc="left")
    ax.grid(axis="x", color="#EEEEEE", lw=0.8)
    ax.set_axisbelow(True)
axs[0, 0].set_yticks(yy)
axs[0, 0].set_yticklabels([LAB[n] for n in show], fontsize=8)
axs[1, 0].set_yticks(yy)
axs[1, 0].set_yticklabels([LAB[n] for n in show], fontsize=8)
axs[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.text(
    0.01,
    0.99,
    f"Sobol indices: which uncertain factors drive each result? (N = {N_sobol:,}, {N_sobol * (K + 2):,} model runs, "
    "bars = bootstrap 95% CI)",
    fontsize=10,
    va="top",
)
hidden = [LAB[n] for n in NAMES if n not in show]
fig.text(
    0.01,
    0.962,
    "Factor prioritization: largest S1.  Factor fixing: ST ≈ 0 means the factor can be set to its "
    "central value.  ST − S1 = interactions.\nST < 0.03 for every output (not shown, can be fixed): "
    + "; ".join(hidden) + ".",
    fontsize=8,
    color="#666666",
    va="top",
)
fig.tight_layout(rect=(0, 0, 1, 0.925))
fig.savefig(os.path.join(OUT, "figS1_sobol.png"), dpi=200)
plt.close()

# S2: Regional sensitivity analysis (factor mapping)
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.15]})
beh = L_P["chinook_goal"]
ax = axs[0]
for mask, col, lab in [(beh, BLUE, "goal met"), (~beh, RED, "goal not met")]:
    v_sorted = np.sort(L_P.loc[mask, "chinook_bWTT"])
    ax.plot(v_sorted, np.linspace(0, 1, len(v_sorted)), c=col, lw=2, label=f"{lab} ({mask.mean():.0%})")
ax.set_xlabel("Chinook WTT coefficient (standardized)")
ax.set_ylabel("Cumulative share of samples")
ks = RSA[(RSA["criterion"].str.startswith("Chinook")) & (RSA["factor"] == "chinook_bWTT")]["KS"].iloc[0]
ax.set_title(f"CDFs split by outcome (KS = {ks:.2f})", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left", title="Chinook 2% with all four removed", title_fontsize=8)

ax = axs[1]
ax.scatter(L_P.loc[~beh, "chinook_bWTT"], L_P.loc[~beh, "chinook_bPITPH"], s=4, c=RED, alpha=0.35, lw=0, label="goal not met")
ax.scatter(L_P.loc[beh, "chinook_bWTT"], L_P.loc[beh, "chinook_bPITPH"], s=4, c=BLUE, alpha=0.35, lw=0, label="goal met")
ax.scatter(M.COEF["chinook"]["WTT"][0], M.COEF["chinook"]["PITPH"][0], marker="X", s=80, c=INK, label="CSS estimate")
ax.set_xlabel("Chinook WTT coefficient")
ax.set_ylabel("Chinook PITPH coefficient")
ax.set_title("Where in factor space is the goal met?", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8, markerscale=2, loc="lower left")

ax = axs[2]
top = RSA.groupby("factor")["KS"].max().sort_values(ascending=False).index[:8][::-1]
bar_h = 0.26
for j, (cname, col) in enumerate(zip(CRIT, [BLUE, "#55A868", INK])):
    d = RSA[RSA["criterion"] == cname].set_index("factor").loc[top]
    ax.barh(np.arange(len(top)) + (1 - j) * bar_h, d["KS"], height=bar_h - 0.03, color=col, label=cname.replace(" (mean SAR ≥ 2%)", ""))
ax.set_yticks(np.arange(len(top)))
ax.set_yticklabels([LAB[n] for n in top], fontsize=8)
ax.set_xlabel("KS distance (0 = no influence, 1 = fully separates)")
ax.set_xlim(0, 1)
ax.set_title("Factor mapping: KS distance for three questions", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figS2_rsa_factor_mapping.png"), dpi=200)
plt.close()

# S3: time-varying sensitivity, years sorted from dry to wet spring (Herman et al. 2013 style)
order = cond.sort_values("Q_snake_kcfs").reset_index(drop=True)
fig, axs = plt.subplots(3, 1, figsize=(13, 8.6), gridspec_kw={"height_ratios": [0.9, 2.2, 2.2]}, sharex=True)
axs[0].bar(np.arange(NY), order["Q_snake_kcfs"], color=GREY, width=0.8)
axs[0].set_ylabel("Spring flow\nat LGR (kcfs)")
axs[0].set_title(
    "Sensitivity changes with water availability: Sobol total-order index of each year's SAR gain (remove all four − keep all), years sorted dry → wet",
    fontsize=10,
    loc="left",
)
im = None
for ax, sp in zip(axs[1:], SPECIES):
    d = TV[TV["species"] == sp].pivot(index="factor", columns="year", values="ST")
    fac = [n for n in NAMES if d.loc[n].max() >= 0.05]
    M_ = d.loc[fac, order["year"].values].values
    im = ax.imshow(M_, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(fac)))
    ax.set_yticklabels([LAB[n] for n in fac], fontsize=8)
    for (r_, c_), v_cell in np.ndenumerate(M_):
        if v_cell >= 0.15:
            ax.text(c_, r_, f"{v_cell:.1f}", ha="center", va="center", fontsize=6.5, color="white" if v_cell > 0.6 else INK)
    for sp_line in ax.spines.values():
        sp_line.set_visible(False)
    ax.set_title(f"{sp.capitalize()}", fontsize=9, loc="left")
axs[2].set_xticks(range(NY))
axs[2].set_xticklabels(order["year"].values, rotation=90, fontsize=7.5)
axs[2].set_xlabel("Year (driest spring on the left, wettest on the right)")
cb = fig.colorbar(im, ax=axs.tolist(), shrink=0.45, pad=0.01, anchor=(0, 0.25))
cb.set_label("Total-order index ST")
fig.savefig(os.path.join(OUT, "figS3_time_varying.png"), dpi=200, bbox_inches="tight")
plt.close()

# S4: local (OAT) vs global for the Chinook and steelhead SAR gain
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, y_code in zip(axs, ["Y2", "Y4"]):
    d = OAT[OAT["output"] == y_code].sort_values("swing").tail(6)
    c0 = d["central"].iloc[0]
    yy2 = np.arange(len(d))
    ax.barh(yy2, d["high"] - c0, left=c0, color=BLUE, height=0.6, label="factor at its 95th percentile (higher value)")
    ax.barh(yy2, d["low"] - c0, left=c0, color=RED, height=0.6, label="factor at its 5th percentile (lower value)")
    ax.axvline(c0, color=INK, lw=1)
    st = SOB[SOB["output"] == y_code].set_index("factor")["ST"]
    ax.set_yticks(yy2)
    ax.set_yticklabels([f"{LAB[n]}   [global ST {st[n]:.2f}]" for n in d["factor"]], fontsize=8)
    ax.set_xlabel(OUTPUTS[y_code].replace("\n", " ") + " (percentage points)")
    ax.set_title(f"Local one-at-a-time swings around the central case ({c0:.2f})", fontsize=9, loc="left")
    ax.grid(axis="x", color="#EEEEEE", lw=0.8)
    ax.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figS4_local_vs_global.png"), dpi=200)
plt.close()

# 7. Print ------------------------------------------------------------------
pd.set_option("display.width", 250)
print("N runs Sobol:", N_sobol * (K + 2))
print(SOB.pivot(index="factor_label", columns="output", values="ST").round(3).to_string())
print(SOB.pivot(index="factor_label", columns="output", values="S1").round(3).to_string())
print("sum S1:", SOB.groupby("output")["S1"].sum().round(3).to_dict())
print(
    RSA.sort_values(["criterion", "KS"], ascending=[True, False])
    .groupby("criterion")
    .head(4)[["criterion", "share_behavioural", "factor", "KS", "median_if_met", "median_if_not"]]
    .round(3)
    .to_string()
)
print(cond_prob.round(3).to_string())
print(ihr_rule.groupby(pd.qcut(ihr_rule["ratio"], 10), observed=True)["on_front"].mean().round(3).to_string())
for sp in SPECIES:
    d = TV[TV["species"] == sp]
    dry = d[d["Q_spring_kcfs"] <= cond["Q_snake_kcfs"].quantile(1.0 / 3.0)].groupby("factor")["ST"].mean()
    wet = d[d["Q_spring_kcfs"] >= cond["Q_snake_kcfs"].quantile(2.0 / 3.0)].groupby("factor")["ST"].mean()
    print(sp, pd.DataFrame({"dry": dry, "wet": wet}).query("dry > 0.03 or wet > 0.03").round(3).to_string())
print(OAT.pivot(index="factor_label", columns="output", values="swing").round(3).to_string())
