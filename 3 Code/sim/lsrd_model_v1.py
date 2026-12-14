"""
CEE 4200 - Planning dam removal on the lower Snake River
Simulation + optimization prototype (Update 3)
Gabriel Maurad & Daniel Guevara

MODEL CHAIN (run for every configuration x and every year y, 1994-2021)
x = (x_LGR, x_LGS, x_LMN, x_IHR), x_i = 1 if dam i is removed -> 16 configurations
1. Hydraulic module : WTT_y(x) = water transit time, LGR -> BON (days)
PITPH_y(x)= powerhouse passages, LGR -> BON (0..8)
2. Fish module : logit(SAR) = b0 + b1*WTT + b2*PITPH (form: CSS 2021, Eq. 2.3)
b1, b2 = CSS 2021 Fig. 2.10 standardized coefficients / pooled SD
b0 = calibrated so the keep-all case matches observed Snake SARs
3. Hydropower module: E_lost_y(x) = sum_i x_i * E_i * (water-availability index)_y
OBJECTIVES
J1(x) = mean SAR over all years (maximize) J2(x) = mean energy lost (minimize)
OPTIMIZATION
exhaustive search (16 options) -> Pareto screening -> epsilon-constraint
(+ binary integer program check with scipy.optimize.milp, Lecture 12)

Run: python3 lsrd_model_v1.py (inputs in ./data, outputs in ./out; this overwrites the version 2 results there)
"""
import itertools
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

# 0. Assumptions (one place, so they can be tested) -------------------------
A = {
    "Q_snake_mean_kcfs": 100.0,     # mean Apr15-May31 Snake flow at LGR  (ASSUMPTION -> replace with DART)
    "v_free_ms": 2.0,               # free-flowing velocity after removal  (ASSUMPTION, tested 1-3 m/s)
    "E_total_aMW": 900.0,           # average energy of the four dams       (LSRD report, 2022)
    "energy_elasticity": 0.672,     # E ~ Q^b, from Little Goose FY2011 vs FY2015 generation
    "n_dams": 8,                    # dams counted in CSS PITPH (LGR..BON)
    "fit_years": (1994, 2018),      # Snake SAR record used (2019 incomplete in CSS 2021)
    "css_years": (2000, 2017),      # years used by the CSS Chapter 2 model (so 1994-99 & 2018 are out-of-sample)
    "sar_goal_pct": 2.0,            # NPCC minimum SAR objective
}

# CSS 2021 Fig. 2.10, SAR panel: model-averaged standardized coefficients (95% CI), measured from figure
CSS_STD = {
    "chinook": {"WTT": (-0.60, -0.86, -0.34), "PITPH": (-0.24, -0.48, 0.00)},
    "steelhead": {"WTT": (-1.12, -1.59, -0.66), "PITPH": (-0.11, -0.42, 0.21)},
}

AF_PER_KCFS_DAY = 1983.47
M_PER_MILE = 1609.34
DAMS = ["LGR", "LGS", "LMN", "IHR"]
SPECIES = {
    "chinook": ("SAR_chinook_pct", "PITPH_chinook"),
    "steelhead": ("SAR_steelhead_pct", "PITPH_steelhead"),
}


def logit(p):
    return np.log(p / (1.0 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-z))


# 1. Data -------------------------------------------------------------------
yr = pd.read_csv(os.path.join(HERE, "data", "yearly_conditions.csv"))
dams = pd.read_csv(os.path.join(HERE, "data", "dams.csv")).set_index("dam").loc[DAMS]
with open(os.path.join(HERE, "data", "css_pooled_sd.json"), encoding="utf-8") as f:
    sd = json.load(f)


# 2. Fish module ------------------------------------------------------------
def ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ b
    dof = len(y) - X1.shape[1]
    rss = float(resid @ resid)
    cov = (rss / dof) * np.linalg.inv(X1.T @ X1)
    se = np.sqrt(np.diag(cov))
    centered = y - y.mean()
    r2 = 1 - rss / float(centered @ centered)
    return b, se, r2


fish = {}
for sp, (sarcol, phcol) in SPECIES.items():
    d = yr[yr["year"].between(*A["fit_years"])].dropna(subset=[sarcol]).copy()
    d["z"] = logit(d[sarcol] / 100.0)

    # (a) Diagnostic: Snake-only regression (shows why we do not rely on it)
    bA, seA, r2A = ols(d[["WTT_LGR_BON_days", phcol]].values, d["z"].values)

    # (b) Model used: CSS multi-population coefficients converted to real units
    def coefs(level):  # level 0 = estimate, 1 = lower CI bound (strong effect), 2 = upper CI bound (weak effect)
        w = CSS_STD[sp]["WTT"][level] / sd[sp]["WTT_sd"]
        p = CSS_STD[sp]["PITPH"][level] / sd[sp]["PITPH_sd"]
        b0 = float((d["z"] - w * d["WTT_LGR_BON_days"] - p * d[phcol]).mean())     # calibrate intercept
        return np.array([b0, w, p])

    variants = {"central": coefs(0), "strong": coefs(1), "weak": coefs(2)}
    b = variants["central"]
    d["pred"] = 100.0 * expit(b[0] + b[1] * d["WTT_LGR_BON_days"] + b[2] * d[phcol])
    oos = ~d["year"].between(*A["css_years"])
    zp = logit(d["pred"] / 100.0)

    r_oos = float(np.corrcoef(zp[oos], d.loc[oos, "z"])[0, 1]) if oos.sum() > 2 else np.nan
    fish[sp] = {
        "beta": b,
        "variants": variants,
        "phcol": phcol,
        "sarcol": sarcol,
        "data": d,
        "snake_only": {"b": bA.tolist(), "se": seA.tolist(), "R2": float(r2A)},
        "corr_all": float(np.corrcoef(zp, d["z"])[0, 1]),
        "corr_oos": r_oos,
        "oos_years": d.loc[oos, "year"].tolist(),
        "rmse_logit": float(np.sqrt(np.mean((zp - d["z"]) ** 2))),
    }


# 3. Hydraulic module -------------------------------------------------------
def pool_days(q_kcfs, dam_code):
    return dams.loc[dam_code, "storage_af"] / (q_kcfs * AF_PER_KCFS_DAY)


def free_days(dam_code, v_free):
    return dams.loc[dam_code, "res_length_mi"] * M_PER_MILE / v_free / 86400.0


def build_conditions(Qbar):
    s = yr.copy()
    s["Q_snake_kcfs"] = Qbar * s["WTT_LGR_BON_days"].mean() / s["WTT_LGR_BON_days"]   # WTT ~ V/Q
    s["WTT_snake3"] = sum(pool_days(s["Q_snake_kcfs"], k) for k in DAMS[1:])
    s["WTT_columbia"] = s["WTT_LGR_BON_days"] - s["WTT_snake3"]          # McNary..Bonneville pools
    assert (s["WTT_columbia"] > 0).all()

    raw_idx = (s["Q_snake_kcfs"] / Qbar) ** A["energy_elasticity"]
    s["energy_index"] = raw_idx / raw_idx.mean()
    return s


def hydraulics(x, r, phcol, v_free):
    """Water transit time and powerhouse passages for configuration x in year r.
    CSS WTT covers the LGS..BON pools; removing LGR additionally drains Lower Granite pool,
    which the CSS index (starting at the LGR tailrace) leaves out, so it is added as a change."""
    xi = dict(zip(DAMS, x))
    wtt = r["WTT_columbia"] + sum(
        free_days(k, v_free) if xi[k] else pool_days(r["Q_snake_kcfs"], k)
        for k in DAMS[1:]
    )
    # CSS starts at the LGR tailrace, so only the change in its pool time counts.
    if xi["LGR"]:
        wtt += free_days("LGR", v_free) - pool_days(r["Q_snake_kcfs"], "LGR")
    pitph = r[phcol] * (1.0 - sum(xi.values()) / A["n_dams"])      # equal powerhouse share per dam
    return wtt, pitph


# 4. Hydropower module: 900 aMW split by (turbine capacity x head)  ~  eta*rho*g*Q*H ----
wgt = dams["hyd_cap_kcfs"] * dams["head_ft"]
dams["E_mean_aMW"] = A["E_total_aMW"] * wgt / wgt.sum()

# 5. Simulation: 16 configurations x every year -----------------------------
configs = list(itertools.product([0, 1], repeat=4))


def config_label(x):
    removed = [d for d, flag in zip(DAMS, x) if flag]
    return "remove " + "+".join(removed) if removed else "keep all"


def simulate(fish_variant="central", Qbar=A["Q_snake_mean_kcfs"], v_free=A["v_free_ms"]):
    s = build_conditions(Qbar)
    energy_by_dam = dams["E_mean_aMW"].to_numpy()
    capacity = dams["nameplate_MW"].to_numpy()
    frames = []
    for x in configs:
        annual = pd.DataFrame({
            "config": config_label(x),
            "n_removed": sum(x),
            "year": s["year"].astype(int),
            "Q_snake_kcfs": s["Q_snake_kcfs"],
        })
        for sp, (_, phcol) in SPECIES.items():
            b = fish[sp]["variants"][fish_variant]
            wtt, ph = hydraulics(x, s, phcol, v_free)
            annual[f"WTT_{sp}"] = wtt
            annual[f"PITPH_{sp}"] = ph
            annual[f"SAR_{sp}_pct"] = 100 * expit(b[0] + b[1] * wtt + b[2] * ph)
        annual["E_lost_aMW"] = (energy_by_dam * x).sum() * s["energy_index"]
        annual["Cap_lost_MW"] = capacity @ x
        frames.append(annual)
    return pd.concat(frames, ignore_index=True), s


def pareto_flags(df, fish_col, energy_col="E_lost_mean_aMW"):
    sar = df[fish_col].to_numpy()
    loss = df[energy_col].to_numpy()
    # Each row compares one option with all 16, including itself.
    no_worse = (sar >= sar[:, None]) & (loss <= loss[:, None])
    better = (sar > sar[:, None]) | (loss < loss[:, None])
    return ~(no_worse & better).any(axis=1)


def impact_matrix(res, s):
    dry_cutoff = s["Q_snake_kcfs"].quantile(0.25)
    imp = (
        res.groupby(["config", "n_removed"])
        .agg(
            SAR_chinook_mean=("SAR_chinook_pct", "mean"),
            SAR_steelhead_mean=("SAR_steelhead_pct", "mean"),
            E_lost_mean_aMW=("E_lost_aMW", "mean"),
            Cap_lost_MW=("Cap_lost_MW", "first"),
            WTT_mean=("WTT_chinook", "mean"),
            PITPH_mean=("PITPH_chinook", "mean"),
            rel_chinook_ge2=("SAR_chinook_pct", lambda v: (v >= A["sar_goal_pct"]).mean()),
            rel_steelhead_ge2=("SAR_steelhead_pct", lambda v: (v >= A["sar_goal_pct"]).mean()),
        )
        .reset_index()
    )
    dry_mean = res[res["Q_snake_kcfs"] <= dry_cutoff].groupby("config")["SAR_chinook_pct"].mean()
    imp = imp.merge(dry_mean.rename("SAR_chinook_dry_years"), on="config")
    base = imp[imp["config"] == "keep all"].iloc[0]
    for sp in SPECIES:
        col = f"SAR_{sp}_mean"
        imp[f"SAR_{sp}_change_pct"] = 100.0 * (imp[col] / base[col] - 1.0)
    imp["E_lost_pct"] = 100.0 * imp["E_lost_mean_aMW"] / A["E_total_aMW"]
    imp["pareto_chinook"] = pareto_flags(imp, "SAR_chinook_mean")
    imp["pareto_steelhead"] = pareto_flags(imp, "SAR_steelhead_mean")
    return imp.sort_values("E_lost_mean_aMW").reset_index(drop=True)


res, cond = simulate()
imp = impact_matrix(res, cond)
res.to_csv(os.path.join(OUT, "simulation_all_years.csv"), index=False)
imp.to_csv(os.path.join(OUT, "impact_matrix.csv"), index=False)

# 6. Optimization: epsilon-constraint (enumeration) + binary integer program check ----
eps_rows = []
for tgt in np.sort(imp["SAR_chinook_mean"].unique()):          # each configuration's SAR as a target
    feas = imp[imp["SAR_chinook_mean"] >= tgt - 1e-12]
    best = feas.sort_values(["E_lost_mean_aMW", "SAR_chinook_mean"], ascending=[True, False]).iloc[0]  # tie -> more fish
    eps_rows.append({
        "SAR_target_pct": round(tgt, 3),
        "best_config": best["config"],
        "E_lost_aMW": round(best["E_lost_mean_aMW"], 1),
        "SAR_pct": round(best["SAR_chinook_mean"], 3),
    })
eps = pd.DataFrame(eps_rows).drop_duplicates("best_config", keep="first")
eps.to_csv(os.path.join(OUT, "epsilon_constraint.csv"), index=False)

# BIP: under average conditions logit(SAR) = z0 + sum_i a_i x_i is LINEAR in x (WTT, PITPH are sums over dams)
avg = cond.mean(numeric_only=True)
bC = fish["chinook"]["beta"]


def v1_logit_sar(x_cfg):
    wtt, ph = hydraulics(x_cfg, avg, "PITPH_chinook", A["v_free_ms"])
    return bC[0] + bC[1] * wtt + bC[2] * ph


z0 = v1_logit_sar((0, 0, 0, 0))
a_slopes = np.array([v1_logit_sar(x) - z0 for x in np.eye(len(DAMS), dtype=int)])
assert abs(v1_logit_sar((1, 1, 1, 1)) - (z0 + a_slopes.sum())) < 1e-9          # linearity check

milp_rows = []
for tgt in np.round(np.linspace(100.0 * expit(z0) + 0.01, 100.0 * expit(z0 + a_slopes.sum()), 6), 3):
    res_milp = milp(
        c=dams["E_mean_aMW"].values,
        constraints=[LinearConstraint(a_slopes[None, :], logit(tgt / 100.0) - z0, np.inf)],
        integrality=np.ones(4),
        bounds=Bounds(0, 1),
    )
    chosen = np.rint(res_milp.x).astype(int)
    milp_rows.append({
        "SAR_target_pct": float(tgt),
        "config": config_label(chosen),
        "E_lost_aMW": round(float(res_milp.fun), 1),
    })
milp_df = pd.DataFrame(milp_rows)
milp_df.to_csv(os.path.join(OUT, "milp_epsilon_check.csv"), index=False)

# 7. Uncertainty: rerun with weak/strong fish effects, flow and free-flow velocity assumptions ----
unc_scenarios = [
    ("central", {}),
    ("fish effect weak", {"fish_variant": "weak"}),
    ("fish effect strong", {"fish_variant": "strong"}),
    ("v_free 1 m/s", {"v_free": 1.0}),
    ("v_free 3 m/s", {"v_free": 3.0}),
    ("mean flow 80 kcfs", {"Qbar": 80.0}),
    ("mean flow 120 kcfs", {"Qbar": 120.0}),
]
scenario_cols = ["config", "SAR_chinook", "SAR_steelhead", "E_lost", "pareto_chinook"]
unc = []
for name, kw in unc_scenarios:
    results = imp if name == "central" else impact_matrix(*simulate(**kw))
    table = results.rename(columns={
        "SAR_chinook_mean": "SAR_chinook", "SAR_steelhead_mean": "SAR_steelhead", "E_lost_mean_aMW": "E_lost"
    })[scenario_cols]
    table.insert(0, "scenario", name)
    unc.append(table)
unc = pd.concat(unc, ignore_index=True)
unc.to_csv(os.path.join(OUT, "uncertainty_runs.csv"), index=False)

# 8. Hydropower validation --------------------------------------------------
def modeled_TWh(dam, year):
    e_idx = cond.set_index("year")["energy_index"][year]
    return dams.loc[dam, "E_mean_aMW"] * e_idx * 8.76 / 1000.0


hydro_check = pd.DataFrame([
    {"check": "Little Goose FY2011", "observed_TWh": 2.90, "modeled_TWh": modeled_TWh("LGS", 2011)},
    {"check": "Little Goose FY2015", "observed_TWh": 1.77, "modeled_TWh": modeled_TWh("LGS", 2015)},
    {"check": "Lower Monumental FY2011", "observed_TWh": 3.38, "modeled_TWh": modeled_TWh("LMN", 2011)},
    {"check": "Ice Harbor long-term mean", "observed_TWh": 1.341, "modeled_TWh": dams.loc["IHR", "E_mean_aMW"] * 8.76 / 1000.0},
    {"check": "All four, long-term mean (LSRD)", "observed_TWh": 7.884, "modeled_TWh": dams["E_mean_aMW"].sum() * 8.76 / 1000.0},
])
hydro_check["error_pct"] = 100.0 * (hydro_check["modeled_TWh"] / hydro_check["observed_TWh"] - 1.0)
hydro_check.round(2).to_csv(os.path.join(OUT, "hydropower_check.csv"), index=False)

# 9. Figures ----------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {
    "keep all": "#333333",
    "remove IHR": "#4C72B0",
    "remove LGR": "#55A868",
    "remove LGS+LMN": "#DD8452",
    "remove LGR+LGS+LMN+IHR": "#C44E52",
}

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
for ax, sp in zip(axs, SPECIES):
    d = fish[sp]["data"]
    oos = (d["year"] < 2000) | (d["year"] > 2017)
    ax.plot(d["year"], d[fish[sp]["sarcol"]], "o-", c="#333333", ms=4, label="observed (CSS)")
    ax.plot(d["year"], d["pred"], "s--", c="#4C72B0", ms=4, label="model, keep all dams")
    ax.scatter(
        d.loc[oos, "year"],
        d.loc[oos, "pred"],
        s=70,
        facecolors="none",
        edgecolors="#C44E52",
        label="not used by CSS fit (out-of-sample)",
    )
    ax.set_title(f"Wild {sp}, in-river fish: r = {fish[sp]['corr_all']:.2f}")
    ax.set_ylabel("In-river SAR, LGR→GRA (%)")
    ax.set_ylim(0, d[[fish[sp]["sarcol"], "pred"]].max().max() * 1.45)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_fish_validation.png"), dpi=200)
plt.close()

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for c, col in COL.items():
    s_ = res[res["config"] == c].sort_values("Q_snake_kcfs")
    axs[0].plot(s_["Q_snake_kcfs"], s_["SAR_chinook_pct"], "o-", ms=3, c=col, label=c)
    axs[1].plot(s_["Q_snake_kcfs"], s_["E_lost_aMW"], "o-", ms=3, c=col, label=c)
axs[0].axhline(2, color="grey", ls=":", lw=1)
axs[0].set_ylabel("Predicted Chinook SAR (%)")
axs[1].set_ylabel("Energy lost (aMW)")
for ax in axs:
    ax.set_xlabel("Spring Snake River flow (kcfs)  →  wetter")
axs[0].set_title("Fish survival vs water availability (1994–2021)")
axs[1].set_title("Hydropower loss vs water availability")
axs[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_vs_water_availability.png"), dpi=200)
plt.close()

fig, ax = plt.subplots(figsize=(8, 5.2))
dom = imp[~imp["pareto_chinook"]]
nd = imp[imp["pareto_chinook"]].sort_values("E_lost_mean_aMW")
ax.scatter(dom["E_lost_mean_aMW"], dom["SAR_chinook_mean"], c="#BBBBBB", s=40, label="dominated")
ax.plot(nd["E_lost_mean_aMW"], nd["SAR_chinook_mean"], "o-", c="#C44E52", ms=7, label="non-dominated (Pareto)")
for _, r in imp.iterrows():
    if r["pareto_chinook"]:      # label the Pareto options; dominated ones stay unlabeled grey
        below = r["config"] in ("remove LGR+LGS", "remove LGR+LGS+LMN", "remove LGS", "remove LGR+LGS+LMN+IHR")
        ax.annotate(
            r["config"],
            (r["E_lost_mean_aMW"], r["SAR_chinook_mean"]),
            fontsize=8,
            xytext=(8, -12) if below else (-8, 6),
            textcoords="offset points",
            ha="left" if below else "right",
            color="#C44E52",
        )
ax.set_xlim(-60, 1080)
ax.set_xlabel("Mean energy lost (aMW)")
ax.set_ylabel("Mean predicted Chinook SAR (%)")
ax.set_title("Trade-off across the 16 configurations")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_pareto.png"), dpi=200)
plt.close()

# 10. Summary to screen / json ----------------------------------------------
fish_summary = {}
for sp, f_item in fish.items():
    fish_summary[sp] = {
        "b0": float(f_item["beta"][0]),
        "b_WTT_per_day": float(f_item["beta"][1]),
        "b_PITPH_per_passage": float(f_item["beta"][2]),
        "weak": f_item["variants"]["weak"].round(4).tolist(),
        "strong": f_item["variants"]["strong"].round(4).tolist(),
        "corr_all": f_item["corr_all"],
        "corr_out_of_sample": f_item["corr_oos"],
        "oos_years": f_item["oos_years"],
        "rmse_logit": f_item["rmse_logit"],
        "snake_only_regression": f_item["snake_only"],
    }

summary = {
    "assumptions": A,
    "dam_energy_aMW": dams["E_mean_aMW"].round(1).to_dict(),
    "fish": fish_summary,
}

with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=float)

pd.set_option("display.width", 220)
print(json.dumps(summary["fish"], indent=1, default=float))
imp_cols_v1 = [
    "config", "SAR_chinook_mean", "SAR_chinook_change_pct", "SAR_steelhead_mean",
    "SAR_steelhead_change_pct", "E_lost_mean_aMW", "Cap_lost_MW", "WTT_mean",
    "rel_chinook_ge2", "rel_steelhead_ge2", "pareto_chinook", "pareto_steelhead",
]
print(imp[imp_cols_v1].round(2).to_string())
print(eps.to_string())
print(milp_df.to_string())
print(hydro_check.round(2).to_string())
print(unc.pivot_table(index="config", columns="scenario", values="pareto_chinook", aggfunc="first").to_string())
