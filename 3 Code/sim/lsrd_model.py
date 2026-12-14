"""
CEE 4200 - Planning dam removal on the lower Snake River
Simulation + optimization model, version 2 (Update 3, now driven by DART data)
Gabriel Maurad & Daniel Guevara

MODEL CHAIN (run for every configuration x and every year y, 1994-2021)
x = (x_LGR, x_LGS, x_LMN, x_IHR), x_i = 1 if dam i is removed -> 16 configurations
1. Hydraulic module : WTT_y(x) water transit time LGR -> BON (days), pool volume / real spring flow
PITPH_y(x) powerhouse passages LGR -> BON, each dam's share set by its spring spill
2. Fish module : logit(SAR) = b0 + b1*WTT + b2*PITPH + b3*SST + b4*UPW (CSS 2021, Eq. 2.3)
b1..b4 = CSS Fig. 2.10 standardized coefficients / SD of each variable
b0 = calibrated so the keep-all case matches observed Snake in-river SARs
3. Hydropower module: P_i,t = eta * rho * g * Q_turb,i,t * H_i,t (daily, DART outflow - spill, forebay levels)
E_i,y = mean of P_i,t over year y (aMW); E_lost_y(x) = sum_i x_i * E_i,y
eta set once so the four dams average the reported 900 aMW
OBJECTIVES
J1(x) = mean SAR over all years (maximize) J2(x) = mean energy lost (minimize)
OPTIMIZATION
exhaustive search (16 options) -> Pareto screening -> epsilon-constraint
(+ binary integer program check with scipy.optimize.milp, Lecture 12)
VALIDATION
fish: CSS in-river SARs (calibration) + DART PIT-tag SARs, with 2019-2021 as new test years
hydropower: modeled fiscal-year generation vs reported values

Run: python3 prep_dart.py <raw DART folder> data (once) then python3 lsrd_model.py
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
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

# 0. Assumptions (one place, so they can be tested) -------------------------
A = {
    "v_free_ms": 2.0,              # free-flowing velocity after removal       (ASSUMPTION, tested 1-3 m/s)
    "E_total_aMW": 900.0,          # average energy of the four dams            (LSRD report, 2022) -> sets eta
    "mcnary_pool_ft": 339.0,       # McNary forebay = Ice Harbor tailwater      (ASSUMPTION, tested 335 ft)
    "n_dams": 8,                   # dams counted in CSS PITPH (LGR..BON)
    "spring": ("04-15", "05-31"),  # CSS spring migration window
    "fit_years": (1994, 2018),     # CSS in-river SAR record used for calibration (2019 incomplete in CSS 2021)
    "css_years": (2000, 2017),     # years the CSS Chapter 2 model was fit on (1994-99 & 2018 are out-of-sample)
    "test_years": (2019, 2021),    # new years: DART SARs the model has never seen
    "sar_goal_pct": 2.0,           # NPCC minimum SAR objective (4% = average goal)
}

with open(os.path.join(DATA, "css_fig210_SAR_coefs.json"), encoding="utf-8") as f:
    COEF = json.load(f)  # {species: {var: [est, lo, hi]}}

AF_PER_KCFS_DAY = 1983.47
M_PER_MILE = 1609.34
KCFS_TO_CMS = 28316.8 / 1000.0
FT_TO_M = 0.3048
RHO_G = 1000.0 * 9.81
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
yr = pd.read_csv(os.path.join(DATA, "yearly_conditions.csv"))  # CSS: WTT, PITPH, SARs
dams = pd.read_csv(os.path.join(DATA, "dams.csv")).set_index("dam").loc[DAMS]  # volumes, lengths, MW
with open(os.path.join(DATA, "css_pooled_sd.json"), encoding="utf-8") as f:
    sd = json.load(f)  # CSS pooled SD of WTT, PITPH

daily = pd.read_csv(os.path.join(DATA, "dart_dam_daily.csv"), parse_dates=["date"])
daily["dam"] = daily["dam"].replace({"LWG": "LGR"})  # DART code for Lower Granite
ocean = pd.read_csv(os.path.join(DATA, "ocean_yearly.csv")).set_index("year")  # upwelling, SSTarc
dart_sar = {
    sp: pd.read_csv(os.path.join(DATA, f"dart_sar_{sp}.csv"))
    for sp in SPECIES
}

# spring (Apr 15 - May 31) flow and spill at each dam
mmdd = daily["date"].dt.strftime("%m-%d")
spr = daily[(mmdd >= A["spring"][0]) & (mmdd <= A["spring"][1])]
g = spr.groupby([spr["date"].dt.year.rename("year"), "dam"])[["outflow_kcfs", "spill_kcfs"]].mean()
Qspr = g["outflow_kcfs"].unstack()[DAMS]
spill_frac = (g["spill_kcfs"] / g["outflow_kcfs"]).unstack()[DAMS]

# 2. Hydropower module: daily eta*rho*g*Q*H from DART -----------------------
fb = daily.pivot(index="date", columns="dam", values="forebay_ft")[DAMS]
outflow = daily.pivot(index="date", columns="dam", values="outflow_kcfs")[DAMS]
spill = daily.pivot(index="date", columns="dam", values="spill_kcfs")[DAMS]
q_turb = (outflow - spill).clip(lower=0.0)


def energy(mcnary_ft=A["mcnary_pool_ft"]):
    """Daily power (MW) per dam. Head = own forebay - next dam's forebay (McNary pool for Ice Harbor)."""
    tail = pd.DataFrame(
        {"LGR": fb["LGS"], "LGS": fb["LMN"], "LMN": fb["IHR"], "IHR": mcnary_ft},
        index=fb.index,
    )
    head_ft = fb - tail
    assert (head_ft > 50).all().all()
    p_unit = RHO_G * (q_turb * KCFS_TO_CMS) * (head_ft * FT_TO_M) / 1e6  # MW with eta = 1
    eta = A["E_total_aMW"] / p_unit.sum(axis=1).mean()  # calibrate to 900 aMW
    return eta * p_unit, head_ft, eta


P, HEAD, ETA = energy()

# 3. Yearly conditions table ------------------------------------------------
def pool_wtt_days(q_kcfs, dam_code):
    return dams.loc[dam_code, "storage_af"] / (q_kcfs * AF_PER_KCFS_DAY)


def free_wtt_days(dam_code, v_free):
    return dams.loc[dam_code, "res_length_mi"] * M_PER_MILE / v_free / 86400.0


def build_conditions(P_mw):
    s = (
        yr.set_index("year")
        .join(Qspr.add_prefix("Q_"))
        .join(spill_frac.add_prefix("spill_"))
        .join(ocean)
    )
    s = s.join(P_mw.groupby(P_mw.index.year).mean().add_prefix("E_"))  # aMW per dam per year
    s["Q_snake_kcfs"] = s["Q_LGR"]  # spring flow at Lower Granite

    s["WTT_snake3"] = sum(pool_wtt_days(s[f"Q_{k}"], k) for k in DAMS[1:])
    s["WTT_columbia"] = s["WTT_LGR_BON_days"] - s["WTT_snake3"]  # McNary..Bonneville pools
    assert (s["WTT_columbia"] > 0).all()

    # PITPH share of each Snake dam: proportional to the share of its spring flow NOT spilled.
    # The four Columbia dams (no data here) are assigned the Snake average.
    w = 1.0 - s[[f"spill_{k}" for k in DAMS]].to_numpy()
    s[[f"phw_{k}" for k in DAMS]] = w / (A["n_dams"] * w.mean(axis=1, keepdims=True))
    return s.reset_index()


cond = build_conditions(P)


def hydraulics(x, r, phcol, v_free, pitph_mode="spill"):
    """WTT and PITPH for configuration x in year r. CSS WTT covers the LGS..BON pools; removing LGR
    additionally drains Lower Granite pool, so it is added as a change."""
    xi = dict(zip(DAMS, x))
    wtt = r["WTT_columbia"] + sum(
        free_wtt_days(k, v_free) if xi[k] else pool_wtt_days(r[f"Q_{k}"], k) for k in DAMS[1:]
    )
    # CSS starts at the LGR tailrace, so only the change in its pool time counts.
    if xi["LGR"]:
        wtt += free_wtt_days("LGR", v_free) - pool_wtt_days(r["Q_LGR"], "LGR")

    if pitph_mode == "spill":
        share = sum(xi[k] * r[f"phw_{k}"] for k in DAMS)
    else:
        share = sum(xi.values()) / A["n_dams"]
    return wtt, r[phcol] * (1.0 - share)


# 4. Fish module ------------------------------------------------------------
css_win = cond[cond["year"].between(*A["css_years"])]
SD_OCEAN = {
    "SST": css_win["sstarc_MayJul"].std(),
    "Upwelling": css_win["upwell_AprMay"].std(),
}


def fish_coefs(sp, variant="central", ocean_on=True):
    """Raw coefficients (b0, b_WTT, b_PITPH, b_SST, b_UPW). variant moves the hydrosystem effects
    (WTT, PITPH) to the strong/weak end of their 95% CI; ocean effects stay at the estimate."""
    sarcol, phcol = SPECIES[sp]
    idx = {"central": 0, "strong": 1, "weak": 2}[variant]
    c = COEF[sp]
    b = np.array([
        0.0,  # fit the intercept below
        c["WTT"][idx] / sd[sp]["WTT_sd"],
        c["PITPH"][idx] / sd[sp]["PITPH_sd"],
        c["SST"][0] / SD_OCEAN["SST"] if ocean_on else 0.0,
        c["Upwelling"][0] / SD_OCEAN["Upwelling"] if ocean_on else 0.0,
    ])
    d = cond[cond["year"].between(*A["fit_years"])].dropna(subset=[sarcol])
    X = d[["WTT_LGR_BON_days", phcol, "sstarc_MayJul", "upwell_AprMay"]].to_numpy()
    b[0] = (logit(d[sarcol] / 100) - X @ b[1:]).mean()  # calibrate intercept
    return b


def sar_pct(b, wtt, ph, r):
    z = b[0] + b[1] * wtt + b[2] * ph + b[3] * r["sstarc_MayJul"] + b[4] * r["upwell_AprMay"]
    return 100 * expit(z)


def validate(sp, ocean_on=True):
    sarcol, phcol = SPECIES[sp]
    b = fish_coefs(sp, ocean_on=ocean_on)
    c = cond.copy()
    c["pred"] = sar_pct(b, c["WTT_LGR_BON_days"], c[phcol], c)

    fit = c[c["year"].between(*A["fit_years"])].dropna(subset=[sarcol])
    zo = logit(fit[sarcol] / 100.0)
    zp = logit(fit["pred"] / 100.0)
    oos = ~fit["year"].between(*A["css_years"])

    dv = c.merge(dart_sar[sp], on="year").dropna(subset=["SAR_pct"])
    test = dv[dv["year"].between(*A["test_years"])]

    test_records = []
    for _, t in test.iterrows():
        test_records.append({
            "year": int(t["year"]),
            "model": round(t["pred"], 2),
            "dart": round(t["SAR_pct"], 2),
            "dart_CI": [round(t["lo_pct"], 2), round(t["hi_pct"], 2)],
            "inside_CI": bool(t["lo_pct"] <= t["pred"] <= t["hi_pct"]),
        })

    r_oos = float(np.corrcoef(zp[oos], zo[oos])[0, 1]) if oos.sum() > 2 else np.nan
    return {
        "beta": b,
        "pred": c[["year", "pred"]],
        "fit": fit,
        "r_css": float(np.corrcoef(zp, zo)[0, 1]),
        "r_css_out_of_sample": r_oos,
        "rmse_logit": float(np.sqrt(np.mean((zp - zo) ** 2))),
        "r_dart": float(np.corrcoef(logit(dv["pred"] / 100.0), logit(dv["SAR_pct"] / 100.0))[0, 1]),
        "n_dart": int(len(dv)),
        "test": test_records,
    }


val = {
    sp: {
        "v2 (with ocean)": validate(sp, True),
        "v1 form (no ocean)": validate(sp, False),
    }
    for sp in SPECIES
}

# 5. Simulation: 16 configurations x every year -----------------------------
configs = list(itertools.product([0, 1], repeat=4))


def config_label(x):
    removed = [d for d, flag in zip(DAMS, x) if flag]
    return "remove " + "+".join(removed) if removed else "keep all"


label = config_label


def simulate(variant="central", ocean_on=True, v_free=A["v_free_ms"], pitph_mode="spill", s=cond):
    betas = {sp: fish_coefs(sp, variant, ocean_on) for sp in SPECIES}
    energy_by_dam = s[[f"E_{d}" for d in DAMS]].to_numpy()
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
            wtt, ph = hydraulics(x, s, phcol, v_free, pitph_mode)
            annual[f"WTT_{sp}"] = wtt
            annual[f"PITPH_{sp}"] = ph
            annual[f"SAR_{sp}_pct"] = sar_pct(betas[sp], wtt, ph, s)
        annual["E_lost_aMW"] = (energy_by_dam * x).sum(axis=1)
        annual["Cap_lost_MW"] = capacity @ x
        frames.append(annual)
    return pd.concat(frames, ignore_index=True)


def pareto_flags(df, fish_col, energy_col="E_lost_mean_aMW"):
    sar = df[fish_col].to_numpy()
    loss = df[energy_col].to_numpy()
    # Each row compares one option with all 16, including itself.
    no_worse = (sar >= sar[:, None]) & (loss <= loss[:, None])
    better = (sar > sar[:, None]) | (loss < loss[:, None])
    return ~(no_worse & better).any(axis=1)


def impact_matrix(res):
    dry_cutoff = cond["Q_snake_kcfs"].quantile(0.25)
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
    dry_sub = res[res["Q_snake_kcfs"] <= dry_cutoff].groupby("config")
    imp = imp.merge(dry_sub["SAR_chinook_pct"].mean().rename("SAR_chinook_dry_years"), on="config")
    imp = imp.merge(dry_sub["SAR_steelhead_pct"].mean().rename("SAR_steelhead_dry_years"), on="config")

    base = imp[imp["config"] == "keep all"].iloc[0]
    for sp in SPECIES:
        col = f"SAR_{sp}_mean"
        imp[f"SAR_{sp}_change_pct"] = 100.0 * (imp[col] / base[col] - 1.0)
    imp["E_lost_pct"] = 100.0 * imp["E_lost_mean_aMW"] / A["E_total_aMW"]
    imp["pareto_chinook"] = pareto_flags(imp, "SAR_chinook_mean")
    imp["pareto_steelhead"] = pareto_flags(imp, "SAR_steelhead_mean")
    return imp.sort_values("E_lost_mean_aMW").reset_index(drop=True)


res = simulate()
imp = impact_matrix(res)
res.to_csv(os.path.join(OUT, "simulation_all_years.csv"), index=False)
imp.to_csv(os.path.join(OUT, "impact_matrix.csv"), index=False)

# 6. Optimization: epsilon-constraint (enumeration) + binary integer program check ----
def eps_constraint(imp, fish_col):
    rows = []
    for tgt in np.sort(imp[fish_col].unique()):  # each configuration's SAR as a target
        feas = imp[imp[fish_col] >= tgt - 1e-12]
        best = feas.sort_values(["E_lost_mean_aMW", fish_col], ascending=[True, False]).iloc[0]  # tie -> more fish
        rows.append({
            "SAR_target_pct": round(tgt, 3),
            "best_config": best["config"],
            "E_lost_aMW": round(best["E_lost_mean_aMW"], 1),
            "SAR_pct": round(best[fish_col], 3),
        })
    return pd.DataFrame(rows).drop_duplicates("best_config", keep="first")


eps = {sp: eps_constraint(imp, f"SAR_{sp}_mean") for sp in SPECIES}
eps_frames = [frame.assign(species=sp) for sp, frame in eps.items()]
pd.concat(eps_frames, ignore_index=True).to_csv(os.path.join(OUT, "epsilon_constraint.csv"), index=False)

# BIP: under average conditions logit(SAR) = z0 + sum_i a_i x_i is LINEAR in x (WTT, PITPH are sums over dams)
avg = cond.mean(numeric_only=True)
E_mean = np.array([cond[f"E_{d}"].mean() for d in DAMS])
milp_rows = []


def avg_logit_sar(sp, x_cfg, b):
    wtt, ph = hydraulics(x_cfg, avg, SPECIES[sp][1], A["v_free_ms"])
    return logit(sar_pct(b, wtt, ph, avg) / 100.0)


for sp in SPECIES:
    b = fish_coefs(sp)
    z0 = avg_logit_sar(sp, (0, 0, 0, 0), b)
    a_slopes = np.array([avg_logit_sar(sp, x, b) - z0 for x in np.eye(len(DAMS), dtype=int)])
    assert abs(avg_logit_sar(sp, (1, 1, 1, 1), b) - (z0 + a_slopes.sum())) < 1e-9  # linearity check

    low_pct = 100.0 * expit(z0) + 0.01
    high_pct = 100.0 * expit(z0 + a_slopes.sum())
    for tgt in np.floor(1000.0 * np.linspace(low_pct, high_pct, 7)) / 1000.0:
        res_milp = milp(
            c=E_mean,
            constraints=[LinearConstraint(a_slopes[None, :], logit(tgt / 100.0) - z0, np.inf)],
            integrality=np.ones(4),
            bounds=Bounds(0, 1),
        )
        chosen = np.rint(res_milp.x).astype(int)
        milp_rows.append({
            "species": sp,
            "SAR_target_pct": float(tgt),
            "config": config_label(chosen),
            "E_lost_aMW": round(float(res_milp.fun), 1),
        })

milp_df = pd.DataFrame(milp_rows)
milp_df.to_csv(os.path.join(OUT, "milp_epsilon_check.csv"), index=False)

# 7. Uncertainty: rerun with alternative assumptions ------------------------
P335, _, _ = energy(335.0)
cond335 = build_conditions(P335)
scen = [
    ("central", {}),
    ("fish effect weak", {"variant": "weak"}),
    ("fish effect strong", {"variant": "strong"}),
    ("v_free 1 m/s", {"v_free": 1.0}),
    ("v_free 3 m/s", {"v_free": 3.0}),
    ("no ocean terms", {"ocean_on": False}),
    ("PITPH equal split", {"pitph_mode": "equal"}),
    ("McNary pool 335 ft", {"s": cond335}),
]
scenario_cols = ["config", "SAR_chinook", "SAR_steelhead", "E_lost", "pareto_chinook", "pareto_steelhead"]
unc = []
for name, kw in scen:
    results = imp if name == "central" else impact_matrix(simulate(**kw))
    table = results.rename(columns={
        "SAR_chinook_mean": "SAR_chinook", "SAR_steelhead_mean": "SAR_steelhead", "E_lost_mean_aMW": "E_lost"
    })[scenario_cols]
    table.insert(0, "scenario", name)
    unc.append(table)
unc = pd.concat(unc, ignore_index=True)
unc.to_csv(os.path.join(OUT, "uncertainty_runs.csv"), index=False)

# 8. Hydropower validation and per-dam summary ------------------------------
def fy_TWh(dam, fy):
    sub = P[dam][(P.index >= f"{fy - 1}-10-01") & (P.index <= f"{fy}-09-30")]
    return sub.mean() * 8.76 / 1000.0


hydro_check = pd.DataFrame([
    {"check": "Little Goose FY2011", "observed_TWh": 2.90, "modeled_TWh": fy_TWh("LGS", 2011)},
    {"check": "Little Goose FY2015", "observed_TWh": 1.77, "modeled_TWh": fy_TWh("LGS", 2015)},
    {"check": "Lower Monumental FY2011", "observed_TWh": 3.38, "modeled_TWh": fy_TWh("LMN", 2011)},
    {"check": "Ice Harbor long-term mean", "observed_TWh": 1.341, "modeled_TWh": P["IHR"].mean() * 8.76 / 1000.0},
    {"check": "All four, long-term mean (LSRD)", "observed_TWh": 7.884, "modeled_TWh": P.sum(axis=1).mean() * 8.76 / 1000.0},
])
hydro_check["error_pct"] = 100.0 * (hydro_check["modeled_TWh"] / hydro_check["observed_TWh"] - 1.0)
hydro_check.round(2).to_csv(os.path.join(OUT, "hydropower_check.csv"), index=False)

yr_e = cond.set_index("year")[[f"E_{d}" for d in DAMS]]
dam_table = pd.DataFrame({
    "mean_head_ft": HEAD.mean(),
    "mean_turbine_flow_kcfs": q_turb.mean(),
    "mean_spring_flow_kcfs": Qspr.mean(),
    "mean_spring_spill_pct": 100.0 * spill_frac.mean(),
    "E_mean_aMW": P.mean(),
    "E_min_year_aMW": yr_e.min().values,
    "E_max_year_aMW": yr_e.max().values,
    "PITPH_share_mean": [cond[f"phw_{d}"].mean() for d in DAMS],
})
dam_table.round(3).to_csv(os.path.join(OUT, "dam_summary.csv"))

# v1 vs v2 comparison
V1_FILE = os.path.join(HERE, "out_v1", "impact_matrix.csv")  # optional: only if the v1 results are kept
cmp_ = pd.DataFrame()
if os.path.exists(V1_FILE):
    v1 = pd.read_csv(V1_FILE)
    cols_keep = ["config", "SAR_chinook_mean", "SAR_steelhead_mean", "E_lost_mean_aMW", "pareto_chinook"]
    cmp_ = imp[cols_keep].merge(v1[cols_keep], on="config", suffixes=("_v2", "_v1"))
    cmp_.round(3).to_csv(os.path.join(OUT, "compare_v1_v2.csv"), index=False)

# 9. Figures ----------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {
    "keep all": "#333333",
    "remove IHR": "#4C72B0",
    "remove LGS": "#55A868",
    "remove LGR+LGS": "#DD8452",
    "remove LGR+LGS+LMN+IHR": "#C44E52",
}

# Fig 1: fish model validation
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
for ax, sp in zip(axs, SPECIES):
    v = val[sp]["v2 (with ocean)"]
    sarcol = SPECIES[sp][0]
    ax.axvspan(A["test_years"][0] - 0.5, A["test_years"][1] + 0.5, color="#F2E6B8", alpha=0.6, lw=0)
    obs = cond[cond["year"] <= A["fit_years"][1]].dropna(subset=[sarcol])
    ax.plot(obs["year"], obs[sarcol], "o-", c="#333333", ms=4, label="observed, CSS (calibration)")
    ds = dart_sar[sp][dart_sar[sp]["year"] <= 2021].dropna(subset=["SAR_pct"])
    ax.errorbar(
        ds["year"],
        ds["SAR_pct"],
        yerr=[ds["SAR_pct"] - ds["lo_pct"], ds["hi_pct"] - ds["SAR_pct"]],
        fmt="^",
        c="#8C8C8C",
        ms=5,
        capsize=2,
        lw=0.8,
        label="observed, DART PIT-tag (95% CI)",
    )
    ax.plot(v["pred"]["year"], v["pred"]["pred"], "s--", c="#4C72B0", ms=4, label="model, keep all dams")
    top = max(obs[sarcol].max(), ds["hi_pct"].max(), v["pred"]["pred"].max())
    ax.text(np.mean(A["test_years"]), top * 1.12, "new test\nyears", ha="center", va="top", fontsize=8, color="#7A6A2E")
    ax.set_ylim(0, top * 1.55)
    ax.set_xlim(1993, 2022)
    ax.set_title(f"Wild {sp.capitalize()}: r = {v['r_css']:.2f} (CSS)   r = {v['r_dart']:.2f} (DART)")
    ax.set_ylabel("In-river SAR, Lower Granite → Lower Granite (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_fish_validation.png"), dpi=200)
plt.close()

# Fig 2: performance vs water availability
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
qq = np.linspace(cond["Q_snake_kcfs"].min(), cond["Q_snake_kcfs"].max(), 50)
for c, col in COL.items():
    s_ = res[res["config"] == c]
    axs[0].scatter(s_["Q_snake_kcfs"], s_["SAR_chinook_pct"], s=12, color=col, alpha=0.55)
    axs[1].scatter(s_["Q_snake_kcfs"], s_["E_lost_aMW"], s=12, color=col, alpha=0.55)
    k0 = np.polyfit(s_["Q_snake_kcfs"], np.log(s_["SAR_chinook_pct"]), 1)  # trend lines
    axs[0].plot(qq, np.exp(np.polyval(k0, qq)), c=col, lw=2, label=c)
    k1 = np.polyfit(s_["Q_snake_kcfs"], s_["E_lost_aMW"], 1)
    axs[1].plot(qq, np.polyval(k1, qq), c=col, lw=2, label=c)
axs[0].axhline(A["sar_goal_pct"], color="grey", ls=":", lw=1)
axs[0].text(qq[0], A["sar_goal_pct"] * 1.04, "2% goal", fontsize=8, color="grey")
axs[0].set_yscale("log")
axs[0].set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
axs[0].set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
axs[0].set_ylabel("Predicted Chinook SAR (%)")
axs[1].set_ylabel("Energy lost (aMW)")
for ax in axs:
    ax.set_xlabel("Spring flow at Lower Granite, Apr 15 – May 31 (kcfs)  →  wetter")
axs[0].set_title("Fish survival vs water availability (1994–2021)")
axs[1].set_title("Hydropower loss vs water availability")
axs[1].legend(frameon=False, fontsize=8)
axs[0].text(0.99, 0.02, "dots = individual years, lines = trend", transform=axs[0].transAxes, ha="right", fontsize=8, color="grey")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_vs_water_availability.png"), dpi=200)
plt.close()


# Fig 3: Pareto fronts, both species
def short_cfg(name):
    return name.removeprefix("remove ")


fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, sp in zip(axs, SPECIES):
    f_col = f"SAR_{sp}_mean"
    p_col = f"pareto_{sp}"
    dom = imp[~imp[p_col]]
    nd = imp[imp[p_col]].sort_values("E_lost_mean_aMW")
    ax.scatter(dom["E_lost_mean_aMW"], dom[f_col], c="#BBBBBB", s=40, label="dominated")
    ax.plot(nd["E_lost_mean_aMW"], nd[f_col], "o-", c="#C44E52", ms=7, label="non-dominated (Pareto)")
    offsets = {
        "keep all": (8, -14, "left"),
        "remove IHR": (6, -14, "left"),
        "remove LGS": (-8, 6, "right"),
        "remove LGS+IHR": (-8, 6, "right"),
        "remove LGR+LGS": (10, 2, "left"),
        "remove LGR+LGS+IHR": (-8, 6, "right"),
        "remove LGR+LGS+LMN": (8, -14, "left"),
        "remove LGR+LGS+LMN+IHR": (8, -14, "left"),
    }
    for _, r in nd.iterrows():
        dx, dy, ha = offsets.get(r["config"], (8, -14, "left"))
        ax.annotate(
            short_cfg(r["config"]),
            (r["E_lost_mean_aMW"], r[f_col]),
            fontsize=8,
            color="#C44E52",
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
        )
    ax.axhline(A["sar_goal_pct"], color="grey", ls=":", lw=1)
    ax.text(-40, A["sar_goal_pct"] + 0.03, "NPCC 2% minimum", fontsize=8, color="grey")
    ax.set_ylim(min(imp[f_col].min() * 0.9, 0.5), max(imp[f_col].max(), A["sar_goal_pct"]) * 1.1)
    ax.set_xlim(-60, 1080)
    ax.set_xlabel("Mean energy lost (aMW)")
    ax.set_ylabel(f"Mean predicted {sp} SAR (%)")
    ax.set_title(f"{sp.capitalize()}: trade-off across the 16 configurations (dams removed)")
    ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_pareto.png"), dpi=200)
plt.close()

# Fig 4: hydropower by dam and year
fig, ax = plt.subplots(figsize=(9, 4.2))
names = {"LGR": "Lower Granite", "LGS": "Little Goose", "LMN": "Lower Monumental", "IHR": "Ice Harbor"}
cols4 = {"LGR": "#4C72B0", "LGS": "#55A868", "LMN": "#DD8452", "IHR": "#8172B3"}
for d in DAMS:
    ax.plot(cond["year"], cond[f"E_{d}"], "o-", ms=3, c=cols4[d], label=f"{names[d]} (model)")
for _, d, fy, val_ in [("FY2011", "LGS", 2011, 2.90), ("FY2015", "LGS", 2015, 1.77), ("FY2011", "LMN", 2011, 3.38)]:
    ax.scatter(fy, val_ * 1000.0 / 8.76, marker="*", s=140, c=cols4[d], edgecolors="k", zorder=5)
ax.scatter([], [], marker="*", s=140, c="w", edgecolors="k", label="reported generation (fiscal year)")
ax.set_ylabel("Average energy (aMW)")
ax.set_title(f"Hydropower from DART flows and heads (η = {ETA:.2f}, total = 900 aMW)")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
ax.set_ylim(0, cond[[f"E_{d}" for d in DAMS]].max().max() * 1.45)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_hydropower.png"), dpi=200)
plt.close()

# 10. Summary to screen / json ----------------------------------------------
fish_summary = {}
param_names = ["b0", "WTT", "PITPH", "SST", "UPW"]
for sp in SPECIES:
    fish_summary[sp] = {}
    for k, v in val[sp].items():
        fish_summary[sp][k] = {
            "beta": dict(zip(param_names, np.round(v["beta"], 4))),
            "r_css": v["r_css"],
            "r_css_out_of_sample": v["r_css_out_of_sample"],
            "rmse_logit": v["rmse_logit"],
            "r_dart": v["r_dart"],
            "n_dart": v["n_dart"],
            "test_years": v["test"],
        }

summary = {
    "assumptions": A,
    "eta": ETA,
    "sd_ocean": SD_OCEAN,
    "mean_spring_flow_LGR_kcfs": float(Qspr["LGR"].mean()),
    "dam_summary": dam_table.round(2).to_dict(orient="index"),
    "fish": fish_summary,
}

with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=float)

pd.set_option("display.width", 250)
print(json.dumps(summary, indent=1, default=float))
imp_cols = [
    "config", "SAR_chinook_mean", "SAR_chinook_change_pct", "SAR_steelhead_mean",
    "SAR_steelhead_change_pct", "E_lost_mean_aMW", "Cap_lost_MW", "WTT_mean",
    "PITPH_mean", "rel_chinook_ge2", "rel_steelhead_ge2", "SAR_chinook_dry_years",
    "pareto_chinook", "pareto_steelhead",
]
print(imp[imp_cols].round(2).to_string())
for sp, e in eps.items():
    print(sp)
    print(e.to_string())
print(milp_df.to_string())
print(hydro_check.round(2).to_string())
print(unc.pivot_table(index="config", columns="scenario", values="pareto_chinook", aggfunc="first").to_string())
print(unc.pivot_table(index="config", columns="scenario", values="pareto_steelhead", aggfunc="first").to_string())
print(cmp_.round(3).to_string())
