# LSRD removal: simulation and optimization model, v2 (CEE 4200, Update 3)

## How to run
Run these from this folder, in this order:
1. `python3 prep_dart.py "../../4 Data/raw DART downloads" data` combines the DART files into tidy inputs. You only need to run this once; its outputs are already in `data/`.
2. `python3 lsrd_model.py` runs the model and writes everything into `out/` (about 5 s).
3. `python3 lsrd_uncertainty.py` runs the uncertainty analysis and writes into `out_uncertainty/` (about 15 s).
4. `python3 lsrd_sensitivity.py` runs the sensitivity analysis and writes into `out_sensitivity/` (about 15 s).
5. `python3 make_slide_figures.py` redraws the slide figures from the saved results of steps 3 and 4 into `out_slides/`.
6. Optional: `python3 lsrd_model_presentation_colors.py` repeats step 2 with the blue figures used in the presentations and writes into `out_presentation_colors/`. It reads `out_v1/impact_matrix.csv`.

Steps 3 and 4 import `lsrd_model.py`, so keep all the scripts in this folder. Both use a fixed random seed (4200), so every run gives the same numbers with the package versions below; other versions can give slightly different Monte Carlo and Sobol estimates.

Requires Python 3.9 or later with numpy, pandas, scipy (1.9 or later) and matplotlib. The saved outputs were made with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18 and matplotlib 3.11.

The v1 model and its outputs are kept as `lsrd_model_v1.py` and `out_v1/` for comparison. `lsrd_model_v1.py` writes into `out/`, so running it here would overwrite the step 2 results; run it in a copy of this folder.

## Model chain
Each of the 16 configurations is run for every year from 1994 to 2021.

1. **Hydraulics.**
   - WTT = reservoir volume ÷ the real spring flow at each dam (DART, Apr 15 – May 31). A removed reservoir becomes free-flowing river at v_free.
   - PITPH: each Snake dam's share is proportional to the fraction of its spring flow that is not spilled (DART).
2. **Fish.** logit(SAR) = b0 + b1·WTT + b2·PITPH + b3·SST + b4·UPW, following CSS 2021 Eq. 2.3.
   - b1–b4 are the CSS Fig. 2.10 standardized coefficients divided by the standard deviation of each variable. They are in `data/css_fig210_SAR_coefs.json`.
   - b0 is calibrated to CSS in-river SARs for 1994–2018.
   - The ocean variables are SSTarc (May–Jul) and the Bakun upwelling index at 45°N (Apr–May).
3. **Hydropower.**
   - Daily power: Pᵢ = η ρ g (outflow − spill) (own forebay − next dam's forebay). For Ice Harbor, the next dam's forebay is the McNary pool, assumed at 339 ft.
   - η is set once so the four dams together average 900 aMW.
   - The yearly mean of daily power gives each dam's E_i,y in aMW.

**Objectives:**
- J1 = mean SAR over all years (maximize).
- J2 = mean energy lost (minimize).
- Also reported: reliability (share of years with SAR ≥ 2%) and SAR in dry years.

**Optimization:** exhaustive search over all 16 configurations, Pareto screening, the ε-constraint method, and a binary integer program check (scipy `milp`).

**Validation:**
- Model vs CSS in-river SARs.
- Model vs DART PIT-tag SARs, with 2019–2021 as new test years.
- Modeled fiscal-year generation vs reported values.

**Uncertainty scenarios:**
- Fish effect weak or strong.
- v_free of 1 or 3 m/s.
- No ocean terms.
- PITPH split equally across dams.
- McNary pool at 335 ft.

## Data (`data/`)

| File | Source |
|---|---|
| `dart_dam_daily.csv` | DART River Environment. Daily outflow, spill and forebay level for LWG, LGS, LMN and IHR, 1994–2021. |
| `ocean_yearly.csv` | DART Coastal Upwelling (45°N, Bakun) and DART SSTarc. |
| `dart_sar_chinook.csv`, `dart_sar_steelhead.csv` | DART PIT-tag SAR, wild, in-river only, Lower Granite to Lower Granite. |
| `yearly_conditions.csv` | CSS 2021: WTT (Fig 1.6), PITPH, and in-river SARs (Tables A.11/A.22). |
| `css_pooled_sd.json` | CSS 2021 Figs 2.2–2.3. |
| `css_fig210_SAR_coefs.json` | CSS 2021 Fig 2.10. |
| `dams.csv` | USACE / NID: storage, reservoir length, nameplate MW. |

## Outputs (`out/`)
- **Tables:**
  - `impact_matrix.csv`: one row per configuration, with Pareto flags.
  - `simulation_all_years.csv`: every configuration in every year.
  - `epsilon_constraint.csv` and `milp_epsilon_check.csv`: optimization results.
  - `uncertainty_runs.csv`: results under each uncertainty scenario.
  - `hydropower_check.csv`: modeled vs reported generation.
  - `dam_summary.csv`: per-dam summary.
  - `compare_v1_v2.csv`: v1 vs v2 results.
  - `summary.json`
- **Figures:**
  - fig1: fish model validation.
  - fig2: performance vs water availability.
  - fig3: Pareto fronts for both species.
  - fig4: hydropower by dam and year.

## Remaining assumptions
- Free-flowing velocity is 2 m/s.
- McNary pool is at 339 ft.
- The four Columbia dams get the Snake average PITPH share.
- SSTarc stands in for the COADS sea surface temperature the CSS used.
- The Lower Monumental storage figure comes from Wikipedia only.
- Removing a dam does not change the head at the neighbouring dams.
- Full removal pushes WTT (about 9.4 days) slightly below the shortest travel time observed (10 days), so that result is an extrapolation.

## Update 4: uncertainty analysis (`lsrd_uncertainty.py`)
Run `python3 lsrd_uncertainty.py` after the main model (about 15 s). It re-uses `lsrd_model.py` unchanged and writes everything into `out_uncertainty/`.

**What is sampled (2,000 realisations, all 16 configurations re-run each time):**

| Parameter | Distribution | Why |
|---|---|---|
| CSS standardized coefficients (WTT, PITPH, SST, upwelling), each species | Normal, SD from the Fig. 2.10 95% CI | Statistical uncertainty in the fish model |
| Intercept b0 | Recalibrated each run, plus Normal(0, RMSE/√n) | Calibration error |
| Free-flowing velocity | Uniform 1–3 m/s | Epistemic, untested after removal |
| PITPH split | Mix of spill-based and equal split, weight Uniform 0–1 | Model structure |
| Per-dam energy | Lognormal factor, σ = 0.15, total kept at 900 aMW | Validation errors were 12–25% per dam |
| McNary pool | Uniform 335–340 ft | Ice Harbor tailwater |
| Year sequence (experiment B only) | 4-year moving-block bootstrap of 1994–2021 | Natural variability of flows and ocean |

**Outputs:** `config_stats.csv` (percentiles, P(non-dominated), P(mean SAR ≥ 2%)), `chance_constrained.csv`, `sensitivity.csv`, `scenarios.csv`, raw `mc_*.csv`, and figures figU1 (fronts under uncertainty), figU1b (A vs B), figU2 (probabilities), figU3 (sensitivity), figU4 (scenarios).

## Update 4: global sensitivity analysis (`lsrd_sensitivity.py`, Lecture 22)
Run `python3 lsrd_sensitivity.py` (about 15 s). It uses the same 17 factors and distributions as `lsrd_uncertainty.py` and writes everything into `out_sensitivity/`.

| Lecture 22 piece | What the script does | Output |
|---|---|---|
| Local vs global SA | Moves one factor at a time to its 5th and 95th percentile around the central case | `oat_swings.csv`, figS4 |
| Design of experiments | Scrambled Sobol sequence (Saltelli design, N = 4,096, 77,824 runs); Latin hypercube (5,000) for RSA | – |
| Sobol method | First-order S1 (Saltelli 2010) and total-order ST (Jansen) with bootstrap 95% CIs, for six outputs | `sobol_indices.csv`, figS1 |
| Regional SA (factor mapping) | KS distance between factor values that do and don't meet a criterion (2% goal, IHR on the Pareto front) | `rsa_*.csv`, figS2 |
| Time-varying SA (Herman et al. 2013) | Sobol ST of each year's SAR gain, years sorted from dry to wet spring | `sobol_by_year.csv`, figS3 |

Check: the batched model reproduces the Update 3 impact matrix and agrees with `lsrd_uncertainty.py` to 1e-12.
