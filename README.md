# Planning Dam Removal in the Columbia River Basin: READ ME
Team 2: Gabriel Maurad (gam265) and Daniel Guevara (dg732)
CEE 4200
Cornell University, Fall 2026
Submission Date: 13 December, 2026 
Instructor: Prof. Stefano Galelli


This file is meant to explain the order in which to run our scripts and any software/packages required to reproduce these results.

---

## 1. Running the code

The scripts on GitHub are the final, cleaned-up versions (Dec 13, 2026) that give exactly the same results as discussed in our final update and the final presentation.

Requirements: Python 3.9 or later with numpy, pandas, scipy (1.9 or later, for `milp`) and matplotlib. The saved results were made with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18 and matplotlib 3.11. From inside `3 Code/sim/`, run these in order (install the packages with `pip install numpy pandas scipy matplotlib`):

```
python3 lsrd_model.py                         # Update 3 model -> out/
python3 lsrd_uncertainty.py                   # Monte Carlo     -> out_uncertainty/
python3 lsrd_sensitivity.py                   # Sobol, RSA      -> out_sensitivity/
python3 make_slide_figures.py                 # slide figures   -> out_slides/ (needs the two runs above)
python3 lsrd_model_presentation_colors.py     # blue-color figures -> out_presentation_colors/
```

- **Rebuilding the model inputs** (only if you re-download data): `python3 prep_dart.py "../../4 Data/raw DART downloads" data`. This was also tested on Dec 13 and reproduces `data/` exactly. It accepts both the original download folder names and the names used in `4 Data`.
- **Do not run `lsrd_model_v1.py`** unless you want the old v1 model. It saves to `out/` and would overwrite the current figures; its saved results are in `out_v1/`.
- `README.md` inside `sim/` documents the model chain, data files and outputs in more detail.


- **References:** the full reference list is in our final report.
