"""Combine the raw DART downloads into tidy model inputs.
"""
import glob
import io
import os
import sys
import pandas as pd

raw_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)


def read_dart_table(path, first_cols):
    """Keep the header row and data rows of a DART csv (drops the 'Notes:' footer)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [line for line in f if line.split(",")[0] in first_cols]
    return pd.read_csv(io.StringIO("".join(lines)))


def find_csvs(pattern):
    # "|" separates alternative folder names (original download names and the names used in "4 Data")
    matched = sorted({
        path for pat in pattern.split("|")
        for path in glob.glob(os.path.join(raw_dir, pat.strip()), recursive=True)
    })
    if not matched:
        raise FileNotFoundError(f"no files for {pattern}")
    return matched


# dams --------------------------------------------------------------------
dam_dirs = {
    "LWG": "LWG/**/*.csv|Lower Granite*/**/*.csv",
    "LGS": "LGS*/**/*.csv",
    "LMN": "LMN*/**/*.csv",
    "IHR": "IHR*/**/*.csv",
}
expected_dates = pd.date_range("1994-01-01", "2021-12-31")
frames = []

for code, pat in dam_dirs.items():
    parts = [read_dart_table(p, {"Project", code}) for p in find_csvs(pat)]
    d = pd.concat(parts, ignore_index=True)
    d = d[d["Project"] == code].drop_duplicates("Date").copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d[(d["Date"] >= "1994-01-01") & (d["Date"] <= "2021-12-31")]
    assert len(d) == len(expected_dates), f"{code}: {len(d)} days"
    frames.append(pd.DataFrame({
        "date": d["Date"].values,
        "dam": code,
        "outflow_kcfs": d["Outflow (kcfs)"].values,
        "spill_kcfs": d["Spill (kcfs)"].values,
        "forebay_ft": d["Elevation (ft)"].values,
    }))

dams = pd.concat(frames, ignore_index=True).sort_values(["dam", "date"])
assert dams[["outflow_kcfs", "spill_kcfs", "forebay_ft"]].notna().all().all()
dams.to_csv(os.path.join(out_dir, "dart_dam_daily.csv"), index=False)
print("dams:", dams.groupby("dam").size().to_dict())

# upwelling (Bakun index at 45N, the PFEL index the CSS used) --------------
up_parts = [read_dart_table(p, {"Location", "L45N"}) for p in find_csvs("45N*/**/*.csv")]
up = pd.concat(up_parts, ignore_index=True)
up = up[up["Location"] == "L45N"].drop_duplicates("Date").copy()
up["Date"] = pd.to_datetime(up["Date"])
up = up[(up["Date"] >= "1994-01-01") & (up["Date"] <= "2021-12-31")]
up = up.sort_values("Date").reset_index(drop=True)
up = up.rename(columns={
    "Bakun Offshore Transport (m^3/s/100m)": "bakun",
    "CUTI Coastal Upwelling Transport Index (m^2/s)": "cuti",
})[["Date", "bakun", "cuti"]]
up.to_csv(os.path.join(out_dir, "dart_upwelling_daily.csv"), index=False)
print("upwelling days:", len(up), "| missing Bakun:", int(up["bakun"].isna().sum()))

# SSTarc (monthly) --------------------------------------------------------
sst_path = find_csvs("SSTarc*/**/*.csv")[0]
ss = read_dart_table(sst_path, {"Year"} | {str(y) for y in range(1900, 2100)})
ss = ss[ss["Indices"] == "SSTARC"][["Year", "Start Month", "Value"]].copy()
ss.columns = ["year", "month", "sstarc"]
ss = ss.astype({"year": int, "month": int, "sstarc": float})
ss.to_csv(os.path.join(out_dir, "dart_sstarc_monthly.csv"), index=False)
print("SSTarc months:", len(ss))

# yearly ocean indices ------------------------------------------------------
apr_may_up = up[up["Date"].dt.month.isin([4, 5])]
upwell_yr = apr_may_up.groupby(apr_may_up["Date"].dt.year)["bakun"].mean().rename("upwell_AprMay")

may_jul_sst = ss[ss["month"].isin([5, 6, 7])]
sst_yr = may_jul_sst.groupby("year")["sstarc"].mean().rename("sstarc_MayJul")

oc = upwell_yr.to_frame().join(sst_yr)
oc.index.name = "year"
oc.round(3).to_csv(os.path.join(out_dir, "ocean_yearly.csv"))
print("ocean years:", len(oc), "| any missing:", bool(oc.isna().any().any()))

# DART PIT-tag SARs ---------------------------------------------------------
sar_dirs = {
    "chinook": "PIT-tag_SAR_Chinook/**/*.csv|PIT-tag SAR, Chinook/**/*.csv",
    "steelhead": "PIT-tag_SAR_Steelhead/**/*.csv|PIT-tag SAR, Steelhead/**/*.csv",
}
for sp, pat in sar_dirs.items():
    sar_path = find_csvs(pat)[0]
    s = read_dart_table(sar_path, {"year"} | {str(y) for y in range(1990, 2100)})
    s = s[["year", "meanSAR", "lowerCI", "upperCI", "juvCount", "adultCount"]].copy()
    s.columns = ["year", "SAR_pct", "lo_pct", "hi_pct", "juveniles", "adults"]
    s.to_csv(os.path.join(out_dir, f"dart_sar_{sp}.csv"), index=False)
    print(sp, "SAR years:", int(s["year"].min()), "-", int(s["year"].max()),
          "| with SAR:", int(s["SAR_pct"].notna().sum()))
