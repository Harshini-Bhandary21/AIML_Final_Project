"""Step 1: build the district-year rice yield table with past-only trend, anomaly and failure label.

Input : data/raw/icrisat/*/*.xls  (ICRISAT district data, Mendeley DOI 10.17632/ywp3y5j9vv.1, CC BY 4.0)
Output: data/processed/rice_yield.csv
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_AREA_KHA = 5        # keep district-years with at least 5,000 ha of rice
REF_WINDOW, REF_BEST = 7, 5   # PMFBY threshold yield: average of the best 5 of the previous 7 years
FAIL_THRESHOLD = -20.0  # yield below 80% of the reference (80% indemnity level) = crop failure
HIGH_ERROR = 3.0        # yields above 3x the district median are treated as data-entry errors (low yields are kept:
                        # they are mostly real droughts, e.g. Gujarat 2000-01, Bihar 2004, 2009)


def load_icrisat() -> pd.DataFrame:
    path = glob.glob(str(ROOT / "data/raw/icrisat/*/*.xls"))[0]
    df = pd.read_excel(path)
    keep = {
        "Dist Code": "dist_code", "Year": "year", "State Name": "state", "Dist Name": "district",
        "RICE AREA (1000 ha)": "area_kha", "RICE PRODUCTION (1000 tons)": "prod_kt",
        "RICE YIELD (Kg per ha)": "yield_kgha",
        "GROSS IRRIGATED AREA (1000 ha)": "gia_kha", "GROSS CROPPED AREA (1000 ha)": "gca_kha",
    }
    df = df[list(keep)].rename(columns=keep)
    df["irrig_share"] = (df.gia_kha / df.gca_kha).clip(0, 1)
    return df


def reference_yield(g: pd.DataFrame) -> pd.DataFrame:
    """Reference for year t = mean of the best 5 of years t-7 .. t-1 (past only; robust to earlier crash years)."""
    g = g.sort_values("year").copy()
    ref = []
    for yr in g.year:
        past = g[(g.year < yr) & (g.year >= yr - REF_WINDOW)].yield_kgha
        ref.append(past.nlargest(REF_BEST).mean() if len(past) >= REF_BEST else np.nan)
    g["ref_kgha"] = ref
    return g


def main():
    df = load_icrisat()
    df = df[(df.area_kha >= MIN_AREA_KHA) & (df.yield_kgha > 0)]
    med = df.groupby("dist_code").yield_kgha.transform("median")
    n_err = int((df.yield_kgha > HIGH_ERROR * med).sum())
    df = df[df.yield_kgha <= HIGH_ERROR * med]
    print(f"removed {n_err} implausibly high yields (data-entry errors)")
    df = pd.concat([reference_yield(g) for _, g in df.groupby("dist_code")], ignore_index=True)
    df["anomaly_pct"] = 100 * (df.yield_kgha - df.ref_kgha) / df.ref_kgha
    df["failure"] = (df.anomaly_pct <= FAIL_THRESHOLD).astype("Int64").where(df.anomaly_pct.notna())
    out = ROOT / "data/processed/rice_yield.csv"
    df.to_csv(out, index=False)

    lab = df.dropna(subset=["anomaly_pct"])
    print(f"saved {out.relative_to(ROOT)}: {len(df)} rows, {df.dist_code.nunique()} districts")
    print(f"labelled rows {len(lab)} ({lab.year.min()}-{lab.year.max()}), "
          f"failure rate {100 * lab.failure.mean():.1f}%")


if __name__ == "__main__":
    main()
