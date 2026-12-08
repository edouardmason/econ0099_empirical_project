import pandas as pd
import numpy as np
from pathlib import Path 

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REGRESSION_DATA_PATH = PROJECT_ROOT / "output"/"step10_regression_dataset.csv"
PURCHASES_PATH = PROJECT_ROOT/"data"/"purchase_operations.csv"
MATCHES_PATH = PROJECT_ROOT /"output"/"step6_matches.csv"
PANEL_PATH = PROJECT_ROOT / "output"/"step7_event_panel.csv"

TABLES_DIR  = PROJECT_ROOT / "output"

def generate_summary_statistics(reg_data_path):

    reg = pd.read_csv(reg_data_path, parse_dates=["operation_date"])
    assert len(reg) ==345


    col_mapping = {
        "total_allocation_nominal_mn": "Nominal allocation (£m)",
        "total_allocation_proceeds_mn": "Allocation proceeds (£m)",
        "amount_outstanding_mn": "Amount outstanding (£m)",
        "relative_purchase": "Relative purchase size",
        "mod_duration_prev": "Modified duration",
        "duration_value": "Duration value purchased (£m)",
        "issue_size_illiquidity": "Issue-size illiquidity",
        "volatility": "Market volatility (bp)",
    }

    cols = list(col_mapping.keys())

    stats = reg[cols].describe(percentiles=[0.25,0.5,0.75]).T

    assert (stats["count"] == 345).all()



    stats = stats.rename(index=col_mapping)
    stats = stats[["count", "mean", "std","min", "25%", "50%", "75%", "max"]]
    stats = stats.rename(columns={"count": "N", "50%": "median"})


    return stats

def generate_sample_construction(purchases_path:Path, matches_path:Path, panel_path:Path): 
    
    purchases = pd.read_csv(purchases_path, parse_dates=["operation_date"])
    assert len(purchases) == 361

    matches = pd.read_csv(matches_path, parse_dates=["operation_date"])
    panel =  pd.read_csv(panel_path, parse_dates=["operation_date","date_h"])

    df = purchases[["operation_date", "isin", "bond"]].copy()

    matches_clean = matches [["operation_date", "isin", "match_type"]].drop_duplicates()
    df = df.merge(matches_clean, on=["operation_date", "isin"], how="left")
    assert len(df)==361

    panel_h0 = panel.loc[panel["h"]==0, ["operation_date", "isin", "AY"]].rename(columns={"AY":"AY0"})
    df = df.merge(panel_h0, on=["operation_date", "isin"], how="left")
    assert len(df)==361

    panel_h4 = panel.loc[panel['h']==4, ["operation_date", "isin", "contaminated"]].rename(columns={"contaminated": "contaminated4"})
    df = df.merge(panel_h4, on=["operation_date", "isin"], how="left")
    assert len(df) ==361

    conditions = [df["match_type"]=="unmatched",
                df["AY0"].isna(),
                df["contaminated4"]==1]

    choices = ["no comparison gilt",
    "missing abnormal yield", "contaminated event window"]

    df["exclusion_reason"] = np.select(conditions, choices, default=None)

    r1_removed = (df["exclusion_reason"]== "no comparison gilt").sum()
    r2_removed = (df["exclusion_reason"]== "missing abnormal yield").sum()
    r3_removed = (df["exclusion_reason"]== "contaminated event window").sum()

    n0 = 361
    n1 = n0 -r1_removed
    n2 = n1 -r2_removed
    n3 = n2 -r3_removed
    

    construction_df = pd.DataFrame(
        [
            {"Step": "All purchases", "Remaining": n0, "Removed":"-"},
            {"Step": "1. Comparison gilt found", "Remaining": n1, "Removed": r1_removed},
            {"Step": "2. AY(0) computable", "Remaining": n2, "Removed": r2_removed},
            {"Step": "3. Uncontaminated at h = 4", "Remaining": n3, "Removed": r3_removed},
        ]
    )

    assert n3 == 324
    total_removed = r1_removed + r2_removed + r3_removed
    assert total_removed == 37
    assert r1_removed==16 and r2_removed ==0 and r3_removed==21

    excluded_df = df.loc[df["exclusion_reason"].notna(),
    ["operation_date", "isin", "bond", "exclusion_reason"],].copy()

    assert len(excluded_df)==37

    return construction_df, excluded_df


if __name__ == "__main__":
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("================= STEP 12: SUMMARY TABLES ======================")


summary_stats = generate_summary_statistics(REGRESSION_DATA_PATH)
summary_stats_path = TABLES_DIR / "step12_summary_statistics.csv"
summary_stats.to_csv(summary_stats_path)
print("\nPart 1: Summary Statistics Table")
print(summary_stats.to_string())


construction_table, exclusions_table = generate_sample_construction(PURCHASES_PATH, MATCHES_PATH, PANEL_PATH)

construction_path = TABLES_DIR/"step12_sample_construction.csv"
exclusions_path = TABLES_DIR/'step12_exclusions.csv'

construction_table.to_csv(construction_path, index=False)
exclusions_table.to_csv(exclusions_path, index=False)

print("\nPart 2: Sample Construction Table")
print(construction_table.to_string(index=False))
print(f"\nSaved sample construction to {construction_path}")

print("\nExcluded Observations Breakdown:")
print(exclusions_table["exclusion_reason"].value_counts().to_string())
print(f"\nSaved 37 excluded rows to {exclusions_path}")
print("\nStep 12 complete")