import pandas as pd
import numpy as np
from pathlib import Path 
from common.business_days import build_step1_prices
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt 


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT/"output"

def compute_duration_removed(purchases): 
    df = purchases.copy()
    df["duration_value"] = (df["total_allocation_proceeds_mn"]*df["mod_duration_prev"]*0.0001)

    operation_duration = (df.groupby("operation_date", as_index=False)["duration_value"].sum().rename(columns={"duration_value": "duration_removed"}))

    assert len(operation_duration) ==54
    assert (operation_duration["duration_removed"]>0).all()
    assert round(operation_duration["duration_removed"].sum(), 4) == round (df["duration_value"].sum(),4)

    return operation_duration


def determine_active_sectors(purchases, prices):
    cols_to_merge = ['isin', 'date', "sector"]
    df = purchases.merge(prices[cols_to_merge], left_on=["isin", "operation_date"], right_on=['isin', 'date'], how='left')

    assert df['sector'].isna().sum()==0
    assert (df["sector"] != "ineligible").all()

    grouped = df.groupby(["operation_date", "sector"])
    counts = grouped["isin"].count()
    proceeds = grouped["total_allocation_proceeds_mn"].sum()

    sector_summary = pd.DataFrame({"gilt_count": counts, "total_proceeds": proceeds,}).reset_index()

    sector_summary = sector_summary.sort_values(by=["operation_date", "gilt_count", "total_proceeds"], ascending=[True,False,False])

    active_sectors = (sector_summary.drop_duplicates(subset=["operation_date"], keep="first")
    [["operation_date", "sector"]].rename(columns={"sector": "active_sector"})
    .sort_values(by="operation_date")
    .reset_index(drop=True))

    assert len(active_sectors) == 54
    assert active_sectors["active_sector"].isin(["3-7", "7-15", "15+"]).all()

    return active_sectors

def compute_gilt_yield_changes( candidates:pd.DataFrame,prices:pd.DataFrame)-> pd.DataFrame: 
    df = candidates[["operation_date", "isin", "sector"]].drop_duplicates().copy()

    calendar = prices[["date", "t"]].drop_duplicates()
    df = df.merge(calendar.rename(columns={"date":"operation_date", "t":"t0"}),
    on="operation_date", how="left")
    df["t_prev"] = df["t0"]-1 
    df = df.merge(calendar.rename(columns={"date": "date_prev", "t":"t_prev"}), 
    on="t_prev", how="left")

    price_subset = prices[["date", "isin", "y_bp"]]
    df = df.merge(price_subset, left_on=["date_prev", "isin"],
    right_on=["date", "isin"], how="left").rename(columns={"y_bp":"y_prev"}).drop(columns=["date"])

    horizon_dfs = []
    for h in [0,5,10]: 
        h_df = df.copy()
        h_df["h"] = h
        h_df["t_h"] = h_df["t0"] + h 
        h_df = h_df.merge(calendar.rename(columns={"date":"date_h", "t":"t_h"}), on="t_h", how="left")
        horizon_dfs.append(h_df)

    gilt_yield_changes = pd.concat(horizon_dfs, ignore_index=True)

    gilt_yield_changes = gilt_yield_changes.merge(price_subset, left_on=["date_h", "isin"], right_on=["date", "isin"], how="left").rename(columns={'y_bp': "y_h"}).drop(columns=["date"])

    gilt_yield_changes = gilt_yield_changes.dropna(subset=["y_prev", "y_h"]).copy()
    gilt_yield_changes["delta_y_bp"] = gilt_yield_changes["y_h"] - gilt_yield_changes["y_prev"]

    cols = ["operation_date", "h", "isin", "sector", "date_prev", "date_h", "y_prev", "y_h", "delta_y_bp"]
    gilt_yield_changes = (gilt_yield_changes[cols].sort_values(by=["operation_date", "h", "isin"]).reset_index(drop=True))

    assert set(gilt_yield_changes["h"].unique()) =={0,5,10}
    assert gilt_yield_changes["operation_date"].nunique()==54
    assert not gilt_yield_changes["delta_y_bp"].isna().any()

    return gilt_yield_changes

def compute_sector_relative_changes(gilt_yield_changes: pd.DataFrame, active_sectors: pd.DataFrame, duration_removed: pd.DataFrame) -> pd.DataFrame:

    df = gilt_yield_changes.merge(active_sectors[["operation_date", "active_sector"]], on="operation_date", how="left")

    active_gilts = df[df["sector"] == df["active_sector"]]
    other_gilts =  df[df["sector"] != df["active_sector"]]

    mean_active = (active_gilts.groupby(["operation_date", "h"])["delta_y_bp"].mean().reset_index(name="mean_delta_y_active"))

    mean_other = (other_gilts.groupby(["operation_date", "h"])["delta_y_bp"].mean().reset_index(name="mean_delta_y_other"))

    sr_df = mean_active.merge(mean_other, on=["operation_date", "h"])

    sr_df["sr_bp"] = sr_df["mean_delta_y_active"] - sr_df["mean_delta_y_other"]

    sr_df = sr_df.merge(duration_removed, on="operation_date", how="left")
    sr_df = sr_df.merge(active_sectors, on="operation_date", how="left")

    cols = ["operation_date", "h", "active_sector", "duration_removed", "mean_delta_y_active", "mean_delta_y_other", "sr_bp"]

    sr_df = sr_df[cols].sort_values(by=["operation_date", "h"]).reset_index(drop=True)

    assert len(sr_df) ==162
    assert not sr_df["sr_bp"].isna().any()

    return sr_df

if __name__=="__main__":


    prices, date_to_day, day_to_date = build_step1_prices()
    
    purchases = pd.read_csv(PROJECT_ROOT/"data"/"purchase_operations.csv",
    parse_dates=["operation_date", "prev_business_date"],)

    duration_df = compute_duration_removed(purchases)

    active_sectors_df = determine_active_sectors(purchases,prices)


    candidates_path = PROJECT_ROOT/"output"/"step5_candidates.csv"
    candidates = pd.read_csv(candidates_path, parse_dates=["operation_date"])
    gilt_yield_changes_df = compute_gilt_yield_changes(candidates, prices)

    
    print("Step 11.1 checks passed")
    print("Step 11.2 checks passed")
    print(active_sectors_df["active_sector"].value_counts())
    print("Step 11.3 checks passed")
    print(f"Total candidate gilt-horizon rows: {len(gilt_yield_changes_df)}")
    print(gilt_yield_changes_df.groupby("h")["delta_y_bp"].describe())

    step11_table = compute_sector_relative_changes(gilt_yield_changes_df, active_sectors_df, duration_df)

    print("Step 11.4 checks passed")
    print ("\nSummary of Sector Relative change across horizons:")
    print(step11_table.groupby("h")["sr_bp"].describe())

    output_path = PROJECT_ROOT/"output"/"step11_sector_relative.csv"
    step11_table.to_csv(output_path, index=False)
    print (f"\n Saved Step 11 table to {output_path}" )


    ops_54 = step11_table[["operation_date", "active_sector", "duration_removed"]].drop_duplicates()
    sector_means = ops_54.groupby("active_sector")["duration_removed"].agg(n_ops="count", mean_dur="mean").reset_index()

    sector_order = {"3-7":1, "7-15":2, "15+":3}
    sector_means["sort_key"] = sector_means["active_sector"].map(sector_order)
    sector_means=sector_means.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    print("\n--- Mean Duration Removed by Active Sector ---")
    print(sector_means)
    assert (sector_means["n_ops"]==18).all()
    assert np.allclose(sector_means["mean_dur"], [0.509, 0.986, 2.122], atol=1e-3)
    sector_means.to_csv(OUTPUT_PATH/"step11_sector_duration_means.csv", index=False)


    op_df = step11_table.pivot(index="operation_date", columns="h", values="sr_bp").rename(columns={0:"SR_0", 5:"SR_5", 10:"SR_10"}).reset_index()

    ops_meta = ops_54[["operation_date", "active_sector", "duration_removed"]].drop_duplicates()
    op_df = op_df.merge(ops_meta, on="operation_date", how="left")

    op_df["sector_7_15"] = (op_df["active_sector"] == "7-15").astype(int)
    op_df["sector_15_plus"] = (op_df["active_sector"] == "15+").astype(int)
    op_df["month"] = op_df["operation_date"].dt.month

    for m in [9,10,11,12]: 
        op_df[f"month_{m}"] = (op_df["month"]==m).astype(int)


    op_df["z_duration_removed"] = (op_df["duration_removed"] - op_df["duration_removed"].mean())/op_df["duration_removed"].std(ddof=1)

    fe_terms = "sector_7_15 + sector_15_plus + month_9 + month_10 + month_11 + month_12"
    reg_tables = []
    h_targets = {0:(-0.754,0.781), 5:(-1.196, 2.987), 10:(-0.654, 3.558)}

    for h_val in [0,5,10]:
        res = smf.ols(f"SR_{h_val} ~z_duration_removed + {fe_terms}", data=op_df).fit(cov_type="HC1", use_t=True)
        gamma, se_gamma = res.params["z_duration_removed"], res.bse["z_duration_removed"]
        assert abs (gamma - h_targets[h_val][0]) < 1e-2 and abs (se_gamma - h_targets[h_val][1]) <1e-2


        tbl = pd.DataFrame({"coef": res.params, "se": res.bse, "t": res.tvalues, "p": res.pvalues})
        tbl[["ci_low", "ci_high"]] = res.conf_int()
        tbl = tbl.reset_index().rename(columns={"index": "term"})
        tbl["h"], tbl['n_obs'], tbl["r2"] = h_val, int(res.nobs), res.rsquared
        reg_tables.append(tbl)

    step11_regressions = pd.concat(reg_tables, ignore_index=True)
    step11_regressions.to_csv(OUTPUT_PATH/"step11_regressions.csv", index=False)


    fif, ax = plt.subplots(figsize=(7,5), dpi=300)
    x, y0,y5 = op_df["duration_removed"], op_df["SR_0"], op_df["SR_5"]
    ax.scatter(x, y0, label="h=0", alpha=0.7)
    ax.scatter(x, y5, label="h=5", alpha=0.7)

    fit0 = np.polyfit(x, y0, 1)
    fit5 = np.polyfit(x, y5, 1)
    x_grid = np.linspace(x.min(), x.max(), 100)

    ax.plot(x_grid, np.poly1d(fit0)(x_grid), "--", label=f"Fit h=0 (slope: {fit0[0]:.3f})")
    ax.plot(x_grid, np.poly1d(fit5)(x_grid), "--", label=f"Fit h=5 (slope: {fit5[0]:+.3f})")

    ax.set_xlabel("£ million per basis point")
    ax.set_ylabel("basis points")
    ax.set_title("Figure 5: SR on DurationRemoved\n(h=0 slope -0.069 bp per £m/bp; h=5 slope +0.729)", fontsize=10)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH/"figure5_sr_vs_duration_removed.png")
    plt.close()