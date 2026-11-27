
import numpy as np 
import pandas as pd
from pathlib import Path
import statsmodels.formula.api as smf
from common.business_days import build_step1_prices


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OPERATIONS_PATH = PROJECT_ROOT / "data"/"purchase_operations.csv"

def load_and_prepare_purchases(operations_path: Path = OPERATIONS_PATH):

    purchases = pd.read_csv(operations_path, parse_dates=["operation_date", "prev_business_date"])

    assert (len(purchases)==361)
    assert (purchases.duplicated(subset=["operation_date", "isin"]).sum()==0)
    assert (purchases["amount_outstanding_mn"]>0).all()

    #Constructing explanatory variables
    purchases["relative_purchase"] = (purchases["total_allocation_nominal_mn"]/purchases["amount_outstanding_mn"])
    purchases["duration_value"] = (purchases["total_allocation_proceeds_mn"]*purchases["mod_duration_prev"]*0.0001)
    purchases["issue_size_illiquidity"] = -np.log(purchases["amount_outstanding_mn"])

    assert ((purchases['relative_purchase']>0) & (purchases["relative_purchase"]<1)).all()

    example_mask = (purchases["isin"] == "GB00B4YRFP41") & (purchases["operation_date"] ==pd.Timestamp("2016-08-08"))

    assert example_mask.sum()==1

    example_row = purchases.loc[example_mask].iloc[0]

    assert (round(example_row["relative_purchase"], 4)==0.0183)
    assert (round(example_row["duration_value"], 4)==0.1726)
    assert (round(example_row["issue_size_illiquidity"], 4)==-10.2660)

    return purchases


def compute_volatility(prices, date_to_day, operation_dates): 
    daily_move = prices.groupby("t")["delta_y_bp"].median()

    operations = (pd.DataFrame({"operation_date": pd.Series(operation_dates).drop_duplicates()}).sort_values("operation_date").reset_index(drop=True))

    operations["t0"] = operations["operation_date"].map(date_to_day)

    n_days = []
    volatilities = []

    for t0 in operations["t0"]:

        past_moves = daily_move.loc[(t0-20):(t0-1)].dropna()

        count= len(past_moves)
        std_dev = past_moves.std() if count >= 10 else np.nan

        n_days.append(count)
        volatilities.append(std_dev)

    operations["n_days"] = n_days
    operations["volatility"] = volatilities

    #Checks
    # Temporary diagnostic print
    bad_ops = operations[
        (operations["operation_date"] != pd.Timestamp("2016-08-08"))
        & (operations["n_days"] != 20)
    ]
    print("Operations with n_days != 20:")
    print(bad_ops[["operation_date", "t0", "n_days"]])

    assert len(operations) ==54
    assert (operations["n_days"]>=10).all()
    assert (operations["n_days"]==np.minimum(operations["t0"] -2,20)).all()
    assert operations.loc[operations["operation_date"]== "2016-08-08", "n_days"].item()==15
    assert not operations["volatility"].isna().any()
    assert (operations["volatility"]>0).all()

    return operations


def build_regression_dataset(purchases, volatility_df): 
    df = purchases.merge(volatility_df[["operation_date", "volatility"]], on="operation_date", how="left")

    assert len(df) == 361

    panel_path = PROJECT_ROOT/"output"/"step7_event_panel.csv"
    panel = pd.read_csv(panel_path, parse_dates=["operation_date", "date_h"])
    
    AY_0 = panel.loc[panel["h"]==0, ["operation_date", "isin", "sector","AY"]].rename(columns={"AY":"AY_0"})

    df = df.merge(AY_0, on=["operation_date", "isin"], how="left")
    assert len(df) == 361


    AY_4 = panel.loc[panel["h"]==4, ["operation_date", "isin", "AY", "contaminated"]].rename(columns={"AY":"AY_4", "contaminated": "contaminated_4"})

    df = df.merge(AY_4, on=["operation_date", "isin"], how="left")
    assert len(df) == 361

    df["month"] = df["operation_date"].dt.month
    assert set(df['month'].unique()) == {8,9,10,11,12}

    n_before = len(df)
    reg_df = df.dropna(subset=["AY_0"]).copy().reset_index(drop=True)
    n_dropped = n_before - len(reg_df)

    assert len(reg_df) == 345
    assert reg_df["operation_date"].nunique() == 53
    assert n_dropped == 16
    
    return reg_df

def create_regression_dummies(df):

    df = df.copy()
    sector_dummies = pd.get_dummies(df["sector"], prefix="sector", dtype=int)
    df["sector_7_15"] = sector_dummies["sector_7-15"]
    df["sector_15_plus"] = sector_dummies["sector_15+"]

    month_dummies = pd.get_dummies(df["month"], prefix="month", dtype=int)
    df["month_9"] = month_dummies["month_9"]
    df["month_10"] = month_dummies["month_10"]
    df["month_11"] = month_dummies["month_11"]
    df["month_12"] = month_dummies["month_12"]

    return df 

def standardise_explanatory_variables(df): 

    df = df.copy()

    vars_to_standardise = {"relative_purchase": "z_rp", "issue_size_illiquidity": "z_isl", "volatility": "z_vol"}

    for raw_col, z_col in vars_to_standardise.items():
        mean_val = df[raw_col].mean()
        std_val = df[raw_col].std(ddof=1)
        df[z_col] = (df[raw_col] - mean_val)/std_val

        assert abs(df[z_col].mean()) < 1e-12
        assert abs(df[z_col].std(ddof=1)-1.0) < 1e-12

    df["isl_rp"] = df["z_rp"] * df["z_isl"]
    df["vol_rp"] = df["z_rp"] * df["z_vol"]

    return df


def run_regressions(reg_df):

    df = create_regression_dummies(reg_df)

    fe_terms = ("sector_7_15  + sector_15_plus + month_9 + month_10 + month_11 + month_12")

    models = {}

    reg_1 =  f"AY_0 ~ z_rp + {fe_terms}"
    models[1] = smf.ols(reg_1, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["operation_date"]}, use_t=True)

    reg_2 =  f"AY_0 ~ z_rp +z_isl + isl_rp + {fe_terms}"
    models[2] = smf.ols(reg_2, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["operation_date"]}, use_t=True)

    reg_3 =  f"AY_0 ~ z_rp +z_vol + vol_rp + {fe_terms}"
    models[3] = smf.ols(reg_3, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["operation_date"]}, use_t=True)
    

    beta1_spec2 = models[2].params["z_rp"]
    beta3_spec2 = models[2].params["isl_rp"]
    print(f"\n[Spec 2] beta_1 (relative_purchase) = {beta1_spec2: .4f}")
    print(f"[Spec 2] beta_3 (isl_rp interaction) = {beta3_spec2: .4f}")

    beta1_spec3 = models[3].params["z_rp"]
    beta3_spec3 = models[3].params["vol_rp"]
    print(f"\n[Spec 3] beta_1 (relative_purchase) = {beta1_spec3: .4f}")
    print(f"[Spec 3] beta_3 (vol_rp interaction) = {beta3_spec3: .4f}")




    spec4_mask = (df["contaminated_4"] == 0)& (df["AY_4"].notna())
    df4 = df[spec4_mask].copy().reset_index(drop=True)

    mean_rp4 = df4["relative_purchase"].mean()
    std_rp4 = df4["relative_purchase"].std(ddof=1)
    df4["z_rp_spec4"] = (df4["relative_purchase"] - mean_rp4)/std_rp4

    assert len(df4) == 324
    assert df4["operation_date"].nunique() ==52

    assert abs(df4["z_rp_spec4"].mean()) < 1e-12
    assert abs(df4["z_rp_spec4"].std(ddof=1)-1.0) < 1e-12

    reg_4 =  f"AY_4 ~ z_rp_spec4 + {fe_terms}"
    models[4] = smf.ols(reg_4, data=df4).fit(cov_type="cluster", cov_kwds={"groups": df4["operation_date"]}, use_t=True)

    print("\n=================== OLS REGRESSION RESULTS ======================")
    for spec_num, res in models.items(): 
        n_obs = int(res.nobs)
        n_clusters = len(np.unique(res.cov_kwds["groups"]))
        print(f"Spec {spec_num}: N = {n_obs}, clusters = {n_clusters}")
    
    assert models[1].nobs == 345 and len(np.unique(models[1].cov_kwds["groups"])) ==53
    assert models[2].nobs == 345 and len(np.unique(models[2].cov_kwds["groups"])) ==53
    assert models[3].nobs == 345 and len(np.unique(models[3].cov_kwds["groups"])) ==53
    assert models[4].nobs == 324 and len(np.unique(models[4].cov_kwds["groups"])) ==52

    return models 


def interaction_effects(models):

    t2 = models[2].t_test("z_rp + isl_rp =0").summary_frame()
    t2["spec"] = 2
    t2["effect"] = "beta1 + beta3: small issue"
    
    t3 = models[3].t_test("z_rp + vol_rp =0").summary_frame()
    t3["spec"] = 3
    t3["effect"] = "beta1 + beta3: volatile market"

    df_effects = pd.concat([t2,t3], ignore_index=True)

    if "post_eff" in df_effects.columns:
        df_effects = df_effects.rename(columns={"post_eff": "coef"})
    assert len(df_effects) == 2

    coef2_expected = models[2].params["z_rp"] + models[2].params["isl_rp"]
    coef3_expected = models[3].params["z_rp"] + models[3].params["vol_rp"]

    assert abs(df_effects.loc[df_effects["spec"]==2, 'coef'].item() - coef2_expected)< 1e-12
    assert abs(df_effects.loc[df_effects["spec"]==3, 'coef'].item() - coef3_expected)< 1e-12

    return df_effects





def regression_results_table(models):

    tables=[]

    for spec_num, res in models.items(): 

        table = pd.DataFrame({"coef":res.params,
        "se": res.bse,
        "t": res.tvalues,
        "p": res.pvalues})

        ci = res.conf_int()
        table["ci_low"] = ci[0]
        table["ci_high"] = ci[1]

        table = table.reset_index().rename(columns={"index": 'term'})

        table["spec"] = spec_num
        table["n_obs"] = int(res.nobs)
        table["n_clusters"] = len(np.unique(res.cov_kwds["groups"]))
        table["r2"] = res.rsquared

        tables.append(table)
    
    results_df = pd.concat(tables, ignore_index=True)

    expected_total_rows = sum(len(res.params) for res in models.values())
    assert len(results_df) == expected_total_rows

    return results_df





if __name__ == "__main__": 

    prices, date_to_day, day_to_date = build_step1_prices()
    purchases = load_and_prepare_purchases()
    volatility_df = compute_volatility(prices, date_to_day, purchases["operation_date"])

    reg_df  = build_regression_dataset(purchases, volatility_df)
    reg_df = standardise_explanatory_variables(reg_df)
    
    models = run_regressions(reg_df)

    print(models[1].summary())

    df_effects = interaction_effects(models)
    results_table = regression_results_table(models)

    print("\nInteraction Effects")
    print(df_effects[["spec", "effect", 'coef', "std err", 't', "P>|t|" ]])

    print("\nRegression Results Table (First 10 rows):")
    print(results_table.head(10))

    output_dir = PROJECT_ROOT / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    reg_df.to_csv(output_dir/"step10_regressions_dataset.csv", index=False)
    results_table.to_csv(output_dir/"step10_regression_results.csv", index=False)
    df_effects.to_csv(output_dir/"step10_interaction_effects.csv", index=False)
