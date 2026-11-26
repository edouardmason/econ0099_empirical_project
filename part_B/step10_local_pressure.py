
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

    assert operations.loc[operations["operation_date"]== "2016-08-08", "n_days"].item()==15
    assert not operations["volatility"].isna().any()
    assert (operations["volatility"]>0).all()

    return operations


def build_regression_dataset(purchases, volatility_df): 
    df = purchases.merge(volatility_df[["operation_date", "volatility"]], on="operation_date", how="left")

    assert len(df) == 361

    panel_path = PROJECT_ROOT/"output"/"step7_event_panel.csv"
    panel = pd.read_csv(panel_path, parse_dates=["operation_date", "date_h"])
    
    AY_0 = panel.loc[panel["h"]==0, ["operation_date", "isin", "AY"]].rename(columns={"AY":"AY_0"})

    df = df.merge(AY_0, on=["operation_date", "isin"], how="left")
    assert len(df) == 361


    AY_4 = panel.loc[panel["h"]==4, ["operation_date", "isin", "AY"]].rename(columns={"AY":"AY_4", "contaminated": "contaminated_4"})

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

        assert abs(df[z_col].mean() < 1e-12)
        assert abs(df[z_col].std(ddof=1)-1.0) < 1e-12

        df["isl_rp"] = df["z_rp"] * df["z_isl"]
        df["vol_rp"] = df["z_rp"] * df["z_vol"]

        return df

if __name__ == "__main__": 

    prices, date_to_day, day_to_date = build_step1_prices()

    purchases = load_and_prepare_purchases()

    volatility_df = compute_volatility(prices, date_to_day, purchases["operation_date"])
    purchases = purchases.merge(volatility_df[["operation_date", "volatility"]], on="operation_date", how="left")


    cols_explanatory_var = ["relative_purchase", "issue_size_illiquidity", "volatility"]
    
    print("\n\n----------------------------------------------------------------")
    print("Summary Statistics:\n")
    print(purchases[cols_explanatory_var].describe())
    
    reg_df  = build_regression_dataset(purchases, volatility_df)
    print("Regression dataset checks passed.")

    reg_df = standardise_explanatory_variables(reg_df)
    assert len(reg_df) == 345
    print("Variables have been standardised")