
import numpy as np 
import pandas as pd
from pathlib import Path

from common.business_days import build_step1_prices
from part_B.operations import OPERATIONS_PATH, PROJECT_ROOT 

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

    target_cols = ["relative_purchase", "duration_value", "issue_size_illiquity"]

    assert ((purchases['relative_purchase']>0) & (purchases["relative_purchase"]<1)).all()

    example_mask = (purchases["isin"] == "GB00B4YRFP41") & (purchases["operation_date"] ==pd.Timestamp("2016-08-08"))

    assert example_mask.sum()==1

    example_row = purchases.loc[example_mask].iloc[0]

    assert (round(example_row["relative_purchase"], 4)==0.0183)
    assert (round(example_row["duration_value"], 4)==0.1726)
    (round(example_row["issue_size_illiquidity"], 4)==-10.2661)

    return purchases

if __name__ == "__main__": 
    purchases = load_and_prepare_purchases()

    cols_explanatory_var = ["relative_purchase", "duration_value", "issue_size_illiquidity"]
    print("i")
    print("i")
    print("i")
    print("i")
    print("i")
    print("i")
    print("i")
    print("---------------------")
    print("Summary Statistics:")
    print(purchases[cols_explanatory_var].describe())
