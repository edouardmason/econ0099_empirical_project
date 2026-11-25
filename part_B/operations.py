import pandas as pd
from pathlib import Path
from common.business_days import (build_calendar, classify_maturity, remaining_maturity)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRICES_PATH = PROJECT_ROOT/"data"/"gilt_prices_daily.csv"
OPERATIONS_PATH = PROJECT_ROOT/"data"/"purchase_operations.csv"
OUTPUT_DIR = PROJECT_ROOT/"output"
CANDIDATES_OUTPUT_PATH = OUTPUT_DIR/"step5_candidates.csv"

#Steps 5.1-5.5
def build_candidate_panel(prices, raw_operations):

    date_to_day, day_to_date = build_calendar(prices)
    raw_operations_data = pd.read_csv(OPERATIONS_PATH, parse_dates=["operation_date", "prev_business_date"])

    #5.1
    num_unique_ops = pd.DataFrame({"operation_date": sorted(raw_operations_data["operation_date"].unique())})

    assert len(num_unique_ops) ==54


    num_unique_ops["t0"] = num_unique_ops["operation_date"].map(date_to_day)
    num_unique_ops["prev_date"] = (num_unique_ops["t0"]-1).map(day_to_date)


    assert num_unique_ops["t0"].isna().sum()==0
    assert (num_unique_ops["prev_date"].isna().sum()==0)


    aug_8_row = num_unique_ops.loc[num_unique_ops["operation_date"] == pd.Timestamp("2016-08-08")].iloc[0]

    assert aug_8_row["t0"]==17
    assert aug_8_row["prev_date"]==pd.Timestamp('2016-08-05')

    course_prev_dates = raw_operations_data[["operation_date", "prev_business_date"]].drop_duplicates()
    assert len(course_prev_dates)==54

    calendar_cross_check = pd.merge(num_unique_ops, course_prev_dates, on="operation_date", how="inner")
    assert len(calendar_cross_check) == 54

    assert(calendar_cross_check["prev_date"] == calendar_cross_check["prev_business_date"]).all()


    print('Step 5.1 checks have been passed')


    #5.2

    gilts = (prices[["isin", "redemption_date"]].drop_duplicates().sort_values(by="redemption_date").reset_index(drop=True))

    assert (len(gilts)==44)
    assert (gilts["isin"].duplicated().sum()==0)
    assert (gilts["redemption_date"].isna().sum()==0)

    print("5.2 checks passed.")


    #5.3

    gilt_operation_join = pd.merge(num_unique_ops, gilts, how="cross")

    expected_rows = len(num_unique_ops)* len(gilts)

    assert (len(gilt_operation_join)==expected_rows)
    assert len(gilt_operation_join)==2376
    assert (gilt_operation_join.duplicated(subset=["operation_date", "isin"]).sum()==0)
    assert gilt_operation_join.isna().sum().sum()==0

    print("5.3 checks passed")


    #5.4

    prices_in_issue = prices[["date", "isin"]].drop_duplicates()

    gilt_in_issue = pd.merge(gilt_operation_join, prices_in_issue, left_on=["prev_date", "isin"],
    right_on=["date","isin"], how="inner").drop(columns=["date"])

    assert len(gilt_in_issue) == 2284
    assert (gilt_in_issue.duplicated(subset=["operation_date", "isin"]).sum()==0)


    print("Step 5.4 complete")


    #5.5

    gilt_in_issue["maturity"] = remaining_maturity(gilt_in_issue["redemption_date"], gilt_in_issue["operation_date"])
    assert (gilt_in_issue["maturity"].isna().sum()==0)

    gilt_in_issue["sector"] = gilt_in_issue["maturity"].apply(classify_maturity)

    eligible_gilts = (gilt_in_issue.loc[gilt_in_issue["sector"] != "ineligible"].reset_index(drop=True).copy())

    assert (eligible_gilts["maturity"]>=3.0).all()
    assert set(eligible_gilts["sector"].unique()) == {"3-7", "7-15", "15+"}
    assert len(eligible_gilts) ==1851
    assert eligible_gilts.duplicated(subset=["operation_date", "isin"]).sum()==0

    print("Step 5.5 complete")

    return eligible_gilts

#Step 5.6 

def mark_purchased_gilts(eligible_gilts, raw_operations_data):

    rows_before = len(eligible_gilts)

    purchased_gilts = raw_operations_data[["operation_date", "isin"]].drop_duplicates().copy()
    purchased_gilts["purchased"]=1

    eligible_gilts = pd.merge(eligible_gilts, purchased_gilts, on=["operation_date", "isin"], how="left")

    eligible_gilts["purchased"] = eligible_gilts["purchased"].fillna(0).astype(int)

    num_purchases = len(raw_operations_data)
    assert len(eligible_gilts) ==rows_before
    assert eligible_gilts["purchased"].sum() == num_purchases
    assert eligible_gilts.duplicated(subset=["operation_date", "isin"]).sum()==0

    eligible_per_operation = eligible_gilts.groupby("operation_date").size()
    assert (eligible_per_operation >=30).all() and (eligible_per_operation <=40).all()

    print("Step 5.6 completed")

    return eligible_gilts


def build_candidates():
    prices = pd.read_csv(PRICES_PATH, parse_dates=["date","redemption_date"])
    raw_operations_data = pd.read_csv(OPERATIONS_PATH, parse_dates=["operation_date", "prev_business_date"])

    eligible_gilts = build_candidate_panel(prices, raw_operations_data)
    candidates = mark_purchased_gilts(eligible_gilts, raw_operations_data)

    return candidates

if __name__ == '__main__': 
    candidates = build_candidates()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(CANDIDATES_OUTPUT_PATH, index=False)