import pandas as pd
from pathlib import Path
from common.business_days import (build_calendar)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRICES_PATH = PROJECT_ROOT/"data"/"gilt_prices_daily.csv"
OPERATIONS_PATH = PROJECT_ROOT/"data"/"purchase_operations.csv"



prices = pd.read_csv(PRICES_PATH, parse_dates=['date', 'redemption_date'])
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
right_on=["date","isin"], how="inner")

assert len(gilt_in_issue) < len(gilt_operation_join)
assert (gilt_in_issue.duplicated(subset=["operation_date", "isin"]).sum()==0)


print("Step 5.4 complete")