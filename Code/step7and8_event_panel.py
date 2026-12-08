# first run common/business_days.py and previous steps in part B

import pandas as pd 
import numpy as np  
import matplotlib.pyplot as plt 
import seaborn as sns 
import statsmodels.formula.api as smf 
from sklearn.preprocessing import scale
from pathlib import Path

plt.rcParams["figure.figsize"]=(11,5)
sns.set_theme()

PROJECT_ROOT = Path(__file__).resolve().parent.parent 

path = PROJECT_ROOT / "output" / "step6_matches.csv"
matches = pd.read_csv(path, parse_dates=["operation_date", "prev_date"])

path = PROJECT_ROOT / "output" / "step1_prices.csv"
prices = pd.read_csv(path, parse_dates=["date", "redemption_date"])

path = PROJECT_ROOT / "data" / "purchase_operations.csv"
operations = pd.read_csv(path, parse_dates=["operation_date", "prev_business_date"])

print("Matches shape:", matches.shape)
print("Prices shape:", prices.shape)


matched = matches[matches["match_type"] != "unmatched"]
print("Matched observations entering the panel:", len(matched))
assert len(matched) == 345

# STEP 7 


#7.1 
horizons = pd.DataFrame({"h":range(-5,11)})
print("Horizons:", len(horizons))
assert len(horizons)==16

#7.2 
panel = pd.merge(matched, horizons, how="cross")
assert len(panel)==345*16 

panel["t"] = panel["t0"] + panel["h"]

calendar = prices[["t", "date"]]
calendar = calendar.drop_duplicates()
calendar = calendar.rename(columns={"date": "date_h"})

panel = pd.merge(panel, calendar, on="t", how="left")
assert len(panel) == 345*16
assert panel["date_h"].isna().sum() == 0

#7.3
lookup = prices[["isin", "t", "y_bp", "clean_price"]]
lookup_purchased = lookup.rename(columns={"y_bp": "y_purchased", "clean_price": "price_purchased"})
panel = pd.merge(panel, lookup_purchased, on=["isin", "t"], how="left")
assert len(panel)==345*16

lookup_shorter = lookup.rename(columns={"isin": "isin_shorter", "y_bp":"y_shorter", "clean_price": "price_shorter"})
panel = pd.merge(panel, lookup_shorter, on=["isin_shorter", "t"], how="left")
assert len(panel)==345*16

lookup_longer = lookup.rename(columns={"isin": "isin_longer", "y_bp":"y_longer", "clean_price": "price_longer"})
panel = pd.merge(panel, lookup_longer, on=["isin_longer", "t"], how="left")
assert len(panel)==345*16

#7.4

panel["term_y_shorter"] = panel["weight_shorter"] * panel["y_shorter"]
panel["term_y_longer"] = panel["weight_longer"] * panel["y_longer"]

panel["term_price_shorter"] = panel["weight_shorter"] * panel["price_shorter"]
panel["term_price_longer"] = panel["weight_longer"] * panel["price_longer"]

panel.loc[panel["weight_shorter"]==0, "term_y_shorter"]=0.0
panel.loc[panel["weight_longer"]==0, "term_y_longer"]=0.0

panel.loc[panel["weight_shorter"]==0, "term_price_shorter"]=0.0
panel.loc[panel["weight_longer"]==0, "term_price_longer"]=0.0

panel["y_comparison"] = panel["term_y_shorter"] + panel["term_y_longer"]
panel["price_comparison"] = panel["term_price_shorter"] + panel["term_price_longer"]

#7.5

#base for baseline day
base = panel[panel["h"]==-1]
base = base[["operation_date", "isin", "y_purchased", "y_comparison", "price_purchased", "price_comparison"]]
base = base.rename(columns={
    "y_purchased": "y_purchased_base",
    "y_comparison": "y_comparison_base",
    "price_purchased": "price_purchased_base",
    "price_comparison": "price_comparison_base"
})

panel = pd.merge(panel, base, on=["operation_date", "isin"], how="left")
assert len(panel) == 345*16

#AY for abnormal yield 
panel["AY"] = (panel["y_purchased"]-panel["y_purchased_base"]) - (panel["y_comparison"]-panel["y_comparison_base"])

#AP for abnormal price 
panel["AP"] = (panel["price_purchased"]-panel["price_purchased_base"]) - (panel["price_comparison"]-panel["price_comparison_base"])

#checks 
at_minus_one = panel[panel["h"]==-1]
assert len(at_minus_one)==345
assert at_minus_one["AY"].abs().max()<1e-12 #abnormal yield on the baseline day itself should be zero by construction 
assert at_minus_one["AP"].abs().max()<1e-12 #abnormal price, same logic 

print("Step 7: panel rows:", len(panel))
print("Rows with a usable abnormal yield change:", panel["AY"].notna().sum())

#STEP 8 

purchases = operations[["operation_date", "isin"]]
purchases = purchases.drop_duplicates()
print("Gilt-operation purchases:", len(purchases))

observations = matched[["operation_date", "isin", "isin_shorter", "isin_longer"]]
later = purchases.rename(columns={"operation_date": "later_date"})
pairs = pd.merge(observations, later, on="isin", how="left")
pairs = pairs[pairs["later_date"]>pairs["operation_date"]]

#date of the 1st operation after it bought the same guilt
next_purchased = pairs.groupby(["operation_date", "isin"])["later_date"].min()
next_purchased = next_purchased.reset_index()
next_purchased = next_purchased.rename(columns={"later_date": "next_purchased"})


#same, for the shorter comparison guilt 
later_shorter = purchases.rename(columns={"isin": "isin_shorter", "operation_date": "later_date_shorter"})
pairs_shorter = pd.merge(observations, later_shorter, on="isin_shorter", how="left")
pairs_shorter = pairs_shorter[pairs_shorter["later_date_shorter"]>pairs_shorter["operation_date"]]
next_shorter = pairs_shorter.groupby(["operation_date", "isin"])["later_date_shorter"].min() #ISIN of the purchased gilt!!
next_shorter = next_shorter.reset_index()
next_shorter = next_shorter.rename(columns={"later_date_shorter": "next_shorter"})

#again, for the longer comparison guilt 
later_longer = purchases.rename(columns={"isin": "isin_longer", "operation_date": "later_date_longer"})
pairs_longer = pd.merge(observations, later_longer, on="isin_longer", how="left")
pairs_longer = pairs_longer[pairs_longer["later_date_longer"]>pairs_longer["operation_date"]]
next_longer = pairs_longer.groupby(["operation_date", "isin"])["later_date_longer"].min() #ISIN of the purchased gilt!!
next_longer = next_longer.reset_index()
next_longer = next_longer.rename(columns={"later_date_longer": "next_longer"})


panel = pd.merge(panel, next_purchased, on=["operation_date", "isin"], how="left")
panel = pd.merge(panel, next_shorter, on=["operation_date", "isin"], how="left")
panel = pd.merge(panel, next_longer, on=["operation_date", "isin"], how="left")

assert len(panel) == 345 *16

#1st of the 3 dates when the CB (re)purchases any of the 3 gilts 
panel["next_any"] = panel[["next_purchased","next_shorter", "next_longer"]].min(axis=1)

panel["contaminated"]=0
after_operation = panel["h"]>0
reached_next = panel["date_h"] >= panel["next_any"]
panel.loc[after_operation & reached_next, "contaminated"]=1

#check no pre-operation row was flagged by mistake
not_after = panel[panel["h"]<=0]
assert not_after["contaminated"].sum() ==0

after_rows = panel[panel["h"]>0]
contamination_share = after_rows.groupby("h")["contaminated"].mean()
contamination_share=contamination_share.reset_index()
contamination_share=contamination_share.rename(columns={"contaminated": "share_contaminated"})

print("Step 8: share of contaminated rows at each event day")
print(contamination_share)

contamination_share.to_csv(PROJECT_ROOT / "output" /"step8_contamination.csv", index=False)

cols = ["operation_date", "t0", "isin", "sector", "maturity", "match_type", "h", "t",
        "date_h", "isin_shorter", "weight_shorter",
        "isin_longer", "weight_longer", "y_purchased", "y_comparison", "price_purchased",
        "price_comparison", "AY", "AP", "contaminated"]

event_panel = panel[cols]

event_panel = event_panel.sort_values(by=["operation_date", "isin", "h"])

print("First rows of steps 7 & 8 panel:")
print(event_panel.head())
print("Panel rows:", len(event_panel))

event_panel.to_csv(PROJECT_ROOT / "output" / "step7_event_panel.csv", index=False)
