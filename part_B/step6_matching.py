# first run business_day.py and step5_operations.py 

import pandas as pd 
import numpy as np 
from pathlib import Path 

PROJECT_ROOT = Path(__file__).resolve().parent.parent 

path = PROJECT_ROOT / "output" / "step5_candidates.csv"

candidates = pd.read_csv(path, parse_dates=["operation_date", "prev_date", "redemption_date"])
print("Shape:", candidates.shape)
print(candidates.head())

purchased_rows = candidates[candidates["purchased"]==1]
purchased_rows = purchased_rows.sort_values(by=["operation_date","maturity"])
purchased_rows = purchased_rows.reset_index(drop=True)

assert len(purchased_rows) == 361 

isin_shorter = []
isin_longer = []
maturity_shorter = []
maturity_longer = []
weight_longer = []
weight_shorter = []
match_type = []

for i in range(len(purchased_rows)):
    this_operation = purchased_rows["operation_date"].iloc[i]
    this_sector = purchased_rows["sector"].iloc[i]
    this_maturity = purchased_rows["maturity"].iloc[i]
    pool = candidates[candidates["operation_date"]==this_operation]
    pool = pool[pool["sector"]==this_sector]
    pool = pool[pool["purchased"]==0]
    shorter = pool[pool["maturity"]< this_maturity]
    shorter = shorter.sort_values(by="maturity")
    longer = pool[pool["maturity"] > this_maturity]
    longer = longer.sort_values(by="maturity")
    number_shorter = len(shorter)
    number_longer = len(longer)
    if number_shorter > 0:
        name_shorter = shorter["isin"].iloc[-1]
        value_shorter = shorter["maturity"].iloc[-1]
    else: 
        name_shorter = ""
        value_shorter = np.nan 
    if number_longer > 0:
        name_longer = longer["isin"].iloc[0]
        value_longer = longer["maturity"].iloc[0]
    else: 
        name_longer = ""
        value_longer = np.nan
    if number_shorter > 0:
        if number_longer >0:
            below = (value_longer - this_maturity) / (value_longer - value_shorter)
            above = (this_maturity - value_shorter) / (value_longer - value_shorter)
            kind = "bracketed"
        else: 
            below = 1.0
            above = 0.0
            kind = "nearest-neighbour"
    else: 
        if number_longer > 0:
            below = 0.0
            above = 1.0
            kind = "nearest-neighbour"
        else: 
            below = np.nan
            above = np.nan
            kind = "unmatched"
    isin_shorter.append(name_shorter)
    isin_longer.append(name_longer)
    maturity_longer.append(value_longer)
    maturity_shorter.append(value_shorter)
    weight_shorter.append(below)
    weight_longer.append(above)
    match_type.append(kind)


purchased_rows["isin_shorter"]= isin_shorter
purchased_rows["isin_longer"]=isin_longer
purchased_rows["maturity_longer"]=maturity_longer
purchased_rows["maturity_shorter"]=maturity_shorter 
purchased_rows["weight_shorter"]=weight_shorter
purchased_rows["weight_longer"]=weight_longer
purchased_rows["match_type"] = match_type

assert len(purchased_rows) == 361
assert purchased_rows.duplicated(subset=["operation_date", "isin"]).sum() == 0
matched = purchased_rows[purchased_rows["match_type"]!="unmatched"]
assert (matched["weight_shorter"]>=0).all()
assert (matched["weight_shorter"]<=1).all()
assert (matched["weight_longer"]>=0).all()
assert (matched["weight_longer"]<=1).all()

weight_total = matched["weight_shorter"] + matched["weight_longer"]
assert (weight_total -1).abs().max() < 1e-12

bracketed = purchased_rows[purchased_rows["match_type"]=="bracketed"]
assert (bracketed["maturity_shorter"]<bracketed["maturity"]).all()
assert (bracketed["maturity_longer"]>bracketed["maturity"]).all()

#checking how good the comparisons are by sector and kind of match
match_counts = purchased_rows.groupby(["sector","match_type"]).size()
match_counts = match_counts.reset_index()
match_counts = match_counts.rename(columns={0: "observations"})

print("Step 6: comparison quality by sector and kind of match")
print(match_counts)

match_counts.to_csv(PROJECT_ROOT / "output" / "step6_match_quality.csv", index=False)

cols = ["operation_date", "t0", "prev_date", "isin", "sector", "maturity", "isin_shorter", "maturity_shorter", "weight_shorter",
        "isin_longer", "maturity_longer", "weight_longer", "match_type"]

step6_table = purchased_rows[cols]

print("Step 6 table: first rows of the comparison table")
print(step6_table.head())

print("Total observations:", len(step6_table))

step6_table.to_csv(PROJECT_ROOT / "output" / "step6_matches.csv", index=False)



