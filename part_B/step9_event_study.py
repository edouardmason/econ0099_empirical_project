# first run common/business_days.py and previous steps in part B

import pandas as pd 
import numpy as np  
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path
from scipy.stats import t as student_t

plt.rcParams["figure.figsize"]=(11,5)

sns.set_theme()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
path = PROJECT_ROOT / "output" / "step7_event_panel.csv"

panel = pd.read_csv(path, parse_dates=["operation_date", "date_h"])
print("Panel shape:", panel.shape)

#Avrg, std and CI

operation_average = panel.groupby(["operation_date", "h"])["AY"].mean()
operation_average = operation_average.reset_index()
print("Operation averages:", len(operation_average))

estimate = operation_average.groupby("h")["AY"].mean()
spread = operation_average.groupby("h")["AY"].std()
count = operation_average.groupby("h")["AY"].count()

event_study = pd.DataFrame({
    "h": estimate.index,
    "AY_hat": estimate.values,
    "sd": spread.values,
    "operations": count.values
})

event_study["se"] = event_study["sd"] / np.sqrt(event_study["operations"])
event_study["critical"] = student_t.ppf(0.975, event_study["operations"]-1)
event_study["ci_low"] = event_study["AY_hat"] - event_study["critical"]*event_study["se"]
event_study["ci_high"] = event_study["AY_hat"] + event_study["critical"]*event_study["se"]

print("Step 9 event study (all rows, in basis points)")
print(event_study)

event_study.to_csv(PROJECT_ROOT / "output" / "step9_event_study_all.csv", index=False)

#same, but this time only uncontaminated rows
clean_panel = panel[panel["contaminated"]==0]
print("Uncontaminated rows:", len(clean_panel))

clean_operation = clean_panel.groupby(["operation_date", "h"])["AY"].mean()
clean_operation = clean_operation.reset_index()
clean_estimate = clean_operation.groupby("h")["AY"].mean()
clean_spread = clean_operation.groupby("h")["AY"].std()
clean_count = clean_operation.groupby("h")["AY"].count()

event_study_clean = pd.DataFrame({
    "h": clean_estimate.index,
    "AY_hat": clean_estimate.values,
    "sd": clean_spread.values,
    "operations": clean_count.values
})

event_study_clean["se"] = event_study_clean["sd"] / np.sqrt(event_study_clean["operations"])
event_study_clean["critical"] = student_t.ppf(0.975, event_study_clean["operations"]-1)
event_study_clean["ci_low"] = event_study_clean["AY_hat"] - event_study_clean["critical"]*event_study_clean["se"]
event_study_clean["ci_high"] = event_study_clean["AY_hat"] + event_study_clean["critical"]*event_study_clean["se"]

print("Step 9 event study, only uncontaminated rows (in basis points)")
print(event_study_clean)

event_study_clean.to_csv(PROJECT_ROOT / "output" / "step9_event_study_clean.csv", index=False)

# Event-study figure 
fig, ax = plt.subplots()
ax.plot(event_study["h"], event_study["AY_hat"], "s-", label="Average abnormal yield change", color="Darkblue", linewidth=2)
ax.fill_between(event_study["h"], event_study["ci_low"], event_study["ci_high"], alpha=0.3, color="Darkblue", label= "95% confidence interval")
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0,0,1,color="r", label="operation day")
ax.set_xlabel("Business days from the operation (h)", fontsize=15)
ax.set_ylabel("Cumulative abnormal yield change, basis points", fontsize=15)
operations_in_panel = panel["operation_date"].nunique()
ax.set_title(f"Figure 4: event study of {len(panel)} rows from {operations_in_panel} operations", fontsize=16)
ax.legend(loc="best", fontsize=12)
plt.tight_layout()
fig.savefig(PROJECT_ROOT / "output" / "figure4_event_study.png", dpi=200)

#operation-day test 

panel = panel.sort_values(by=["operation_date", "isin", "h"])
panel = panel.reset_index(drop=True)
previous_operation = panel["operation_date"].shift(1)
previous_isin = panel["isin"].shift(1)
previous_h = panel["h"].shift(1)
previous_AY = panel["AY"].shift(1)

step_check = (panel["operation_date"] == previous_operation) & (panel["isin"]== previous_isin) & (panel["h"]==previous_h+1)

panel["dAY"] = np.nan
panel.loc[step_check, "dAY"] = panel["AY"] - previous_AY
pre_days = panel[panel["h"]>=-4]
pre_days = pre_days[pre_days["h"]<=-1]

normal_change = pre_days.groupby(["operation_date", "isin"])["dAY"].mean()
normal_change = normal_change.reset_index()
normal_change = normal_change.rename(columns={"dAY":"dAY_pre"})

on_operation = panel[panel["h"]==0]
on_operation = on_operation[["operation_date", "isin", "dAY"]]
operation_day = pd.merge(on_operation,normal_change, on=["operation_date", "isin"], how="inner")
operation_day["OD"] = operation_day["dAY"] - operation_day["dAY_pre"]
operation_day = operation_day.dropna(subset=["OD"])

print("Observations in the operation-day test:", len(operation_day))

od_per_operation = operation_day.groupby("operation_date")["OD"].mean()
od_mean = od_per_operation.mean()
od_sd = od_per_operation.std()
od_count = od_per_operation.count()
od_se = od_sd / np.sqrt(od_count)
od_critical = student_t.ppf(0.975, od_count -1)
od_low = od_mean - od_critical * od_se
od_high = od_mean + od_critical * od_se 
od_t = od_mean / od_se

print("Step 9, operation-day effect (basis points)")
print("Operations:", od_count)
print("Average OD:", od_mean)
print("Standard error:", od_se)
print("95% interval:", od_low, "to", od_high)
print("t statistic:", od_t)

# Reversal 

clean_panel = panel[panel["contaminated"]==0]
at_four = clean_panel[clean_panel["h"]==4]
at_four = at_four[["operation_date", "isin", "AY"]]
at_four = at_four.rename(columns={"AY": "AY_4"})
at_zero = clean_panel[clean_panel["h"]==0]
at_zero = at_zero[["operation_date", "isin", "AY"]]
at_zero = at_zero.rename(columns={"AY": "AY_0"})

reversal = pd.merge(at_four, at_zero, on=["operation_date", "isin"], how="inner")
reversal = pd.merge(reversal, normal_change, on=["operation_date", "isin"], how="inner")
reversal["Reversal"] = (reversal["AY_4"] - reversal["AY_0"]) - 4 * reversal["dAY_pre"]
reversal = reversal.dropna(subset=["Reversal"])

print("Observations in the reversal test:", len(reversal))

rev_per_operation = reversal.groupby("operation_date")["Reversal"].mean()
rev_mean = rev_per_operation.mean()
rev_sd = rev_per_operation.std()
rev_count = rev_per_operation.count()
rev_se = rev_sd / np.sqrt(rev_count)
rev_critical = student_t.ppf(0.975, rev_count - 1)
rev_low = rev_mean - rev_critical * rev_se
rev_high = rev_mean + rev_critical * rev_se
rev_t = rev_mean / rev_se

print("Step 9, reversal over the four days after the operation (basis points)")
print("Operations:", rev_count)
print("Average reversal:", rev_mean)
print("Standard error:", rev_se)
print("95% interval:", rev_low, "to", rev_high)
print("t stat:", rev_t)

step9_tests = pd.DataFrame({
    "test": ["operation-day effect OD", "reversal to h = 4"],
    "observations": [len(operation_day), len(reversal)],
    "operations": [od_count, rev_count],
    "average_bp": [od_mean, rev_mean],
    "standard_error_bp": [od_se, rev_se], 
    "ci_low_bp": [od_low, rev_low],
    "ci_high_bp": [od_high, rev_high],
    "t_statistic": [od_t, rev_t]
})

print("Step 9 tests table")
print(step9_tests)

step9_tests.to_csv(PROJECT_ROOT / "output" / "step9_operation_day_test.csv", index=False)
