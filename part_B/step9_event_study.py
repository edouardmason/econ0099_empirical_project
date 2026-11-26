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
count = operation_average.grouby("h")["AY"].count()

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
clean_estimate = clean_operation.reset_index()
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
ax.fill_between(event_study["h"], event_study["ci_low"], event_study["ci_high"], alpha=0.3, color="Darkblue", label= "95% cinfidence interval")
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0,0,1,color="r", label="operation day")
ax.set_xlabel("Business days from the operation (h)", fontsize=15)
ax.set_ylabel("Cumulative abnnormal yield change, basis points", fontsize=15)
operations_in_panel = panel["operation_date"].nunique()
ax.set_title(f"Figure 4: event study of {len(panel)} rows from {operations_in_panel} operations", fontsize=16)
ax.legend(loc="best", fontsize=12)
plt.tight_layout()
fig.savefig(PROJECT_ROOT / "output" / "figure4_event_study.png", dpi=200)
