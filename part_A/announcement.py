# need to run common/business_days.py first (as it generates output/step1_prices.csv, read by this file)

import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from pathlib import Path 

plt.rcParams["figure.figsize"] = (11,5)
sns.set_theme()

PROJECT_ROOT = Path(__file__).resolve().parent.parent 

path = PROJECT_ROOT / "output" / "step1_prices.csv"
prices = pd.read_csv(path, parse_dates=["date", "redemption_date"])

print(prices.head())
print("Shape:", prices.shape)

# STEP 2

#Figure 1 
announcement_date = pd.Timestamp("2016-08-04")
previous_date = pd.Timestamp("2016-08-03")

announcement = prices[prices["date"]==announcement_date]
previous_day = prices[prices["date"]==previous_date]

t_announcement = announcement["t"].iloc[0]
t_previous = previous_day["t"].iloc[0]

print("Business day number of August 4th, 2016:", t_announcement) # should get 15
print("Business day number of August 3rd, 2016:", t_previous) # should get 14

print("Gilts prices on August 4th, 2016:", len(announcement)) 

fig, ax = plt.subplots()
ax.scatter(announcement["maturity"], announcement["delta_y_bp"], marker="o")
ax.axvline(3,0,1,color="r", label="3 years: eligibility boundary")
ax.axvline(7,0,1,color="grey",label="7 years")
ax.axvline(15,0,1,color="grey", label="15 years")
ax.set_xlabel("Remaining maturity in years",fontsize=15)
ax.set_ylabel("Yield change on August 4th, 2016, basis points",fontsize=15)
ax.set_title("Figure 1: announcement-day yield change by maturity", fontsize=16)
ax.legend(loc="best", fontsize=12)
plt.tight_layout()
fig.savefig(PROJECT_ROOT / "output" /"figure1_announcement_maturity.png",dpi=200)


# Figure 2
duration_before = previous_day[["isin","modified_duration"]]
duration_before = duration_before.rename(columns={"modified_duration":"duration_3aug"})

announcement_duration = pd.merge(announcement, duration_before, on="isin", how="inner")
assert len(announcement_duration) == len(announcement)

eligible_announcement = announcement_duration[announcement_duration["maturity"]>=3]
ineligible_announcement = announcement_duration[announcement_duration["maturity"]<3]

fig, ax = plt.subplots()
ax.scatter(eligible_announcement["duration_3aug"], eligible_announcement["delta_y_bp"], marker="x", color="Darkblue", label="eligible (maturity at least 3 years)")
ax.scatter(ineligible_announcement["duration_3aug"], ineligible_announcement["delta_y_bp"], marker="o", color="#9FC332FF", label="ineligible (maturity less than 3 years)")
ax.set_xlabel("Modified duration at the close on August 3rd, 2016",fontsize=15)
ax.set_ylabel("Yield change on August 4th, 2016, basis points",fontsize=15)
ax.set_title("Figure 2: announcement-day yield change by duration", fontsize=16)
ax.legend(loc="best", fontsize=12)
plt.tight_layout()
fig.savefig(PROJECT_ROOT / "output" /"figure2_announcement_duration.png",dpi=200)

# Table 

daily_group = prices.groupby(["t", "sector"])["delta_y_bp"].mean()
daily_group = daily_group.reset_index()
groups = ["ineligible", "3-7", "7-15", "15+"]
announcement_move = []
normal_sd = []
normal_days = []

for g in groups:
    one_group = daily_group[daily_group["sector"]==g]
    on_announcement = one_group[one_group["t"]==t_announcement]
    move = on_announcement["delta_y_bp"].iloc[0]
    before = one_group[one_group["t"]>=2]
    before = before[before["t"]<=t_previous]
    assert len(before)==13
    sd = before["delta_y_bp"].std()
    announcement_move.append(move)
    normal_sd.append(sd)
    normal_days.append(move/sd)

#additional row: same 3 nb, but pooled over all gilts 
pooled_daily = prices.groupby("t")["delta_y_bp"].mean()
pooled_daily = pooled_daily.reset_index()
pooled_on_announcement = pooled_daily[pooled_daily["t"]==t_announcement]
pooled_move = pooled_on_announcement["delta_y_bp"].iloc[0]
pooled_before = pooled_daily[pooled_daily["t"]>=2]
pooled_before = pooled_before[pooled_before["t"]<=t_previous]
assert len(pooled_before)==13
pooled_sd = pooled_before["delta_y_bp"].std()
announcement_move.append(pooled_move)
normal_sd.append(pooled_sd)
normal_days.append(pooled_move/pooled_sd)

table_groups = ["ineligible", "3-7", "7-15", "15+", "pooled (all gilts)"]

step2_table = pd.DataFrame({
    "group": table_groups,
    "change_4aug_bp": announcement_move,
    "normal_sd_bp": normal_sd,
    "normal_days_of_movement": normal_days

})

print("Step 2 table: announcement-day move by group")

print(step2_table)

step2_table.to_csv(PROJECT_ROOT / "output" /"step2_announcement_table.csv", index=False)

# the first and last gilt of each maturity section on the announcement day 
before_announcement = prices[prices["t"]<t_announcement]
gilt_sd = before_announcement.groupby("isin")["delta_y_bp"].std()

section_edges = prices[prices["t"]==t_announcement]
section_edges = section_edges.sort_values(by="maturity")
section_edges["pre_announcement_sd_bp"] = section_edges["isin"].map(gilt_sd)
section_edges["pre_announcement_days_of_movement"] = section_edges["delta_y_bp"] / section_edges["pre_announcement_sd_bp"]

edge_section = []
edge_position = []
edge_gilt = []
edge_maturity = []
edge_move = []
edge_sd = []
edge_ratio = []
section_label = ["0-3", "3-7", "7-15", "15+"]
position_label = ["start", "end"]

for i in range(len(groups)):
    one_section = section_edges[section_edges["sector"]==groups[i]]
    edge_row = [one_section.iloc[0], one_section.iloc[-1]]
    for j in range(2):
        edge_section.append(section_label[i])
        edge_position.append(position_label[j])
        edge_gilt.append(edge_row[j]["gilt_name"])
        edge_maturity.append(edge_row[j]["maturity"])
        edge_move.append(edge_row[j]["delta_y_bp"])
        edge_sd.append(edge_row[j]["pre_announcement_sd_bp"])
        edge_ratio.append(edge_row[j]["pre_announcement_days_of_movement"])

edges_table = pd.DataFrame({
    "section": edge_section, 
    "position": edge_position,
    "gilt": edge_gilt,
    "maturity": edge_maturity,
    "change_4aug_bp": edge_move,
    "pre_announcement_sd_bp": edge_sd,
    "pre_announcement_days_of_movement": edge_ratio
})

print("Step 2 extra: the first and last gilt of each maturity section")
print(edges_table)

edges_table.to_csv(PROJECT_ROOT / "output" / "step2_section_boundaries.csv", index=False)

# STEP 3

eligible_rows=prices[prices["maturity"]>=3]
ineligible_rows=prices[prices["maturity"]<3]

#3.1 
mean_eligible = eligible_rows.groupby("t")["delta_y_bp"].mean()
mean_ineligible = ineligible_rows.groupby("t")["delta_y_bp"].mean()

gap = mean_eligible - mean_ineligible
gap = gap.reset_index()
gap = gap.rename(columns={"delta_y_bp": "G_t"})
gap = gap.dropna(axis=0)

assert len(gap) == 117 
assert gap["t"].iloc[0] == 2 #day 2 is 18th July, 2016. FIrst day for which a one-day change exists.
assert gap["t"].iloc[-1]==118

#3.2 
gap_announcement = gap[gap["t"] == t_announcement]
gap_other = gap[gap["t"] != t_announcement]

g_announcement = gap_announcement["G_t"].iloc[0]
g_mean = gap_other["G_t"].mean()
g_sd = gap_other["G_t"].std()

#3.3 

z_one_day = (g_announcement - g_mean) / g_sd
as_negative = gap_other[gap_other["G_t"]<=g_announcement]

print("(step 3.3) Step 3, one-day window")
print("(step 3.3) G on August 4th, basis points", g_announcement)
print("(step 3.3) Average G on other days, basis points:", g_mean)
print("(step 3.3) Standard deviation of G on other days, basis points:", g_sd)
print("(step 3.3) Standardised value z:", z_one_day)
print("(step 3.3) Other days with G at least as negative:", len(as_negative))
print("(step 3.3) Out of other days:", len(gap_other))

#3.4 

gap = gap.sort_values(by="t")
next_gap = gap["G_t"].shift(-1)
gap["G_next"] = next_gap
gap["window_2day"] = gap["G_t"] + gap["G_next"]

window = gap.dropna(axis=0) # drop the last date (no next business day in our sample)
window_announcement=window[window["t"]==t_announcement]
window_other=window[window["t"]!=t_announcement]

w_announcement=window_announcement["window_2day"].iloc[0]
w_mean = window_other["window_2day"].mean()
w_sd= window_other["window_2day"].std()
z_two_day=(w_announcement-w_mean)/w_sd
w_as_negative = window_other[window_other["window_2day"]<=w_announcement]

print("(step 3.4) Step 3, two-day window")
print("(step 3.4) Window total starting on August 4th, basis points", w_announcement)
print("(step 3.4) Average window total on other days, basis points:", w_mean)
print("(step 3.4) Standard deviation of window totals, basis points:", w_sd)
print("(step 3.4) Standardised value z:", z_two_day)
print("(step 3.4) Other windows at least as negative:", len(w_as_negative))
print("(step 3.4) Out of other windows:", len(window_other))

step3_table = pd.DataFrame({
    "Gap, eligible less ineligible": ["Gap on the announcement (bp)",
                                      "Average gap on other days (bp)",
                                      "SD of the gap on other days (bp)",
                                      "Standardised value z",
                                      "Other days at least as negative",
                                      "Other days counted"],
    "One day (August 4th)": [g_announcement, g_mean, g_sd, z_one_day,
                             len(as_negative), len(gap_other)],
    "Two days (August 4th and 5th)": [w_announcement, w_mean, w_sd, z_two_day,
                                      len(w_as_negative), len(window_other)]
})

print("(step 3.4) Step 3 table the gap (eligible less ineligible) against normal days")

print(step3_table)

step3_table.to_csv(PROJECT_ROOT / "output" / "step3_announcement_test.csv", index=False)

# STEP 4

baseline = previous_day[["isin", "y_bp"]]
baseline = baseline.rename(columns={"y_bp":"y_3aug"})

window_days = prices[prices["t"]>= t_announcement - 10]
window_days = window_days[window_days["t"]<=t_announcement + 10]
path_panel = pd.merge(window_days,baseline,on="isin", how="inner")
path_panel["cumulative_bp"] = path_panel["y_bp"] - path_panel["y_3aug"]
path_panel["tau"] = path_panel["t"] - t_announcement

group_on_accouncement = announcement[["isin", "sector"]]
group_on_accouncement=group_on_accouncement.rename(columns={"sector":"group_4aug"})
path_panel = pd.merge(path_panel,group_on_accouncement,on="isin", how="inner")
path_table = path_panel.groupby(["tau","group_4aug"])["cumulative_bp"].mean()
path_table=path_table.reset_index()

print("Step 4 table: cumulative change since August 3rd, by group and event day")
print(path_table)

path_table.to_csv(PROJECT_ROOT / "output" / "step4_announcement_path.csv", index=False)

#4.4 

fig, ax = plt.subplots()
for g in groups: 
    one_path = path_table[path_table["group_4aug"]==g]
    ax.plot(one_path["tau"], one_path["cumulative_bp"],"s-", label=g, linewidth=2)
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0,0,1,color="r", label="announcement, August 4th")
ax.axvline(2,0,1,color="grey",label="first purchase operation, August 8th")
ax.set_xticks(range(-10,11))
ax.set_xlabel("Business days from the announcement (tau)", fontsize=15)
ax.set_ylabel("Cumulative yield change since August 3rd, basis points", fontsize=15)
ax.set_title("Figure 3: the path of yields around the announcement", fontsize=16)
ax.legend(loc="best", fontsize=12)
plt.tight_layout()
fig.savefig(PROJECT_ROOT / "output" / "figure3_announcement_path.png", dpi=200)