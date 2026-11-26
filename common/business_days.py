import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Step 1 - bullet point 1 & 2
def build_calendar(prices): 
    dates = sorted(prices["date"].unique())
    date_to_day = {date: i for i, date in enumerate(dates,1)}
    day_to_date = {day: date for date, day in date_to_day.items()}
    return date_to_day, day_to_date

def prepare_data(df,date_to_day):
    df['t'] = df['date'].map(date_to_day)

    assert(df['t'].isna().sum()==0)
    assert len(df)==4987
    assert(df.duplicated(["isin", "date"]).sum()==0)

    df["y_bp"]= df['yield_percent']*100

    assert round(df.loc[0, 'y_bp'], 4) == 104.9842

    return df


# Step 1 - bullet point 3
def compute_daily_changes(df): 
    df = df.sort_values(by=["isin", "t"]).reset_index(drop=True)

    previous_isin = df["isin"].shift(1)
    previous_t = df["t"].shift(1)
    previous_y_bp = df["y_bp"].shift(1)
    

    step_check = (df["isin"]==previous_isin) & (df['t']==previous_t +1)
    df["delta_y_bp"] = float('nan')
    df.loc[step_check, 'delta_y_bp'] = df["y_bp"] - previous_y_bp 

    return df


# Step 1 - bullet point 4

def remaining_maturity(redemption_dates, as_of_dates):
    calendar_days = (redemption_dates - as_of_dates).dt.days
    return calendar_days/365.25

def compute_maturity(df):
    df["maturity"] = remaining_maturity(df["redemption_date"], df["date"])
    return df


# Step 1 - bullet point 5 

def classify_maturity(m): 

    if m<3: 
        return 'ineligible'
    elif m<7: 
        return '3-7'
    elif m<=15:
        return '7-15'
    else:
        return '15+'

def add_sector_maturity(df):
    df['sector'] = df['maturity'].apply(classify_maturity)
    return df

def build_step1_prices(price_path: Path = PROJECT_ROOT/"data"/"gilt_prices_daily.csv"):

    df = pd.read_csv(price_path, parse_dates=["date", "redemption_date"])
    date_to_day, day_to_date = build_calendar(df)
    df = prepare_data(df, date_to_day)
    df = compute_daily_changes(df)
    df = compute_maturity(df)
    df = add_sector_maturity(df)
    
    cols = ["date", "t", "isin", "gilt_name", "redemption_date", "clean_price", "yield_percent", "modified_duration", 
    "y_bp", "delta_y_bp", "maturity", "sector"]

    prices = df[cols].copy()

    return prices, date_to_day, day_to_date


# Calling the function + different checks on the columns 

if __name__== "__main__":

    prices, date_to_day, day_to_date = build_step1_prices(PROJECT_ROOT/"data"/"gilt_prices_daily.csv")

    assert len(date_to_day)==118
    assert date_to_day[pd.Timestamp('2016-07-15')]==1
    assert date_to_day[pd.Timestamp('2016-07-18')]==2
    assert date_to_day[pd.Timestamp('2016-08-05')]==16
    assert date_to_day[pd.Timestamp('2016-08-08')]==17
    assert date_to_day[pd.Timestamp('2016-08-30')]==32
    assert day_to_date[32]==pd.Timestamp('2016-08-30')
    assert day_to_date[16]==pd.Timestamp('2016-08-05')
    assert day_to_date[31]==pd.Timestamp('2016-08-26')

    assert prices['delta_y_bp'].isna().sum()==44
    delta_july_15 = prices.loc[prices["date"]==pd.Timestamp("2016-07-15"), 'delta_y_bp']
    assert (delta_july_15.isna().all())
    
    median_abs_change = prices['delta_y_bp'].abs().median()
    assert 0.5 < median_abs_change < 10


    test_redemption = pd.Series([pd.Timestamp("2019-09-07")])
    assert(remaining_maturity(test_redemption, pd.Series([pd.Timestamp("2016-09-07")])).iloc[0]<3)
    assert(remaining_maturity(test_redemption, pd.Series([pd.Timestamp("2016-09-06")])).iloc[0]>3)
    assert(prices["maturity"].isna().sum()==0)
    
    assert classify_maturity(2.999) == 'ineligible'
    assert classify_maturity(3) == '3-7'
    assert classify_maturity(7) == '7-15'
    assert classify_maturity(15) == '7-15'
    assert classify_maturity(15.001) == '15+'

    assert prices.shape == (4987,12)

    output_dir = PROJECT_ROOT/"output"
    output_dir.mkdir(parents=True, exist_ok=True)
    prices.to_csv(output_dir/"step1_prices.csv", index=False)

    print("All checks passed")
