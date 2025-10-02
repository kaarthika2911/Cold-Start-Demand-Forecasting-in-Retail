import pandas as pd

def load_calendar(path="calendar_future.csv"):
    df = pd.read_csv(path, parse_dates=["week_start"])
    return df

def load_panel(path="panel_train.csv"):
    df = pd.read_csv(path, parse_dates=["week_start"])
    return df

def load_prices(path="price_plan_future.csv"):
    df = pd.read_csv(path, parse_dates=["week_start"])
    return df

def load_promos(path="promos_future.csv"):
    df = pd.read_csv(path, parse_dates=["week_start", "week_end"])
    return df

def load_weather(path="weather_future.csv"):
    df = pd.read_csv(path, parse_dates=["week_start"])
    return df

def prepare_promos(price_plan_future, promos_future):
    promo_df = price_plan_future[["market", "sku_id", "week_start"]].copy()
    promo_df["promo_flag"] = 0
    for _, row in promos_future.iterrows():
        mask = (
            (promo_df["market"] == row["market"]) &
            (promo_df["sku_id"] == row["sku_id"]) &
            (promo_df["week_start"] >= row["week_start"]) &
            (promo_df["week_start"] <= row["week_end"])
        )
        promo_df.loc[mask, "promo_flag"] = 1
    return promo_df

def merge_future_data(calendar_future, price_plan_future, promos_future, weather_future):
    promo_df = prepare_promos(price_plan_future, promos_future)
    future_df = price_plan_future.rename(columns={"planned_price": "price"})
    future_df = future_df.merge(promo_df, on=["market", "sku_id", "week_start"], how="left")
    future_df = future_df.merge(calendar_future, on="week_start", how="left")
    future_df = future_df.merge(weather_future, on=["market", "week_start"], how="left")
    future_df = future_df[[
        "week_start", "market", "sku_id", "price", "promo_flag", "holiday_flag",
        "fiscal_week", "temp_c", "rain_mm"
    ]]
    return future_df
