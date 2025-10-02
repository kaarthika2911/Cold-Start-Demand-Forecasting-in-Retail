import numpy as np

def create_features(df):
    df = df.copy()
    df["week"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["month"] = df["week_start"].dt.month
    df["quarter"] = df["week_start"].dt.quarter
    df["year"] = df["week_start"].dt.year
    df["weekday"] = df["week_start"].dt.weekday
    df["week_sin"] = np.sin(2 * np.pi * df["week"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week"] / 52)
    df["sku_id_enc"] = df["sku_id"].astype("category").cat.codes
    df["market_enc"] = df["market"].astype("category").cat.codes
    return df
