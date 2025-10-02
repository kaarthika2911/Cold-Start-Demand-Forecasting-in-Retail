import matplotlib.pyplot as plt
import seaborn as sns

def plot_forecast_per_week(df, week):
    df_week = df[df["week_start"] == week]
    plt.figure(figsize=(10,6))
    plt.errorbar(df_week["sku_id"], df_week["units_forecast"], 
                 yerr=[df_week["units_forecast"]-df_week["units_lower"], 
                       df_week["units_upper"]-df_week["units_forecast"]],
                 fmt="o", capsize=5, label="Forecast ± Interval")
    plt.title(f"Forecast Demand per SKU - Week {week}")
    plt.ylabel("Units")
    plt.xlabel("SKU")
    plt.xticks(rotation=45)
    plt.legend()
    plt.show()

def plot_heatmap(df, col):
    pivot = df.pivot(index="sku_id", columns="week_start", values=col)
    plt.figure(figsize=(14,6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdBu", center=0)
    plt.title(f"{col} Contribution Across Weeks and SKUs")
    plt.xlabel("Week")
    plt.ylabel("SKU")
    plt.show()
