import pandas as pd
from modules import data_preparation, feature_engineering, model_training, forecasting, explainability, plotting

calendar_future = data_preparation.load_calendar()
panel_train = data_preparation.load_panel()
price_plan_future = data_preparation.load_prices()
promos_future = data_preparation.load_promos()
weather_future = data_preparation.load_weather()

future_df = data_preparation.merge_future_data(calendar_future, price_plan_future, promos_future, weather_future)
jaipur_future = future_df[future_df["market"]=="Jaipur_NewCity"].reset_index(drop=True)

panel_train = feature_engineering.create_features(panel_train)
jaipur_future = feature_engineering.create_features(jaipur_future)

features = ["price","promo_flag","holiday_flag","temp_c","rain_mm",
            "week","month","quarter","year","weekday","week_sin","week_cos",
            "sku_id_enc","market_enc"]
target = "units"

X_train = panel_train[features]
y_train = panel_train[target]

model = model_training.train_model(X_train, y_train)

X_future = jaipur_future[features]
jaipur_future["units_forecast"] = forecasting.predict_future(model, X_future)
jaipur_future["units_lower"], jaipur_future["units_upper"] = forecasting.predict_intervals(model, X_future, X_train, y_train)

shap_values = explainability.explain_model(model, X_train, X_future, features)

driver_summaries, explanations = [], []
for i in range(len(X_future)):
    pred_value = jaipur_future.loc[jaipur_future.index[i], "units_forecast"]
    summary, expl = explainability.interpret_shap(shap_values[i:i+1], jaipur_future.iloc[[i]], features, pred_value)
    driver_summaries.append(summary)
    explanations.append(expl)

jaipur_future["driver_summary"] = driver_summaries
jaipur_future["explanation"] = explanations

jaipur_future.to_csv("jaipur_forecast_with_explanations.csv", index=False)

print("Forecast saved to jaipur_forecast_with_explanations.csv")
