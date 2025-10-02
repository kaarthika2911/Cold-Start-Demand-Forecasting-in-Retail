Model Card: Jaipur SKU Demand Forecasting

Model Details

Name: Jaipur Demand Forecasting Model (LightGBM)
Version: v1.0
Date: 02-10-2025
Author: Kaarthika R
Frameworks: Python (pandas, scikit-learn, LightGBM, shap, matplotlib, seaborn)

Intended Use

Primary Use: Forecast SKU-level weekly demand for Jaipur_NewCity for the next 13 weeks.
Users: Business analysts, supply chain planners, pricing managers.
Not Intended For: Forecasting outside Jaipur market without retraining.

Training Data

Source:
panel_train.csv (historical sales & features)
calendar_future.csv (holidays, fiscal weeks)
weather_future.csv (temperature, rainfall)
promos_future.csv (promotional activity)
price_plan_future.csv (planned pricing)
Period Covered: [Earliest date] → [Latest date in panel_train]
Granularity: Weekly, per SKU & market

Model & Features

Algorithm: LightGBM Regressor
Features:
Price, Promotion Flag, Holiday Flag
Weather (Temp, Rainfall)
Time features (week, month, quarter, year, seasonality via sine/cosine)
Encoded categorical features: SKU, Market

Evaluation

Validation Strategy: TimeSeriesSplit (5 folds)
Metric: Mean Absolute Error (MAE)

Performance:

Avg CV MAE = 9.35

Forecast Output

Forecast horizon: 13 weeks ahead
Output fields: units_forecast, units_lower, units_upper (prediction intervals)

Explainability

SHAP used to explain drivers per forecast
Top factors: Price, Promotions, Holidays, Weather

Limitations

Limited generalization outside Jaipur_NewCity
Sensitive to sudden events not in training data (e.g., stockouts, strikes)
Forecast uncertainty grows with horizon

Ethical Considerations

Should not be used for decisions involving individuals 

Recommendations

Retrain monthly with latest data
Test before deployment in other markets
Combine with domain expert judgment